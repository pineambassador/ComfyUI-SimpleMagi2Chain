"""Native masked-latent continuation for Simple MAGI-2 Chain.

Uses ComfyUI-MAGI2-Mamad's NestedTensor AV latent and binary noise_mask
contract:
  - video stream: [B, 48, T_lat, H // 16, W // 16] (Wan22 outer latent format)
  - audio stream: [B, 64, N_sound] (EAR_VAE 44.1 kHz / 1024 stride = 43.0664 Hz)
  - noise_mask:   NestedTensor([video_mask, audio_mask]) where 0.0 preserves
                  clean prefix tokens at noise level 0 and 1.0 generates new tokens.

Keeping audio_feather_ticks=0 produces strictly binary {0, 1} masks, which
satisfies ComfyUI-MAGI2-Mamad's `kept(mask)` check and runs through the fast
native MAGI-2 sampling loop without a fallback rehearsal pass.
"""

from __future__ import annotations

import logging
import math

import torch

_LOG = logging.getLogger("simple_magi2_chain.masked_context")

DEFAULT_FPS = 12.5
SOUND_HZ = 44100.0 / 1024.0  # 43.06640625 Hz exact EAR_VAE token rate
VIDEO_CHANNELS = 48
AUDIO_CHANNELS = 64
STILL_FRAMES = 2
# Valid MAGI-2 (4k + 1) pixel frame counts corresponding to K = 1, 2, 4, 6, 10 latent tokens
MAGI2_CONTEXT_LENGTHS = (1, 5, 13, 21, 37)


def latent_steps_for_frames(pixel_frames: int) -> int:
    """Convert a (4k + 1) context frame count into Wan 2.2 temporal latent tokens."""
    frames = max(1, int(pixel_frames))
    if frames <= 1:
        return 1
    return 1 + math.ceil((frames - 1) / 4)


def pixel_frames_for_steps(latent_steps: int, fps: float = DEFAULT_FPS, include_fps25_tail: bool = False) -> int:
    """Decoded frame count represented by `latent_steps` Wan 2.2 latent tokens."""
    steps = max(1, int(latent_steps))
    tail = 1 if (include_fps25_tail and abs(float(fps) - 25.0) < 1e-3) else 0
    return 1 + 4 * (steps - 1) + tail


def magi2_lengths(seconds: float, fps: float = DEFAULT_FPS) -> tuple[int, int]:
    """Exact mirror of ComfyUI-MAGI2-Mamad's `engine.layout.lengths(seconds, fps)`."""
    fps = float(fps)
    frames = float(seconds) * fps
    if abs(frames - round(frames)) < 1e-6:
        frames = round(frames)
    tail = int(abs(fps - 25.0) < 1e-3)
    video = max(1, math.ceil((frames - 1 - tail) / 4) + 1)
    sound = max(1, math.ceil((1 + 4 * (video - 1) + tail) / fps * 44100 / 1024))
    return video, sound


def _streams(latent) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack a MAGI-2 joint AV latent into (video [B,48,T,H,W], audio [B,64,N])."""
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError(
            "Simple MAGI-2 masked context requires a joint MAGI-2 AV latent "
            "(from 'MAGI-2 Home Empty Latent' or 'MAGI-2 Home Sampler')."
        )
    if len(parts) < 2:
        raise ValueError("Simple MAGI-2 masked context requires both video and audio latent streams.")
    video, audio = parts[0], parts[1]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if audio.ndim == 2:
        # Handle raw [tokens, 64] or [64, tokens] if passed unbatched
        if audio.shape[0] == AUDIO_CHANNELS:
            audio = audio.unsqueeze(0)
        elif audio.shape[1] == AUDIO_CHANNELS:
            audio = audio.T.contiguous().unsqueeze(0)
    if video.ndim != 5 or video.shape[1] != VIDEO_CHANNELS:
        raise ValueError(
            f"Simple MAGI-2 expected video latent [B, {VIDEO_CHANNELS}, T, H, W]; "
            f"got {tuple(video.shape)}."
        )
    if audio.ndim != 3 or audio.shape[1] != AUDIO_CHANNELS:
        raise ValueError(
            f"Simple MAGI-2 expected audio latent [B, {AUDIO_CHANNELS}, N]; "
            f"got {tuple(audio.shape)}."
        )
    return video, audio


def _snap_context_frames(requested: int, usable_source_steps: int, target_steps: int) -> tuple[int, int]:
    """Snap requested context frames to a valid (4k + 1) Wan 2.2 boundary that fits source & target."""
    max_steps = min(int(usable_source_steps), int(target_steps) - 2)
    if max_steps < 1:
        raise ValueError(
            "Masked AV Continuation needs a longer source or target clip "
            f"(usable source steps={usable_source_steps}, target steps={target_steps})."
        )
    req_steps = min(latent_steps_for_frames(requested), max_steps)
    preserved_frames = pixel_frames_for_steps(req_steps)
    if preserved_frames != int(requested):
        _LOG.warning(
            "Simple MAGI-2 masked context snapped %d requested frames to %d frames (%d latent tokens).",
            int(requested), preserved_frames, req_steps,
        )
    return preserved_frames, req_steps


def _audio_feather(mask: torch.Tensor, audio_steps: int, feather_ticks: int) -> None:
    """Protect the audio prefix; feather_ticks=0 keeps a strictly binary mask for MAGI-2's fast loop."""
    feather = max(0, min(int(feather_ticks), int(audio_steps)))
    hard = int(audio_steps) - feather
    if hard > 0:
        mask[..., :hard] = 0.0
    if feather > 0:
        positions = torch.arange(1, feather + 1, device=mask.device, dtype=mask.dtype)
        ramp = 0.5 - 0.5 * torch.cos(torch.pi * positions / float(feather))
        shape = [1] * mask.ndim
        shape[-1] = feather
        mask[..., hard:audio_steps] = ramp.view(*shape)


def composed_memory_start(usable_steps: int, source_head_frames: int = 0) -> int | None:
    """Select a 1-token (or 2-token / 5-frame) memory anchor near the first quarter of delivered steps."""
    head_steps = 0 if int(source_head_frames) <= 0 else latent_steps_for_frames(source_head_frames)
    # Need at least 2 anchor tokens + 4 recent tail tokens without overlapping
    if int(usable_steps) - head_steps < 6:
        return None
    desired = head_steps + max(0, int(round(0.25 * (int(usable_steps) - head_steps))))
    return min(max(head_steps, desired), int(usable_steps) - 5)


def compose_previous_av_context(
    source_latent: dict,
    source_head_frames: int = 0,
    memory_video: torch.Tensor | None = None,
    context_frames: int = 21,
    drop_still_token: bool = True,
) -> dict:
    """Compose 2 anchor video tokens + (K - 2) recent tail video tokens; leave audio continuous."""
    video, audio = _streams(source_latent)
    still_drop = 1 if (drop_still_token and video.shape[2] > 3) else 0
    usable_video = video[:, :, :-still_drop] if still_drop else video
    total_steps = latent_steps_for_frames(context_frames)
    if total_steps < 4 or usable_video.shape[2] < total_steps:
        return source_latent

    anchor_steps = 2
    recent_steps = total_steps - anchor_steps
    start = composed_memory_start(int(usable_video.shape[2]), source_head_frames)
    if memory_video is None and start is None:
        _LOG.info("Simple MAGI-2 composed AV: clip too short for separate memory window; using contiguous tail.")
        return source_latent

    if memory_video is not None:
        anchor = memory_video[:, :, :anchor_steps].to(device=video.device, dtype=video.dtype)
    else:
        anchor = usable_video[:, :, start:start + anchor_steps]

    recent = usable_video[:, :, -recent_steps:]
    tail_guard = video[:, :, -still_drop:] if still_drop else video[:, :, :0]
    composed = dict(source_latent)
    composed["samples"] = [torch.cat((anchor, recent, tail_guard), dim=2), audio]
    _LOG.info(
        "Simple MAGI-2 composed AV: %d anchor tokens from %s + %d recent tokens.",
        anchor_steps,
        "scene 1" if memory_video is not None else f"token {start}",
        recent_steps,
    )
    return composed

def apply_masked_av_continuation(
    target_latent: dict,
    source_latent: dict,
    context_frames: int = 21,
    fps: float = DEFAULT_FPS,
    audio_feather_ticks: int = 0,
    drop_still_token: bool = True,
    vae=None,
    source_frames: torch.Tensor | None = None,
) -> tuple[dict, int, int]:
    """Copy the previous generated MAGI-2 AV tail into a protected binary-masked prefix.

    When `vae` and `source_frames` (decoded RGB tail after `drop_last_frames=True`) are
    supplied, re-encodes the RGB tail from t=0 so Wan 2.2's causal 3D VAE gets a valid
    1-frame t=0 anchor token instead of a mid-stream 4-frame delta token, eliminating
    boundary ghosting while preserving the native EAR_VAE audio latent stream.
    Returns `(masked_latent, preserved_head_frames, source_pre_still_trim_frames)`.
    """
    import comfy.nested_tensor

    target_video, target_audio = _streams(target_latent)
    source_video, source_audio = _streams(source_latent)
    if target_video.shape[0] != 1 or source_video.shape[0] != 1:
        raise ValueError("Masked AV Continuation currently supports batch_size=1.")
    if tuple(source_video.shape[3:]) != tuple(target_video.shape[3:]):
        raise ValueError(
            f"Masked AV Continuation requires identical resolution: "
            f"source={tuple(source_video.shape[3:])}, target={tuple(target_video.shape[3:])}."
        )

    fps = float(fps)
    still_count = int(source_latent.get("magi2_still", STILL_FRAMES)) if drop_still_token else 0
    has_still = drop_still_token and still_count > 0 and source_video.shape[2] > 2

    use_reencoded_video = (
        vae is not None
        and isinstance(source_frames, torch.Tensor)
        and source_frames.ndim == 4
        and int(source_frames.shape[0]) >= 1
    )

    if use_reencoded_video:
        avail_frames = int(source_frames.shape[0])
        target_h = int(target_video.shape[3]) * 16
        target_w = int(target_video.shape[4]) * 16
        valid_grids = sorted(MAGI2_CONTEXT_LENGTHS, reverse=True)
        cap_frames = min(int(context_frames), avail_frames)
        req_grid = next((g for g in valid_grids if g <= cap_frames), 1)
        preserved_frames, video_steps = _snap_context_frames(
            req_grid, latent_steps_for_frames(avail_frames), int(target_video.shape[2])
        )
        tail_rgb = source_frames[avail_frames - preserved_frames:, :, :, :3]
        if int(tail_rgb.shape[1]) != target_h or int(tail_rgb.shape[2]) != target_w:
            tail_rgb = (
                torch.nn.functional.interpolate(
                    tail_rgb.permute(0, 3, 1, 2).float(),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                )
                .permute(0, 2, 3, 1)
                .to(dtype=source_frames.dtype)
            )
        enc_video = vae.encode(tail_rgb)
        if enc_video.ndim != 5 or enc_video.shape[1] != VIDEO_CHANNELS or int(enc_video.shape[2]) != video_steps:
            raise ValueError(
                f"Expected Wan 2.2 48-channel encoded prefix [1, {VIDEO_CHANNELS}, {video_steps}, ...]; "
                f"got {tuple(enc_video.shape)}."
            )
        prefix_video = enc_video
        # Decoded `source_frames` already had `still_count` (2) frozen frames dropped by MAGI2HomeDecode,
        # so trim only those `still_count` frames from the raw audio latent tail to stay frame-accurate.
        dropped_raw_frames = (still_count + (1 if abs(fps - 25.0) < 1e-3 else 0)) if has_still else 0
        still_video_tokens = 0
        pre_still_trim = 0
    else:
        still_video_tokens = 1 if has_still else 0
        usable_source_steps = int(source_video.shape[2]) - still_video_tokens
        preserved_frames, video_steps = _snap_context_frames(
            context_frames, usable_source_steps, int(target_video.shape[2])
        )
        v_end = int(source_video.shape[2]) - still_video_tokens
        v_start = v_end - video_steps
        prefix_video = source_video[:, :, v_start:v_end]
        dropped_raw_frames = (4 + (1 if abs(fps - 25.0) < 1e-3 else 0)) if has_still else 0
        pre_still_trim = max(0, dropped_raw_frames - still_count) if has_still else 0

    audio_steps = max(1, int(round((preserved_frames / fps) * SOUND_HZ)))
    still_audio_tokens = int(round((dropped_raw_frames / fps) * SOUND_HZ)) if has_still else 0
    usable_audio_steps = int(source_audio.shape[2]) - still_audio_tokens

    if audio_steps >= int(target_audio.shape[2]):
        raise ValueError("Masked AV audio context would consume the entire target clip.")
    if usable_audio_steps < audio_steps:
        raise ValueError(
            f"Previous audio latent ({usable_audio_steps} usable tokens) is shorter "
            f"than requested context ({audio_steps} tokens)."
        )

    a_end = int(source_audio.shape[2]) - still_audio_tokens
    a_start = a_end - audio_steps

    out_video = target_video.clone()
    out_audio = target_audio.clone()
    out_video[:, :, :video_steps] = prefix_video.to(
        device=out_video.device, dtype=out_video.dtype
    )
    out_audio[:, :, :audio_steps] = source_audio[:, :, a_start:a_end].to(
        device=out_audio.device, dtype=out_audio.dtype
    )

    video_mask = torch.ones(
        (1, 1, out_video.shape[2], out_video.shape[3], out_video.shape[4]),
        device=out_video.device,
        dtype=torch.float32,
    )
    audio_mask = torch.ones(
        (1, 1, out_audio.shape[2]),
        device=out_audio.device,
        dtype=torch.float32,
    )
    video_mask[:, :, :video_steps] = 0.0
    _audio_feather(audio_mask, audio_steps, audio_feather_ticks)

    if int(audio_feather_ticks) > 0:
        _LOG.warning(
            "audio_feather_ticks=%d creates a fractional audio mask; MAGI-2 Home will "
            "use ComfyUI's outer sampler path instead of its fast native loop. Set 0 for maximum speed.",
            int(audio_feather_ticks),
        )

    result = dict(target_latent)
    result["samples"] = comfy.nested_tensor.NestedTensor([out_video, out_audio])
    result["noise_mask"] = comfy.nested_tensor.NestedTensor([video_mask, audio_mask])
    _LOG.info(
        "Simple MAGI-2 masked AV continuation (%s): %d frames (%d video tokens, %d audio tokens), "
        "dropped_audio_tail_frames=%d, feather=%d.",
        "vae-reencoded t=0" if use_reencoded_video else "raw-latent",
        preserved_frames, video_steps, audio_steps, dropped_raw_frames, int(audio_feather_ticks),
    )
    return result, preserved_frames, pre_still_trim
