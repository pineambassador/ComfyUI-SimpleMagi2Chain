"""Pixel-to-latent prefix continuation and frame-exact AV trimming for MAGI-2.

Replaces H3's conditioning-keyframe monkey-patches with MAGI-2's native
NestedTensor + binary noise_mask prefix locking:
  - Wan 2.2 VAE encodes tail frames [T, H, W, 3] -> [1, 48, T_lat, H/16, W/16]
  - SoundVAE (from 'MAGI-2 Home for KSampler') or previous AV latent supplies
    audio prefix tokens [1, 64, N_sound]
"""

from __future__ import annotations

import logging
import os

import comfy.nested_tensor
import comfy.utils
import folder_paths
import torch

try:
    from safetensors.torch import load_file as _st_load, save_file as _st_save
except ImportError:
    _st_load = _st_save = None

try:
    import torchaudio
except ImportError:
    torchaudio = None

from ..masked_context import (
    AUDIO_CHANNELS,
    DEFAULT_FPS,
    MAGI2_CONTEXT_LENGTHS,
    SOUND_HZ,
    VIDEO_CHANNELS,
    pixel_frames_for_steps,
)

_LOG = logging.getLogger("simple_magi2_chain.context")


def _prepare_native_guide_conditioning(conditioning):
    """Identity passthrough for MAGI-2 conditioning (no H3 sentinel needed)."""
    return conditioning


def _resize(image: torch.Tensor, width: int, height: int, crop: str) -> torch.Tensor:
    """Resize [T, H, W, C] frames to [T, height, width, 3]."""
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, int(width), int(height), "lanczos", crop)
    return samples.movedim(1, -1)


def _streams_from_latent(latent: dict) -> list[torch.Tensor]:
    """Unpack a MAGI-2 NestedTensor or list AV latent into [video, audio]."""
    samples = latent["samples"]
    if hasattr(samples, "unbind"):
        parts = list(samples.unbind())
    elif isinstance(samples, (tuple, list)):
        parts = list(samples)
    else:
        raise ValueError(
            f"Expected a MAGI-2 joint AV latent (NestedTensor video/audio pair), got {type(samples)!r}."
        )
    if not parts:
        raise ValueError("MAGI-2 AV latent contains no streams.")
    video = parts[0].unsqueeze(0) if parts[0].ndim == 4 else parts[0]
    out = [video]
    if len(parts) > 1:
        audio = parts[1]
        if audio.ndim == 2:
            audio = audio.unsqueeze(0) if audio.shape[0] == AUDIO_CHANNELS else audio.T.contiguous().unsqueeze(0)
        out.append(audio)
    return out


def _encode_tail_audio_magi2(audio_vae, audio: dict, seconds: float) -> torch.Tensor:
    """Encode the last `seconds` of an AUDIO dict into [1, 64, N_tokens] via SoundVAE."""
    waveform = audio["waveform"]
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform[:1]
    sr = int(audio["sample_rate"])
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 44100))
    if sr != vae_sr:
        if torchaudio is not None:
            waveform = torchaudio.functional.resample(waveform.float(), sr, vae_sr)
        else:
            target_len = max(1, int(round(waveform.shape[-1] * vae_sr / float(sr))))
            waveform = torch.nn.functional.interpolate(
                waveform.float(), size=target_len, mode="linear", align_corners=False
            )
    want = max(1, int(round(float(seconds) * vae_sr)))
    have = int(waveform.shape[-1])
    if have >= want:
        waveform = waveform[..., have - want:]
    # ComfyUI SoundVAE.encode expects [1, samples, channels]
    encoded = audio_vae.encode(waveform.movedim(1, -1))
    if encoded.ndim == 2:
        encoded = encoded.unsqueeze(0)
    if encoded.shape[1] != AUDIO_CHANNELS and encoded.shape[-1] == AUDIO_CHANNELS:
        encoded = encoded.movedim(-1, 1).contiguous()
    return encoded


class Magi2MotionContext:
    """Encode decoded tail frames (and optional audio) into a MAGI-2 prefix-masked LATENT."""

    def apply(
        self,
        conditioning,
        vae,
        latent: dict,
        context_frames: torch.Tensor,
        context_length: int,
        crop: str = "disabled",
        fps: float = DEFAULT_FPS,
        audio_context_length: int = 0,
        context_latent: dict | None = None,
        audio_vae=None,
        context_audio: dict | None = None,
    ) -> tuple[object, int, dict]:
        parts = _streams_from_latent(latent)
        if len(parts) < 2:
            raise ValueError("Magi2MotionContext requires an empty MAGI-2 AV latent with video and sound.")
        target_video, target_audio = parts[0].clone(), parts[1].clone()
        width = int(target_video.shape[4]) * 16
        height = int(target_video.shape[3]) * 16
        max_target_frames = pixel_frames_for_steps(int(target_video.shape[2]), fps=fps)

        available = int(context_frames.shape[0])
        requested = min(int(context_length), available)
        if requested < 1:
            return conditioning, 0, latent

        # Snap down to the largest valid (4k + 1) grid length <= requested
        valid_grids = sorted(MAGI2_CONTEXT_LENGTHS, reverse=True)
        snapped = next((g for g in valid_grids if g <= requested), 1)
        if snapped >= max_target_frames:
            raise ValueError(
                f"Cannot pin {snapped} context frames into a {max_target_frames}-frame target clip."
            )

        tail_images = _resize(context_frames[available - snapped:], width, height, crop)
        enc_video = vae.encode(tail_images)
        if enc_video.ndim != 5 or enc_video.shape[1] != VIDEO_CHANNELS:
            raise ValueError(
                f"MAGI-2 context requires the Wan 2.2 48-channel VAE; got encoded shape {tuple(enc_video.shape)}."
            )
        v_steps = int(enc_video.shape[2])
        covered_frames = pixel_frames_for_steps(v_steps)
        if v_steps >= int(target_video.shape[2]):
            raise ValueError("Encoded video prefix consumes the entire target latent.")

        target_video[:, :, :v_steps] = enc_video.to(device=target_video.device, dtype=target_video.dtype)
        video_mask = torch.ones(
            (1, 1, target_video.shape[2], target_video.shape[3], target_video.shape[4]),
            device=target_video.device,
            dtype=torch.float32,
        )
        video_mask[:, :, :v_steps] = 0.0

        audio_mask = torch.ones(
            (1, 1, target_audio.shape[2]),
            device=target_audio.device,
            dtype=torch.float32,
        )
        a_frames = covered_frames if int(audio_context_length) == 0 else max(0, int(audio_context_length))
        if a_frames > 0:
            want_a_steps = min(
                int(target_audio.shape[2]) - 1,
                max(1, int(round((a_frames / float(fps)) * SOUND_HZ))),
            )
            if context_latent is not None:
                prev_parts = _streams_from_latent(context_latent)
                if len(prev_parts) >= 2:
                    prev_audio = prev_parts[1]
                    take = min(want_a_steps, int(prev_audio.shape[2]))
                    target_audio[:, :, :take] = prev_audio[:, :, -take:].to(
                        device=target_audio.device, dtype=target_audio.dtype
                    )
                    audio_mask[:, :, :take] = 0.0
            elif context_audio is not None and audio_vae is not None:
                enc_audio = _encode_tail_audio_magi2(audio_vae, context_audio, a_frames / float(fps))
                take = min(want_a_steps, int(enc_audio.shape[2]))
                target_audio[:, :, :take] = enc_audio[:, :, -take:].to(
                    device=target_audio.device, dtype=target_audio.dtype
                )
                audio_mask[:, :, :take] = 0.0
            elif context_audio is not None and audio_vae is None:
                _LOG.warning(
                    "External video audio supplied without audio_vae (connect audio_vae from "
                    "'MAGI-2 Home for KSampler'); scene 1 audio starts unguided."
                )

        out_latent = dict(latent)
        out_latent["samples"] = comfy.nested_tensor.NestedTensor([target_video, target_audio])
        out_latent["noise_mask"] = comfy.nested_tensor.NestedTensor([video_mask, audio_mask])
        return conditioning, covered_frames, out_latent


class Magi2LoopTrim:
    """Drop the pinned leading context frames from decoded MAGI-2 images and audio together."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {
                    "tooltip": "Decoded frames from MAGI-2 Home Decode.",
                }),
                "trim_frames": ("INT", {
                    "default": 0, "min": 0, "max": 4096,
                    "tooltip": "Connect trim_frames from Simple MAGI-2 Context.",
                }),
            },
            "optional": {
                "audio": ("AUDIO", {
                    "tooltip": "Decoded audio from MAGI-2 Home Decode. Trimmed and frame-locked to fps.",
                }),
                "fps": ("FLOAT", {
                    "default": 12.5, "min": 1.0, "max": 240.0, "step": 0.5,
                    "tooltip": "MAGI-2 clip frame rate (12.5 or 25.0).",
                }),
                "match_tail": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Truncate or zero-pad audio so its duration matches frames / fps exactly.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "trim"
    CATEGORY = "MAGI-2/Simple Chain"
    DESCRIPTION = "Remove repeated leading context frames from a decoded MAGI-2 clip, locking audio to picture."

    def trim(self, images, trim_frames, audio=None, fps=12.5, match_tail=True):
        n = max(0, int(trim_frames))
        total = int(images.shape[0])
        if n >= total:
            raise ValueError(f"Simple MAGI-2 Trim: asked to trim {n} frames from a {total}-frame clip.")
        out_images = images[n:] if n else images

        out_audio = audio
        if audio is not None:
            waveform = audio["waveform"]
            sr = int(audio["sample_rate"])
            cut = int(round((n / float(fps)) * sr))
            length = int(waveform.shape[-1])
            if cut >= length:
                raise ValueError(
                    f"Simple MAGI-2 Trim: trimming {n / float(fps):.3f}s from {length / sr:.3f}s of audio leaves nothing."
                )
            waveform = waveform[..., cut:]
            if match_tail:
                frames_left = total - n
                want = int(round((frames_left / float(fps)) * sr))
                have = int(waveform.shape[-1])
                if have > want:
                    waveform = waveform[..., :want]
                elif have < want:
                    waveform = torch.nn.functional.pad(waveform, (0, want - have))
            out_audio = {"waveform": waveform, "sample_rate": sr}
        return out_images, out_audio


NODE_CLASS_MAPPINGS = {
    "Magi2LoopTrim": Magi2LoopTrim,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Magi2LoopTrim": "MAGI-2 Context Loop Trim",
}
