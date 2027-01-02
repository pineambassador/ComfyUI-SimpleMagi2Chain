"""Disk-backed recursive clip chains specialized for MAGI-2 (ComfyUI-MAGI2-Mamad).

The visible graph contains one MAGI-2 sampling body. Chain Start and Chain End
recursively clone that body with ComfyUI's GraphBuilder, carrying only the
previous clip's context tail and compact AV latent into the next iteration.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import subprocess
import time
import uuid
import wave
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

import folder_paths
import numpy as np

try:
    import av
except ImportError:
    av = None

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None
    F = None

try:
    from PIL import Image, PngImagePlugin
except ImportError:
    Image = PngImagePlugin = None

try:
    from safetensors.torch import load_file as _st_load, save_file as _st_save
except ImportError:
    _st_load = _st_save = None

try:
    from comfy_execution.graph_utils import ExecutionBlocker, GraphBuilder, is_link
except ImportError:
    GraphBuilder = None
    ExecutionBlocker = None

    def is_link(value):
        return isinstance(value, list) and len(value) == 2

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:
    web = None
    PromptServer = None

from ..masked_context import (
    DEFAULT_FPS,
    MAGI2_CONTEXT_LENGTHS,
    STILL_FRAMES,
    magi2_lengths,
    pixel_frames_for_steps,
)
from .nodes import (
    Magi2MotionContext,
    _prepare_native_guide_conditioning,
    _resize,
    _streams_from_latent,
)

_LOG = logging.getLogger("simple_magi2_chain.chain")

DEFAULT_CHAIN_FPS = DEFAULT_FPS
SUPPORTED_FPS = (12.5, 25.0)
PLAN_VERSION = 1
MAX_SHOTS = 128
MAX_SEED = 0xFFFFFFFFFFFFFFFF
MAX_MAGI2_SECONDS = 30.0  # MAGI-2 native single-clip horizon
MAX_MAGI2_FRAMES = 900
AUDIO_MODES = (
    "generated_audio",
    "source_track",
    "source_plus_timeline",
    "source_intro_generated",
)

PLAN_TYPE = "MAGI2_CHAIN_PLAN"
STATE_TYPE = "MAGI2_CHAIN_STATE"
FLOW_TYPE = "MAGI2_CHAIN_FLOW"
SEGMENT_TYPE = "MAGI2_CHAIN_SEGMENT"
MANIFEST_TYPE = "MAGI2_CHAIN_MANIFEST"
EXTERNAL_CONTEXT_TYPE = "MAGI2_CHAIN_EXTERNAL_CONTEXT"

_PENDING_REVIEWS: dict[str, dict[str, Any]] = {}
_PENDING_FINAL_REVIEW_PREVIEWS: dict[tuple[str, str], dict[str, Any]] = {}


def _fps_of(obj: Mapping[str, Any] | None, fallback: float = DEFAULT_CHAIN_FPS) -> float:
    if isinstance(obj, Mapping):
        if "fps" in obj and obj["fps"]:
            return float(obj["fps"])
        compat = obj.get("compatibility")
        if isinstance(compat, Mapping) and compat.get("fps"):
            return float(compat["fps"])
    return float(fallback)


def _fps_fraction(fps: float) -> Fraction:
    val = float(fps)
    if abs(val - 12.5) < 1e-3:
        return Fraction(25, 2)
    if abs(val - 25.0) < 1e-3:
        return Fraction(25, 1)
    return Fraction(val).limit_denominator(1000)


def _magi2_decoded_frames_for_seconds(seconds: float, fps: float) -> tuple[int, int, float]:
    """Return (decoded_frames_after_drop_still, video_latent_tokens, normalized_seconds)
    matching ComfyUI-MAGI2-Mamad's MAGI2HomeEmptyLatent + MAGI2HomeDecode(drop_last_frames=True).
    """
    fps = float(fps)
    tail = 1 if abs(fps - 25.0) < 1e-3 else 0
    v_tokens, _ = magi2_lengths(float(seconds) + (STILL_FRAMES + tail) / fps, fps)
    raw_with_still = 1 + 4 * (v_tokens - 1) + tail
    decoded_after_drop = max(1, raw_with_still - STILL_FRAMES)
    exact_seconds = decoded_after_drop / fps
    return decoded_after_drop, v_tokens, exact_seconds


def _magi2_frame_length_at_least(requested_frames: int, fps: float) -> tuple[int, float]:
    """Return (decoded_frames_after_drop_still, seconds_for_empty_latent) >= requested_frames."""
    fps = float(fps)
    req = max(1, int(requested_frames))
    tail = 1 if abs(fps - 25.0) < 1e-3 else 0
    # decoded_after_drop = 1 + 4*(v_tokens - 1) + tail - STILL_FRAMES >= req
    needed_raw = req + STILL_FRAMES
    v_tokens = max(2, math.ceil((needed_raw - 1 - tail) / 4) + 1)
    decoded = 1 + 4 * (v_tokens - 1) + tail - STILL_FRAMES
    if decoded > MAX_MAGI2_FRAMES:
        raise ValueError(
            f"MAGI-2 scene requires {decoded} frames ({decoded / fps:.1f}s at {fps:g} fps), "
            f"exceeding the {MAX_MAGI2_FRAMES}-frame safety cap."
        )
    return decoded, decoded / fps


def _magi2_frame_length(seconds: float, fps: float) -> tuple[int, float]:
    seconds = float(seconds)
    fps = float(fps)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("MAGI-2 shot duration must be a finite positive number.")
    requested = max(1, int(math.ceil(seconds * fps - 1e-9)))
    return _magi2_frame_length_at_least(requested, fps)


def _validate_magi2_length(length: Any, fps: float, label: str) -> tuple[int, float]:
    req = int(length)
    if req < 1 or req > MAX_MAGI2_FRAMES:
        raise ValueError(f"{label} must be between 1 and {MAX_MAGI2_FRAMES} frames; got {req}.")
    return _magi2_frame_length_at_least(req, fps)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _safe_name(value: str, fallback: str = "magi2_chain") -> str:
    path = str(value or "").replace("\\", "/").strip().strip("/")
    if "/" in path:
        parts = [re.sub(r"[^A-Za-z0-9 ._-]+", "_", part).strip(" .")[:96] for part in path.split("/")]
        parts = [part for part in parts if part]
        if parts:
            return "/".join(parts[:8])
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip("._-")
    return (text or fallback)[:96]


def _prompt_text(value: Any, label: str) -> str:
    if isinstance(value, list):
        if not all(isinstance(line, str) for line in value):
            raise ValueError(f"{label} line arrays may contain only strings.")
        return "\n".join(value).strip()
    return str(value or "").strip()


def _parse_scene_range(value: Any, total: int, fallback_start: int) -> tuple[int, int]:
    total = int(total)
    fallback_start = int(fallback_start)
    text = str(value or "").strip()
    if not text:
        start, end = fallback_start, total
    else:
        compact = re.sub(r"\s+", "", text)
        if "," in compact:
            raise ValueError(
                "scene_range supports one contiguous inclusive range only, such as '3' or '3:8'."
            )
        match = re.fullmatch(r"(\d+)(?::(\d+))?", compact)
        if match is None:
            raise ValueError("scene_range must be blank, '3', or '3:8'.")
        start = int(match.group(1))
        end = int(match.group(2) or start)
    if start < 1 or start > total:
        raise ValueError(f"scene_range start must be between 1 and {total}.")
    if end < start or end > total:
        raise ValueError(f"scene_range end must be between {start} and {total}.")
    return start, end


def _derived_seed(base_seed: int, index: int, shot_id: str) -> int:
    payload = f"{int(base_seed)}:{int(index)}:{shot_id}"
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def _history_contract(plan: dict[str, Any], through_index: int) -> dict[str, Any]:
    shots = []
    for shot in plan["shots"][:int(through_index)]:
        shots.append({
            "id": shot["id"],
            "prompt_hash": shot.get("history_prompt_hash", shot["prompt_hash"]),
            "seed": shot["seed"],
            "steps": shot["steps"],
            "raw_frames": shot["raw_frames"],
            "delivered_frames": shot["delivered_frames"],
            "generation_start_frame": shot["generation_start_frame"],
        })
    return {
        "version": PLAN_VERSION,
        "compatibility": plan["compatibility"],
        "shots": shots,
    }


def _history_hash(plan: dict[str, Any], through_index: int) -> str:
    return _fingerprint(_history_contract(plan, through_index))


def _audio_fingerprint(audio: dict[str, Any]) -> str:
    waveform = audio["waveform"].detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(int(audio["sample_rate"])).encode("ascii"))
    digest.update(str(tuple(int(part) for part in waveform.shape)).encode("ascii"))
    digest.update(str(waveform.dtype).encode("ascii"))
    digest.update(memoryview(waveform.numpy()).cast("B"))
    return digest.hexdigest()


def _tensor_fingerprint(value: Any) -> str:
    if torch is None or not torch.is_tensor(value):
        raise ValueError("External video fingerprinting requires a tensor.")
    digest = hashlib.sha256()
    digest.update(str(tuple(int(part) for part in value.shape)).encode("ascii"))
    digest.update(str(value.dtype).encode("ascii"))
    chunks = value.detach().split(8, dim=0) if value.ndim else (value.detach(),)
    for chunk in chunks:
        cpu = chunk.to(device="cpu").contiguous()
        digest.update(memoryview(cpu.numpy()).cast("B"))
    return digest.hexdigest()


def _validate_audio(
    audio: Mapping[str, Any],
    label: str,
    expected_frames: int | None = None,
    fps: float = DEFAULT_CHAIN_FPS,
) -> tuple[Any, int]:
    if not isinstance(audio, Mapping) or "waveform" not in audio:
        raise ValueError(f"{label} must be a ComfyUI AUDIO value.")
    waveform = audio["waveform"]
    if not torch.is_tensor(waveform) or waveform.ndim not in (1, 2, 3):
        raise ValueError(f"{label} waveform must be a 1D, 2D, or 3D tensor.")
    sample_rate = int(audio.get("sample_rate", 0))
    if sample_rate <= 0:
        raise ValueError(f"{label} sample rate must be positive.")
    samples = int(waveform.shape[-1])
    if samples < 1:
        raise ValueError(f"{label} waveform is empty.")
    if expected_frames is not None:
        expected = int(round(int(expected_frames) / float(fps) * sample_rate))
        if samples != expected:
            raise ValueError(
                f"{label} contains {samples} samples at {sample_rate} Hz; expected {expected} "
                f"for {int(expected_frames)} delivered frames at {float(fps):g} fps. "
                "Wire decoded audio through Simple MAGI-2 Trim + Lock Audio."
            )
    return waveform, sample_rate


def _audio_is_silent(waveform: Any) -> bool:
    return float(waveform.detach().abs().max().item()) <= 1e-6


def _pad_audio_to_samples(audio: dict[str, Any], samples: int, label: str) -> dict[str, Any]:
    waveform, sample_rate = _validate_audio(audio, label)
    target = int(samples)
    current = int(waveform.shape[-1])
    if current >= target:
        return {"waveform": waveform[..., :target], "sample_rate": sample_rate}
    shape = list(waveform.shape)
    shape[-1] = target - current
    padding = torch.zeros(shape, dtype=waveform.dtype, device=waveform.device)
    return {"waveform": torch.cat((waveform, padding), dim=-1), "sample_rate": sample_rate}


def _audio_waveform_3d(audio: dict[str, Any], label: str) -> tuple[Any, int]:
    waveform, sample_rate = _validate_audio(audio, label)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    else:
        waveform = waveform[:1]
    channels = int(waveform.shape[1])
    if channels not in (1, 2):
        raise ValueError(f"{label} must be mono or stereo; got {channels} channels.")
    return waveform, sample_rate


def _resample_audio_exact(
    audio: dict[str, Any], sample_rate: int, samples: int, channels: int, label: str
) -> dict[str, Any]:
    waveform, source_rate = _audio_waveform_3d(audio, label)
    sample_rate, samples, channels = int(sample_rate), int(samples), int(channels)
    waveform = waveform.to(dtype=torch.float32)
    if int(waveform.shape[1]) != channels:
        if int(waveform.shape[1]) == 1 and channels == 2:
            waveform = waveform.expand(-1, 2, -1)
        elif int(waveform.shape[1]) == 2 and channels == 1:
            waveform = waveform.mean(dim=1, keepdim=True)
    current = int(waveform.shape[-1])
    rate_adjusted = int(round(current * sample_rate / float(source_rate)))
    if source_rate != sample_rate and rate_adjusted > 0:
        waveform = F.interpolate(
            waveform.reshape(-1, 1, current), size=rate_adjusted, mode="linear", align_corners=False
        ).reshape(1, channels, rate_adjusted)
    current = int(waveform.shape[-1])
    if current < samples:
        padding = torch.zeros((1, channels, samples - current), dtype=waveform.dtype, device=waveform.device)
        waveform = torch.cat((waveform, padding), dim=-1)
    else:
        waveform = waveform[..., :samples]
    return {"waveform": waveform.detach().cpu().contiguous(), "sample_rate": sample_rate}


def _resample_audio_tail_exact(
    audio: dict[str, Any], sample_rate: int, samples: int, channels: int, label: str
) -> dict[str, Any]:
    waveform, source_rate = _audio_waveform_3d(audio, label)
    sample_rate, samples, channels = int(sample_rate), int(samples), int(channels)
    waveform = waveform.to(dtype=torch.float32)
    if int(waveform.shape[1]) != channels:
        if int(waveform.shape[1]) == 1 and channels == 2:
            waveform = waveform.expand(-1, 2, -1)
        elif int(waveform.shape[1]) == 2 and channels == 1:
            waveform = waveform.mean(dim=1, keepdim=True)
    current = int(waveform.shape[-1])
    rate_adjusted = int(round(current * sample_rate / float(source_rate)))
    if source_rate != sample_rate and rate_adjusted > 0:
        waveform = F.interpolate(
            waveform.reshape(-1, 1, current), size=rate_adjusted, mode="linear", align_corners=False
        ).reshape(1, channels, rate_adjusted)
    current = int(waveform.shape[-1])
    if current < samples:
        padding = torch.zeros((1, channels, samples - current), dtype=waveform.dtype, device=waveform.device)
        waveform = torch.cat((padding, waveform), dim=-1)
    else:
        waveform = waveform[..., current - samples:]
    return {"waveform": waveform.detach().cpu().contiguous(), "sample_rate": sample_rate}


def _validate_source_audio_hash(
    compatibility: dict[str, Any], source_audio: dict[str, Any] | None, usage: str
) -> None:
    if source_audio is None:
        raise ValueError(f"{usage} requires source_audio.")
    _validate_audio(source_audio, f"{usage} source audio")
    expected = str(compatibility.get("source_audio_hash") or "")
    if not expected or expected == "none":
        raise ValueError(f"{usage} has no source-audio fingerprint to validate.")
    if _audio_fingerprint(source_audio) != expected:
        raise ValueError(f"{usage} received a different source waveform than Loop Start.")


def _source_audio_from_vhs(prompt: Any, unique_id: Any, seconds: float) -> dict[str, Any] | None:
    """Extract original audio from an upstream VHS_LoadVideo node if present."""
    def uses_source(node_id, source_id, visited=None):
        if str(node_id) == str(source_id):
            return True
        visited = set() if visited is None else visited
        if str(node_id) in visited:
            return False
        visited.add(str(node_id))
        node = (prompt or {}).get(str(node_id), {})
        return any(
            uses_source(val[0], source_id, visited)
            for val in (node.get("inputs") or {}).values()
            if isinstance(val, list) and len(val) == 2
        )

    loaders = [
        node for nid, node in (prompt or {}).items()
        if isinstance(node, dict) and node.get("class_type") == "VHS_LoadVideo"
        and uses_source(unique_id, nid)
    ]
    if len(loaders) != 1:
        raise ValueError("Original video audio requires one upstream VHS Load Video node.")
    selected = (loaders[0].get("inputs") or {}).get("video")
    if not isinstance(selected, str):
        raise ValueError("Select the source video directly in VHS Load Video.")
    path = Path(folder_paths.get_annotated_filepath(selected)).resolve()
    if not path.is_file():
        raise ValueError("Selected VHS input video file was not found.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = None
    if not ffmpeg:
        raise RuntimeError("Original video audio extraction requires ffmpeg.")
    result = subprocess.run(
        [
            ffmpeg, "-v", "error", "-nostdin", "-i", str(path),
            "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-af", "aresample=44100:async=1:first_pts=0,apad",
            "-t", f"{float(seconds):.9f}",
            "-ar", "44100", "-ac", "2", "-f", "f32le", "pipe:1",
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        msg = result.stderr.decode("utf-8", "replace")
        if "matches no streams" in msg or "does not contain any stream" in msg:
            return None
        raise RuntimeError("FFmpeg could not read original audio: " + msg.strip()[-300:])
    waveform = torch.from_numpy(np.frombuffer(result.stdout, dtype=np.float32).copy()).reshape(-1, 2).T.unsqueeze(0)
    samples = round(float(seconds) * 44100)
    waveform = waveform[..., :samples]
    if waveform.shape[-1] < samples:
        waveform = F.pad(waveform, (0, samples - waveform.shape[-1]))
    return {"waveform": waveform.contiguous(), "sample_rate": 44100}


def _external_context_contract(external_context: dict[str, Any]) -> dict[str, Any]:
    frames = external_context.get("context_frames")
    audio = external_context.get("context_audio")
    return {
        "version": int(external_context.get("version", 0)),
        "base_plan_hash": str(external_context.get("base_plan_hash") or ""),
        "context_frames": int(getattr(frames, "shape", (0,))[0]),
        "context_frames_sha256": _tensor_fingerprint(frames),
        "context_audio_sha256": _audio_fingerprint(audio) if isinstance(audio, dict) else "none",
    }


def _plan_with_external_context(
    plan: dict[str, Any], external_context: dict[str, Any] | None
) -> dict[str, Any]:
    if external_context is None:
        return plan
    if not isinstance(external_context, dict):
        raise ValueError("external_context must come from Simple MAGI-2 Existing Video or Previous Clip.")
    expected_base = str(plan.get("base_plan_hash") or plan["plan_hash"])
    if str(external_context.get("base_plan_hash") or "") != expected_base:
        raise ValueError("Existing-video context was prepared for a different Plan.")
    contract = _external_context_contract(external_context)
    context_hash = _fingerprint(contract)
    if context_hash != str(external_context.get("context_hash") or ""):
        raise ValueError("Existing-video context changed after preparation.")

    span = int(contract["context_frames"])
    configured = int(plan["compatibility"]["context_length"])
    if span != configured:
        raise ValueError(f"Existing-video context contains {span} frames; plan expects {configured}.")

    fps = _fps_of(plan)
    pre_still_drop = int(plan["compatibility"].get("pre_still_trim", 0))
    prepared = dict(plan)
    prepared["base_plan_hash"] = expected_base
    prepared["shots"] = [dict(shot) for shot in plan["shots"]]
    prepared["compatibility"] = dict(plan["compatibility"])
    prepared["compatibility"].update({
        "external_context_hash": context_hash,
        "external_context_frames": span,
    })
    prelude = external_context.get("prelude")
    prepared["prelude"] = _json_document(prelude) if isinstance(prelude, dict) else None

    stitched_frames = 0
    anchor_mode = prepared["compatibility"]["anchor_mode"]
    for offset, shot in enumerate(prepared["shots"]):
        raw_frames = int(shot["raw_frames"])
        duration_compensated = bool(shot.get("duration_compensated", shot.get("duration_based", False)))
        requested_delivered = int(shot.get("requested_delivered_frames", raw_frames))
        if offset == 0:
            if anchor_mode == "head":
                if duration_compensated:
                    raw_frames, sec = _magi2_frame_length_at_least(
                        requested_delivered + span + pre_still_drop, fps
                    )
                    shot["raw_frames"] = raw_frames
                    shot["seconds"] = sec
                    delivered_frames = requested_delivered
                elif raw_frames <= span + pre_still_drop:
                    raise ValueError(
                        f"Scene 1 has {raw_frames} raw frames, not enough for {span}-frame overlap."
                    )
                else:
                    delivered_frames = raw_frames - span - pre_still_drop
                generation_start = -span
            else:
                generation_start = 0
                delivered_frames = raw_frames - pre_still_drop
            shot["external_context_frames"] = span
        elif anchor_mode == "head":
            generation_start = stitched_frames - configured
            delivered_frames = (
                requested_delivered if duration_compensated else raw_frames - configured - pre_still_drop
            )
        else:
            generation_start = stitched_frames
            delivered_frames = raw_frames - pre_still_drop
        shot["generation_start_frame"] = generation_start
        shot["delivered_frames"] = delivered_frames
        shot["seconds"] = raw_frames / fps
        shot["audio_start_seconds"] = max(0, generation_start) / fps
        shot["audio_duration_seconds"] = raw_frames / fps
        stitched_frames += delivered_frames

    for shot in prepared["shots"][:-1]:
        if int(shot["delivered_frames"]) < configured:
            raise ValueError(
                f"Shot {shot['index']} delivers {shot['delivered_frames']} frames, "
                f"less than required {configured} context frames."
            )

    prepared["total_delivered_frames"] = stitched_frames
    prepared["plan_hash"] = _fingerprint({
        "base_plan_hash": expected_base,
        "external_context_hash": context_hash,
    })
    cfg = prepared["compatibility"]
    prepared["summary"] = (
        f"{len(prepared['shots'])} clips; {stitched_frames} delivered frames "
        f"({stitched_frames / fps:.2f}s at {fps:g} fps) at {cfg['width']}x{cfg['height']}; "
        f"context={configured}; audio={cfg['audio_mode']}; imported video; run={prepared['run_name']}"
    )
    return prepared


def _plan_with_source_audio(
    plan: dict[str, Any], source_audio: Mapping[str, Any] | None
) -> dict[str, Any]:
    fps = _fps_of(plan)
    if isinstance(source_audio, Mapping) and source_audio.get("_vhs_no_audio", False):
        plan = dict(plan)
        plan["compatibility"] = dict(plan["compatibility"])
        plan["compatibility"]["audio_mode"] = "generated_audio"
        source_audio = None
    mode = plan["compatibility"]["audio_mode"]
    if mode in ("source_track", "source_plus_timeline", "source_intro_generated"):
        if source_audio is None:
            raise ValueError(f"MAGI-2 chain audio mode {mode} requires source_audio on Loop Start.")
        waveform, sample_rate = _validate_audio(source_audio, "Loop Start source audio", fps=fps)
        required_samples = int(round(int(plan["total_delivered_frames"]) / fps * sample_rate))
        silent_padding = False
        if mode != "source_intro_generated" and int(waveform.shape[-1]) < required_samples:
            if _audio_is_silent(waveform):
                silent_padding = True
            else:
                raise ValueError(
                    f"Source audio is too short ({waveform.shape[-1]} samples; need {required_samples})."
                )
        source_hash = _audio_fingerprint(source_audio)
    else:
        source_hash = "none"
        silent_padding = False

    prepared = dict(plan)
    prepared["base_plan_hash"] = str(plan.get("base_plan_hash") or plan["plan_hash"])
    prepared["compatibility"] = dict(plan["compatibility"])
    prepared["compatibility"]["source_audio_hash"] = source_hash
    prepared["compatibility"]["source_audio_silent_padding"] = silent_padding
    if mode == "source_intro_generated" and source_audio is not None:
        waveform, sample_rate = _validate_audio(source_audio, "Intro source audio", fps=fps)
        available_seconds = int(waveform.shape[-1]) / float(sample_rate)
        first_seconds = float(plan["shots"][0].get("audio_duration_seconds", int(plan["shots"][0]["raw_frames"]) / fps))
        planned_intro = max(0.1, first_seconds - 2.0)
        prepared["compatibility"]["source_audio_intro_seconds"] = min(planned_intro, available_seconds)
        prepared["compatibility"]["source_audio_intro_target_seconds"] = planned_intro
    if plan["compatibility"].get("external_context_hash"):
        prepared["plan_hash"] = _fingerprint({
            "prepared_plan_hash": plan["plan_hash"],
            "source_audio_hash": source_hash,
        })
    else:
        prepared["plan_hash"] = _fingerprint({
            "base_plan_hash": plan["plan_hash"],
            "source_audio_hash": source_hash,
        })
    return prepared


def _plan_with_review_revision(
    plan: dict[str, Any], index: int, scene_prompt: str, seed: int
) -> dict[str, Any]:
    index = int(index)
    scene_prompt = str(scene_prompt or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    prefix = str(plan.get("prompt_prefix") or "").strip()
    if not scene_prompt and not prefix:
        raise ValueError("Review retry requires a scene prompt or shared prompt.")
    seed = int(seed)
    if seed < 0 or seed > MAX_SEED:
        raise ValueError("Review retry seed is outside uint64 range.")
    revised = dict(plan)
    revised["shots"] = [dict(shot) for shot in plan["shots"]]
    shot = revised["shots"][index - 1]
    full_prompt = "\n\n".join(part for part in (prefix, scene_prompt) if part)
    shot["scene_prompt"] = scene_prompt
    shot["prompt"] = full_prompt
    shot["prompt_hash"] = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
    shot["seed"] = seed

    overrides = dict(revised.get("review_overrides") or {})
    overrides[str(index)] = {"scene_prompt": scene_prompt, "prompt_hash": shot["prompt_hash"], "seed": seed}
    revised["review_overrides"] = overrides
    revision_contract = {
        "base_plan_hash": str(revised.get("base_plan_hash") or revised["plan_hash"]),
        "source_audio_hash": str(revised.get("compatibility", {}).get("source_audio_hash") or "none"),
        "review_overrides": overrides,
    }
    ext_hash = str(revised.get("compatibility", {}).get("external_context_hash") or "none")
    if ext_hash != "none":
        revision_contract["external_context_hash"] = ext_hash
    revised["plan_hash"] = _fingerprint(revision_contract)
    return revised


def _normalize_plan(
    plan_json: str,
    run_name: str,
    width: int,
    height: int,
    fps: float,
    context_length: int,
    encode_mode: str,
    anchor_mode: str,
    crop: str,
    audio_mode: str,
    audio_context_length: int,
    default_duration_seconds: float,
    default_steps: int,
    base_seed: int,
    segment_crf: int,
    generation_fingerprint: str = "",
    preserve_delivered_duration: bool = True,
    compensate_final_overlap_loss: bool = False,
    pre_still_trim: int = 0,
) -> dict[str, Any]:
    try:
        raw = json.loads(str(plan_json or ""))
    except json.JSONDecodeError as exc:
        raise ValueError(f"MAGI-2 Chain Plan JSON is invalid: {exc}") from exc
    if isinstance(raw, list):
        raw = {"shots": raw}
    if not isinstance(raw, dict):
        raise ValueError("MAGI-2 Chain Plan must be a JSON object or list of shots.")

    raw_shots = raw.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        raise ValueError("MAGI-2 Chain Plan requires a non-empty 'shots' list.")
    if len(raw_shots) > MAX_SHOTS:
        raise ValueError(f"MAGI-2 Chain Plan supports at most {MAX_SHOTS} shots.")

    width, height = int(width), int(height)
    if width < 64 or height < 64 or width % 16 or height % 16:
        raise ValueError("MAGI-2 width and height must be multiples of 16 (at least 64).")
    fps = float(fps)
    if not any(abs(fps - allowed) < 1e-3 for allowed in SUPPORTED_FPS):
        raise ValueError(f"MAGI-2 fps must be one of {SUPPORTED_FPS}; got {fps}.")
    fps = 25.0 if abs(fps - 25.0) < 1e-3 else 12.5

    context_length = int(context_length)
    if context_length not in MAGI2_CONTEXT_LENGTHS:
        raise ValueError(f"MAGI-2 context length must be one of {MAGI2_CONTEXT_LENGTHS}; got {context_length}.")
    if audio_mode not in AUDIO_MODES:
        raise ValueError(f"Unknown audio mode {audio_mode!r}.")

    default_steps = max(1, min(10000, int(default_steps)))
    base_seed = max(0, min(MAX_SEED, int(base_seed)))
    segment_crf = max(0, min(51, int(segment_crf)))
    pre_still_trim = max(0, int(pre_still_trim))

    defaults = raw.get("defaults") if isinstance(raw.get("defaults"), dict) else {}
    default_duration = float(defaults.get("duration_seconds", raw.get("duration_seconds", default_duration_seconds)))
    default_steps = int(defaults.get("steps", raw.get("steps", default_steps)))

    prompt_prefix = _prompt_text(raw.get("prompt_prefix", raw.get("global_prompt", "")), "prompt_prefix")
    seen_ids: set[str] = set()
    shots: list[dict[str, Any]] = []
    stitched_frames = 0

    for offset, item in enumerate(raw_shots):
        index = offset + 1
        if isinstance(item, str):
            item = {"prompt": item}
        if not isinstance(item, dict):
            raise ValueError(f"Shot {index} must be an object or prompt string.")

        shot_id = _safe_name(item.get("id", f"clip_{index:04d}"), f"clip_{index:04d}")
        if shot_id in seen_ids:
            raise ValueError(f"Duplicate shot id {shot_id!r}.")
        seen_ids.add(shot_id)

        scene_prompt = _prompt_text(item.get("prompt", ""), f"Shot {index} prompt")
        if not scene_prompt and not prompt_prefix:
            raise ValueError(f"Shot {index} ({shot_id}) requires a prompt.")
        prompt = "\n\n".join(part for part in (prompt_prefix, scene_prompt) if part)

        explicit_length = item.get("length", item.get("frames"))
        duration_based = explicit_length is None
        if explicit_length is None:
            duration = float(item.get("duration_seconds", default_duration))
            requested_delivered_frames, _ = _magi2_frame_length(duration, fps)
            raw_frames, _ = _magi2_frame_length_at_least(requested_delivered_frames + pre_still_trim, fps)
        else:
            raw_frames, _ = _validate_magi2_length(explicit_length, fps, f"Shot {index} length")
            requested_delivered_frames = max(1, raw_frames - pre_still_trim)

        if index == 1:
            generation_start_frame = 0
            delivered_frames = max(1, raw_frames - pre_still_trim)
        else:
            if anchor_mode == "head":
                generation_start_frame = stitched_frames - context_length
                if duration_based and preserve_delivered_duration:
                    raw_frames, _ = _magi2_frame_length_at_least(
                        requested_delivered_frames + context_length + pre_still_trim, fps
                    )
                    delivered_frames = requested_delivered_frames
                else:
                    if raw_frames <= context_length + pre_still_trim:
                        raw_frames, _ = _magi2_frame_length_at_least(
                            context_length + pre_still_trim + 4, fps
                        )
                    delivered_frames = raw_frames - context_length - pre_still_trim
            else:
                generation_start_frame = stitched_frames
                delivered_frames = max(1, raw_frames - pre_still_trim)

        explicit_delivered = item.get("delivered_frames")
        if explicit_delivered is not None:
            delivered_frames = int(explicit_delivered)
            requested_delivered_frames = delivered_frames

        steps = max(1, min(10000, int(item.get("steps", default_steps))))
        seed_val = item.get("seed")
        seed = _derived_seed(base_seed, index, shot_id) if seed_val is None else int(seed_val)
        if seed < 0 or seed > MAX_SEED:
            raise ValueError(f"Shot {index} seed is outside uint64 range.")

        shot = {
            "index": index,
            "id": shot_id,
            "scene_prompt": scene_prompt,
            "prompt": prompt,
            "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "seed": seed,
            "steps": steps,
            "raw_frames": raw_frames,
            "seconds": raw_frames / fps,
            "delivered_frames": delivered_frames,
            "requested_delivered_frames": requested_delivered_frames,
            "duration_based": duration_based,
            "duration_compensated": bool(duration_based and preserve_delivered_duration),
            "generation_start_frame": generation_start_frame,
            "audio_start_seconds": max(0, int(item.get("audio_start_frame", generation_start_frame))) / fps,
            "audio_duration_seconds": raw_frames / fps,
        }
        shots.append(shot)
        stitched_frames += delivered_frames

    if bool(compensate_final_overlap_loss) and len(shots) > 1:
        recovered_frames = (len(shots) - 1) * context_length
        last = shots[-1]
        longest_other = max(int(s["raw_frames"]) for s in shots[:-1])
        ceiling = min(MAX_MAGI2_FRAMES, max(2 * longest_other, int(last["raw_frames"])))
        while recovered_frames > 0:
            cand_raw, _ = _magi2_frame_length_at_least(
                int(last["delivered_frames"]) + recovered_frames + context_length + pre_still_trim, fps
            )
            if cand_raw <= ceiling:
                break
            recovered_frames -= 1
        desired_delivered = int(last["delivered_frames"]) + recovered_frames
        comp_raw, comp_sec = _magi2_frame_length_at_least(
            desired_delivered + context_length + pre_still_trim, fps
        )
        last["raw_frames"] = comp_raw
        last["seconds"] = comp_sec
        last["delivered_frames"] = desired_delivered
        last["requested_delivered_frames"] = desired_delivered
        last["audio_duration_seconds"] = comp_sec
        last["duration_compensated"] = True
        stitched_frames += recovered_frames

    for shot in shots[:-1]:
        if shot["delivered_frames"] < context_length:
            raise ValueError(
                f"Shot {shot['index']} ({shot['id']}) delivers {shot['delivered_frames']} frames, "
                f"but the next clip requires {context_length} context frames. Increase scene duration."
            )

    compatibility = {
        "fps": fps,
        "width": width,
        "height": height,
        "context_length": context_length,
        "encode_mode": encode_mode,
        "anchor_mode": anchor_mode,
        "crop": crop,
        "audio_mode": audio_mode,
        "audio_context_length": max(0, int(audio_context_length)),
        "pre_still_trim": pre_still_trim,
        "segment_crf": segment_crf,
        "generation_fingerprint": str(generation_fingerprint or "").strip(),
    }
    plan = {
        "version": PLAN_VERSION,
        "run_name": _safe_name(run_name, "magi2_chain"),
        "director_mode": str(raw.get("director_mode") or "Continuous Story"),
        "prompt_prefix": prompt_prefix,
        "shots": shots,
        "compatibility": compatibility,
        "segment_crf": segment_crf,
        "total_delivered_frames": stitched_frames,
    }
    plan["plan_hash"] = _fingerprint({
        "director_mode": plan["director_mode"],
        "compatibility": compatibility,
        "shots": [{k: v for k, v in s.items() if k not in ("prompt", "scene_prompt")} for s in shots],
    })
    plan["summary"] = (
        f"{len(shots)} clips; {stitched_frames} delivered frames ({stitched_frames / fps:.2f}s at {fps:g} fps) "
        f"at {width}x{height}; context={context_length}; audio={audio_mode}; run={plan['run_name']}"
    )
    return plan


def _output_root() -> str:
    return os.path.abspath(folder_paths.get_output_directory())


def _run_dir(plan: dict[str, Any]) -> str:
    root = _output_root()
    path = os.path.abspath(os.path.join(root, plan["run_name"]))
    if os.path.commonpath([root, path]) != root or path == root:
        raise ValueError("MAGI-2 chain run path escapes ComfyUI output directory.")
    return path


def _relative_output_path(path: str) -> str:
    return os.path.relpath(os.path.abspath(path), _output_root())


def _absolute_output_path(path: str) -> str:
    resolved = os.path.abspath(path) if os.path.isabs(path) else os.path.abspath(os.path.join(_output_root(), path))
    root = _output_root()
    if os.path.commonpath([root, resolved]) != root:
        raise ValueError("MAGI-2 chain artifact path escapes output directory.")
    return resolved


def _video_output_item(path: str) -> dict[str, str]:
    relative = _relative_output_path(path)
    return {
        "filename": os.path.basename(relative),
        "subfolder": os.path.dirname(relative),
        "type": "output",
    }


def _final_review_preview_key(document: dict[str, Any]) -> tuple[str, str]:
    return (
        _safe_name(document.get("run_name"), "magi2_chain"),
        str(document.get("plan_hash") or ""),
    )


def _publish_final_review_preview(manifest: dict[str, Any], final_path: str, status: str) -> None:
    if manifest.get("format") != "magi2_chain_manifest_v1":
        return
    pending = _PENDING_FINAL_REVIEW_PREVIEWS.get(_final_review_preview_key(manifest))
    if pending is None or PromptServer is None or PromptServer.instance is None:
        return
    payload = {
        "token": pending["token"],
        "node_id": pending["node_id"],
        "action": "final",
        "status": status,
        "final_video": _video_output_item(final_path),
    }
    try:
        PromptServer.instance.send_sync("simple_magi2_chain_review_resolved", payload, pending.get("client_id"))
    except Exception as exc:
        _LOG.warning("Simple MAGI-2 could not publish final video to Review: %s", exc)


def _artifact_paths(plan: dict[str, Any], index: int) -> dict[str, str]:
    run_dir = _run_dir(plan)
    return {
        "run_dir": run_dir,
        "segment": os.path.join(run_dir, "previews", "base", f"clip_{index:04d}.mp4"),
        "checkpoint": os.path.join(run_dir, "checkpoints", f"clip_{index:04d}.safetensors"),
        "metadata": os.path.join(run_dir, "checkpoints", f"clip_{index:04d}.json"),
    }


def _run_archive_paths(plan: dict[str, Any]) -> dict[str, str]:
    run_dir = _run_dir(plan)
    return {
        "plan": os.path.join(run_dir, "plan.json"),
        "workflow": os.path.join(run_dir, "workflow.json"),
        "api_prompt": os.path.join(run_dir, "api_prompt.json"),
    }


def _versioned_path(path: str, transaction: str) -> str:
    stem, ext = os.path.splitext(path)
    return f"{stem}.{transaction}{ext}"


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _safe_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _atomic_text(path: str, value: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary, "wb") as handle:
            handle.write(str(value).encode("utf-8"))
        os.replace(temporary, path)
    finally:
        _safe_unlink(temporary)


def _atomic_json(path: str, value: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        _safe_unlink(temporary)


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _cleanup_previous_artifacts(
    plan: dict[str, Any], index: int, previous_metadata: Any, keep: set[str]
) -> None:
    if not isinstance(previous_metadata, dict):
        return
    previous = previous_metadata.get("segment")
    if not isinstance(previous, dict):
        return
    canonical = _artifact_paths(plan, index)
    allowed = {
        "segment": os.path.dirname(canonical["segment"]),
        "checkpoint": os.path.dirname(canonical["checkpoint"]),
        "prompt_file": os.path.dirname(canonical["segment"]),
    }
    prefix = f"clip_{index:04d}"
    for key in ("segment", "checkpoint", "prompt_file"):
        val = previous.get(key)
        if not isinstance(val, str):
            continue
        try:
            path = _absolute_output_path(val)
        except (ValueError, OSError):
            continue
        if path in keep or os.path.dirname(path) != allowed[key] or not os.path.basename(path).startswith(prefix):
            continue
        try:
            _safe_unlink(path)
        except OSError:
            pass


def _effective_editor_plan(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt_prefix": str(plan.get("prompt_prefix") or ""),
        "shots": [{
            "id": shot["id"],
            "prompt": shot.get("scene_prompt", ""),
            "length": int(shot["raw_frames"]),
            "steps": int(shot["steps"]),
            "seed": str(int(shot["seed"])),
        } for shot in plan["shots"]],
    }


def _json_document(value: Any) -> Any:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, (dict, list)):
        return None
    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError):
        return None


def _write_run_archives(plan: dict[str, Any], api_prompt: Any = None, extra_pnginfo: Any = None) -> dict[str, str]:
    paths = _run_archive_paths(plan)
    archived_plan = dict(plan)
    archived_plan["format"] = "magi2_chain_plan_archive_v1"
    archived_plan["editor_plan"] = _effective_editor_plan(plan)
    _atomic_json(paths["plan"], archived_plan)

    doc_prompt = _json_document(api_prompt)
    if isinstance(doc_prompt, dict):
        _atomic_json(paths["api_prompt"], doc_prompt)

    workflow = extra_pnginfo.get("workflow") if isinstance(extra_pnginfo, dict) else None
    doc_wf = _json_document(workflow)
    if isinstance(doc_wf, dict):
        _atomic_json(paths["workflow"], doc_wf)

    return _available_run_archives(plan)


def _available_run_archives(plan: dict[str, Any]) -> dict[str, str]:
    paths = _run_archive_paths(plan)
    return {k: _relative_output_path(p) for k, p in paths.items() if os.path.isfile(p)}


def _archive_media_metadata(archives: Any) -> dict[str, str]:
    if not isinstance(archives, dict):
        return {}
    metadata = {}
    for archive_key, tag in (("api_prompt", "prompt"), ("workflow", "workflow"), ("plan", "magi2_plan")):
        val = archives.get(archive_key)
        if not isinstance(val, str):
            continue
        try:
            doc = _read_json(_absolute_output_path(val))
            metadata[tag] = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            continue
    return metadata


def _prompt_fields(plan: dict[str, Any], index: int) -> dict[str, Any]:
    shot = plan["shots"][int(index) - 1]
    return {
        "prompt_prefix": str(plan.get("prompt_prefix") or ""),
        "scene_prompt": str(shot.get("scene_prompt") or ""),
        "prompt": str(shot.get("prompt") or ""),
        "prompt_hash": str(shot["prompt_hash"]),
    }


def _tensor_cpu_clone(value: Any) -> Any:
    if torch is not None and torch.is_tensor(value):
        return value.detach().cpu().contiguous().clone()
    return value


def _compact_latent(latent: dict[str, Any]) -> dict[str, Any]:
    parts = _streams_from_latent(latent)
    if len(parts) < 2:
        raise ValueError("MAGI-2 Chain requires a sampled MAGI-2 AV latent with video and audio.")
    out = {"samples": [_tensor_cpu_clone(parts[0]), _tensor_cpu_clone(parts[1])]}
    if "magi2_still" in latent:
        out["magi2_still"] = int(latent["magi2_still"])
    if "magi2_lead" in latent:
        out["magi2_lead"] = int(latent["magi2_lead"])
    return out


def _public_segment(value: dict[str, Any]) -> dict[str, Any]:
    return {k: value[k] for k in (
        "index", "id", "segment", "checkpoint", "metadata",
        "prompt_file", "raw_frames", "delivered_frames", "history_hash",
        "prompt_prefix", "scene_prompt", "prompt", "prompt_hash", "archives",
        "seed", "steps", "sample_rate", "segment_sha256",
        "checkpoint_sha256", "prompt_file_sha256", "embedded_audio"
    ) if k in value}


def _verify_segment_artifacts(segment: dict[str, Any], index: int) -> None:
    if int(segment.get("index", -1)) != int(index):
        raise ValueError(f"MAGI-2 metadata slot {index} points to segment index {segment.get('index')!r}.")
    pairs = [("checkpoint", "checkpoint_sha256")]
    if segment.get("segment") or segment.get("segment_sha256"):
        pairs.insert(0, ("segment", "segment_sha256"))
    for key, hash_key in pairs:
        val = segment.get(key)
        expected_hash = str(segment.get(hash_key) or "")
        if not isinstance(val, str) or not expected_hash:
            raise ValueError(f"Clip {index} metadata has no verified {key} artifact.")
        artifact = _absolute_output_path(val)
        if not os.path.isfile(artifact):
            raise FileNotFoundError(f"Clip {index} {key} is missing: {artifact}")
        if _file_sha256(artifact) != expected_hash:
            raise ValueError(f"Clip {index} {key} failed SHA-256 check.")


def _load_resume_state(plan: dict[str, Any], start_clip: int) -> dict[str, Any]:
    previous_index = start_clip - 1
    segments = []
    previous_meta = None
    for index in range(1, previous_index + 1):
        paths = _artifact_paths(plan, index)
        if not os.path.isfile(paths["metadata"]):
            raise FileNotFoundError(f"Cannot resume clip {start_clip}: missing metadata for clip {index}.")
        metadata = _read_json(paths["metadata"])
        expected = _history_hash(plan, index)
        if metadata.get("history_hash") != expected:
            raise ValueError(f"Cannot resume clip {start_clip}: clip {index} settings/prompts/seeds changed.")
        segment = metadata.get("segment")
        _verify_segment_artifacts(segment, index)
        restored = _public_segment(segment)
        for k, v in _prompt_fields(plan, index).items():
            restored.setdefault(k, v)
        segments.append(restored)
        previous_meta = metadata

    checkpoint = _absolute_output_path(previous_meta["segment"]["checkpoint"])
    tensors = _st_load(checkpoint)
    missing = sorted({"context_frames", "video", "audio"} - set(tensors))
    if missing:
        raise ValueError(f"MAGI-2 checkpoint missing tensors: {missing}")
    return {
        "plan": plan,
        "index": start_clip,
        "previous_frames": tensors["context_frames"],
        "previous_latent": {"samples": [tensors["video"], tensors["audio"]], "magi2_still": STILL_FRAMES},
        "segments": segments,
        "resumed_from": previous_index,
    }


def _initial_state(
    plan: dict[str, Any],
    start_clip: int,
    end_clip: int | None = None,
    external_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total = len(plan["shots"])
    start_clip = int(start_clip)
    end_clip = total if end_clip is None else int(end_clip)
    if start_clip > 1:
        state = _load_resume_state(plan, start_clip)
    else:
        state = {
            "plan": plan,
            "index": 1,
            "previous_frames": external_context.get("context_frames") if isinstance(external_context, dict) else None,
            "previous_latent": external_context.get("previous_latent") if isinstance(external_context, dict) else None,
            "previous_audio": external_context.get("context_audio") if isinstance(external_context, dict) else None,
            "keystone_latent": external_context.get("keystone_latent") if isinstance(external_context, dict) else None,
            "external_context": bool(external_context is not None),
            "segments": [],
            "resumed_from": 0,
        }
    state["range_start"] = start_clip
    state["end_clip"] = end_clip
    return state


def _slice_audio(
    audio: dict[str, Any], start_seconds: float, duration_seconds: float, pad_silence: bool = False
) -> dict[str, Any]:
    waveform, sample_rate = _validate_audio(audio, "MAGI-2 source audio")
    total = int(waveform.shape[-1])
    start = max(0, int(round(float(start_seconds) * sample_rate)))
    end = max(start + 1, int(round((float(start_seconds) + float(duration_seconds)) * sample_rate)))
    if pad_silence and end > total:
        padded = _pad_audio_to_samples(audio, end, "MAGI-2 silent placeholder audio")
        return {"waveform": padded["waveform"][..., start:end], "sample_rate": sample_rate}
    if start >= total or end > total:
        raise ValueError("MAGI-2 source audio is shorter than the planned timeline.")
    return {"waveform": waveform[..., start:end], "sample_rate": sample_rate}


def _slice_audio_after_external_context(
    source_audio: dict[str, Any],
    external_audio: dict[str, Any] | None,
    raw_frames: int,
    lead_frames: int,
    pad_silence: bool,
    fps: float = DEFAULT_CHAIN_FPS,
) -> dict[str, Any]:
    waveform, sample_rate = _audio_waveform_3d(source_audio, "MAGI-2 source audio")
    channels = int(waveform.shape[1])
    total_samples = int(round(int(raw_frames) / float(fps) * sample_rate))
    lead_samples = min(total_samples, int(round(int(lead_frames) / float(fps) * sample_rate)))
    ext_samples = total_samples - lead_samples
    if int(waveform.shape[-1]) < ext_samples:
        if pad_silence and _audio_is_silent(waveform):
            extension = _pad_audio_to_samples({"waveform": waveform, "sample_rate": sample_rate}, ext_samples, "silent")["waveform"]
        else:
            raise ValueError("Extension soundtrack is shorter than Scene 1.")
    else:
        extension = waveform[..., :ext_samples]
    if external_audio is None:
        lead = torch.zeros((1, channels, lead_samples), dtype=extension.dtype, device=extension.device)
    else:
        lead = _resample_audio_tail_exact(
            external_audio, sample_rate, lead_samples, channels, "existing-video context audio"
        )["waveform"].to(device=extension.device, dtype=extension.dtype)
    return {"waveform": torch.cat((lead, extension), dim=-1), "sample_rate": sample_rate}


def _write_segment_video(
    images: Any, path: str, fps: float, crf: int, metadata: dict[str, Any] | None = None
) -> None:
    if av is None or torch is None:
        raise RuntimeError("MAGI-2 segment saving requires PyAV and torch.")
    if len(images.shape) != 4 or int(images.shape[0]) < 1:
        raise ValueError("Segment images must be [frames, height, width, channels].")
    height, width = int(images.shape[1]), int(images.shape[2])
    if width % 2 or height % 2:
        raise ValueError("H.264 segment dimensions must be even.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path[:-4] + ".tmp.mp4"
    _safe_unlink(temporary)
    container = None
    try:
        container = av.open(temporary, mode="w", options={"movflags": "use_metadata_tags+faststart"})
        if metadata:
            for k, v in metadata.items():
                if v is not None:
                    container.metadata[str(k)] = str(v)
        stream = container.add_stream("libx264", rate=_fps_fraction(fps))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(int(crf)), "preset": "medium"}
        for image in images:
            array = torch.clamp(image[..., :3] * 255.0, 0, 255).to(device="cpu", dtype=torch.uint8).numpy()
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        container = None
        os.replace(temporary, path)
    except Exception:
        if container is not None:
            container.close()
        _safe_unlink(temporary)
        raise


def _write_wav(audio: dict[str, Any], path: str) -> None:
    waveform = audio["waveform"]
    if len(waveform.shape) == 3:
        waveform = waveform[0]
    elif len(waveform.shape) == 1:
        waveform = waveform.unsqueeze(0)
    pcm = (torch.clamp(waveform, -1.0, 1.0).movedim(0, 1) * 32767.0).round().to(device="cpu", dtype=torch.int16).contiguous().numpy()
    with wave.open(path, "wb") as handle:
        handle.setnchannels(int(pcm.shape[1]))
        handle.setsampwidth(2)
        handle.setframerate(int(audio["sample_rate"]))
        handle.writeframes(pcm.tobytes())


def _external_video_frame_indices(frame_count: int, source_fps: float, target_fps: float) -> Any:
    frame_count = int(frame_count)
    source_fps = float(source_fps)
    target_fps = float(target_fps)
    if frame_count < 1 or source_fps <= 0 or target_fps <= 0:
        raise ValueError("Invalid external video frame count or fps.")
    target_count = max(1, int(round(frame_count * target_fps / source_fps)))
    return (torch.arange(target_count, dtype=torch.float64) * (source_fps / target_fps)).floor().to(dtype=torch.long).clamp(min=0, max=frame_count - 1)


def _resolve_video_inputs(
    source_video: Any, source_frames: Any, source_audio: Any, source_fps: float, label: str
) -> tuple[Any, Any, float, str]:
    if source_video is not None and source_frames is not None:
        raise ValueError(f"{label} received both source_video and source_frames; connect only one.")
    input_route = "decoded IMAGE/AUDIO"
    if source_video is not None:
        get_components = getattr(source_video, "get_components", None)
        if not callable(get_components):
            raise ValueError(f"{label} source_video must be a native ComfyUI VIDEO value.")
        components = get_components()
        source_frames = getattr(components, "images", None)
        source_fps = float(getattr(components, "frame_rate"))
        if source_audio is None:
            source_audio = getattr(components, "audio", None)
        input_route = "native VIDEO"
    elif source_frames is None:
        raise ValueError(f"{label} requires source_video or source_frames.")
    return source_frames, source_audio, float(source_fps), input_route


def _external_prelude_paths(plan: dict[str, Any], fingerprint: str) -> dict[str, str]:
    directory = os.path.join(_run_dir(plan), "source")
    stem = f"existing_video_{str(fingerprint)[:20]}"
    return {
        "video": os.path.join(directory, stem + ".mp4"),
        "audio": os.path.join(directory, stem + ".safetensors"),
        "metadata": os.path.join(directory, stem + ".json"),
    }


def _save_external_audio(audio: dict[str, Any], path: str) -> None:
    waveform, sample_rate = _audio_waveform_3d(audio, "prelude audio")
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        _st_save(
            {"waveform": waveform.detach().cpu().contiguous()},
            temporary,
            metadata={"format": "magi2_existing_video_audio_v1", "sample_rate": str(sample_rate)},
        )
        os.replace(temporary, path)
    finally:
        _safe_unlink(temporary)


class Magi2ChainExternalVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": (PLAN_TYPE, {"tooltip": "Active Simple MAGI-2 Chain Plan."}),
                "source_fps": ("FLOAT", {"default": 12.5, "min": 0.001, "max": 1000.0, "step": 0.01}),
                "prepend_original": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "source_video": ("VIDEO",),
                "source_frames": ("IMAGE",),
                "source_audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = (EXTERNAL_CONTEXT_TYPE, "STRING")
    RETURN_NAMES = ("external_context", "status")
    FUNCTION = "prepare"
    CATEGORY = "MAGI-2/Simple Chain"

    def prepare(
        self, plan, source_frames=None, source_fps=12.5, prepend_original=True, source_audio=None, source_video=None
    ):
        source_frames, source_audio, source_fps, input_route = _resolve_video_inputs(
            source_video, source_frames, source_audio, source_fps, "MAGI-2 existing-video adapter"
        )
        cfg = plan["compatibility"]
        target_fps = _fps_of(plan)
        context_length = int(cfg["context_length"])
        indices = _external_video_frame_indices(int(source_frames.shape[0]), float(source_fps), target_fps)
        normalized_count = int(indices.numel())
        if normalized_count < context_length:
            raise ValueError(
                f"Existing video becomes {normalized_count} frames at {target_fps:g} fps, "
                f"shorter than required {context_length} context frames."
            )

        selected_indices = indices if bool(prepend_original) else indices[-context_length:]
        selected = source_frames.index_select(0, selected_indices.to(device=source_frames.device))
        normalized = _resize(selected, int(cfg["width"]), int(cfg["height"]), cfg["crop"])
        context_frames = _tensor_cpu_clone(normalized[-context_length:])

        normalized_audio = None
        context_audio = None
        if source_audio is not None:
            _wf, source_rate = _audio_waveform_3d(source_audio, "existing-video source audio")
            normalized_samples = int(round(normalized_count / target_fps * source_rate))
            normalized_audio = _resample_audio_exact(
                source_audio, source_rate, normalized_samples, int(_wf.shape[1]), "existing-video source audio"
            )
            audio_ctx_frames = min(normalized_count, int(cfg["audio_context_length"]) or context_length)
            ctx_samples = int(round(audio_ctx_frames / target_fps * source_rate))
            context_audio = {
                "waveform": _tensor_cpu_clone(normalized_audio["waveform"][..., -ctx_samples:]),
                "sample_rate": source_rate,
            }

        external_context = {
            "version": 1,
            "base_plan_hash": str(plan.get("base_plan_hash") or plan["plan_hash"]),
            "context_frames": context_frames,
            "context_audio": context_audio,
            "prelude": None,
        }
        external_context["context_hash"] = _fingerprint(_external_context_contract(external_context))

        if bool(prepend_original):
            content_fp = _fingerprint({
                "frames": _tensor_fingerprint(normalized),
                "audio": _audio_fingerprint(normalized_audio) if normalized_audio is not None else "none",
                "fps": target_fps,
                "width": int(cfg["width"]),
                "height": int(cfg["height"]),
                "crop": cfg["crop"],
                "crf": int(plan["segment_crf"]),
            })
            paths = _external_prelude_paths(plan, content_fp)
            os.makedirs(os.path.dirname(paths["video"]), exist_ok=True)
            _write_segment_video(normalized, paths["video"], target_fps, int(plan["segment_crf"]))
            if normalized_audio is not None:
                _save_external_audio(normalized_audio, paths["audio"])
            prelude = {
                "format": "magi2_existing_video_prelude_v1",
                "prepend": True,
                "source_fingerprint": content_fp,
                "frame_count": normalized_count,
                "fps": target_fps,
                "width": int(cfg["width"]),
                "height": int(cfg["height"]),
                "duration_seconds": normalized_count / target_fps,
                "video": _relative_output_path(paths["video"]),
                "video_sha256": _file_sha256(paths["video"]),
                "source_fps": float(source_fps),
            }
            if normalized_audio is not None:
                prelude.update({
                    "audio": _relative_output_path(paths["audio"]),
                    "audio_sha256": _file_sha256(paths["audio"]),
                    "audio_sample_rate": int(normalized_audio["sample_rate"]),
                })
            _atomic_json(paths["metadata"], prelude)
            prelude["metadata"] = _relative_output_path(paths["metadata"])
            external_context["prelude"] = prelude

        status = (
            f"{input_route}: {int(source_frames.shape[0])} frames @ {source_fps:.2f} fps -> "
            f"{normalized_count} frames @ {target_fps:g} fps; {context_length}-frame context"
        )
        return external_context, status


class Magi2ChainPlan:
    @classmethod
    def INPUT_TYPES(cls):
        sample = json.dumps({
            "shots": [
                {"id": "intro", "prompt": "Describe the opening shot."},
                {"id": "continuation", "prompt": "Continue the same take."},
            ]
        }, indent=2)
        return {
            "required": {
                "plan_json": ("STRING", {"default": sample, "multiline": True, "dynamicPrompts": False}),
                "run_name": ("STRING", {"default": "magi2_chain"}),
                "generation_fingerprint": ("STRING", {"default": ""}),
                "width": ("INT", {"default": 896, "min": 64, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 16}),
                "fps": (list(SUPPORTED_FPS), {"default": 12.5}),
                "context_length": (list(MAGI2_CONTEXT_LENGTHS), {"default": 21}),
                "encode_mode": (["video", "frames"], {"default": "video"}),
                "anchor_mode": (["head", "before"], {"default": "head"}),
                "crop": (["disabled", "center"], {"default": "disabled"}),
                "audio_mode": (list(AUDIO_MODES), {"default": "generated_audio"}),
                "audio_context_length": ("INT", {"default": 21, "min": 0, "max": 240}),
                "default_duration_seconds": ("FLOAT", {"default": 5.0, "min": 0.5, "max": MAX_MAGI2_SECONDS, "step": 0.1}),
                "default_steps": ("INT", {"default": 16, "min": 1, "max": 10000}),
                "base_seed": ("INT", {"default": 42, "min": 0, "max": MAX_SEED}),
                "segment_crf": ("INT", {"default": 18, "min": 0, "max": 51}),
            },
            "optional": {
                "plan_json_input": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = (PLAN_TYPE, "STRING", "INT", "INT", "INT", "FLOAT")
    RETURN_NAMES = ("plan", "summary", "clip_count", "width", "height", "fps")
    OUTPUT_TOOLTIPS = (
        "Validated MAGI-2 chain plan.",
        "Human-readable plan summary.",
        "Number of scenes in the plan.",
        "Validated generation width (multiple of 16).",
        "Validated generation height (multiple of 16).",
        "Validated MAGI-2 frame rate (12.5 or 25.0).",
    )
    FUNCTION = "build"
    CATEGORY = "MAGI-2/Simple Chain"

    def build(
        self,
        plan_json,
        run_name,
        generation_fingerprint,
        width,
        height,
        fps,
        context_length,
        encode_mode,
        anchor_mode,
        crop,
        audio_mode,
        audio_context_length,
        default_duration_seconds,
        default_steps,
        base_seed,
        segment_crf,
        plan_json_input=None,
        _preserve_delivered_duration=True,
        _compensate_final_overlap_loss=False,
        _pre_still_trim=0,
    ):
        effective_json = plan_json_input if isinstance(plan_json_input, str) and plan_json_input.strip() else plan_json
        plan = _normalize_plan(
            effective_json,
            run_name,
            width,
            height,
            fps,
            context_length,
            encode_mode,
            anchor_mode,
            crop,
            audio_mode,
            audio_context_length,
            default_duration_seconds,
            default_steps,
            base_seed,
            segment_crf,
            generation_fingerprint,
            preserve_delivered_duration=_preserve_delivered_duration,
            compensate_final_overlap_loss=_compensate_final_overlap_loss,
            pre_still_trim=_pre_still_trim,
        )
        return (
            plan,
            plan["summary"],
            len(plan["shots"]),
            plan["compatibility"]["width"],
            plan["compatibility"]["height"],
            plan["compatibility"]["fps"],
        )


class Magi2ChainLoopStart:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": (PLAN_TYPE,),
                "start_clip": ("INT", {"default": 1, "min": 1, "max": MAX_SHOTS}),
            },
            "optional": {
                "scene_range": ("STRING", {"default": ""}),
                "source_audio": ("AUDIO",),
                "external_context": (EXTERNAL_CONTEXT_TYPE,),
            },
            "hidden": {"initial_state": (STATE_TYPE,)},
        }

    RETURN_TYPES = (FLOW_TYPE, STATE_TYPE, "STRING")
    RETURN_NAMES = ("flow", "state", "status")
    FUNCTION = "start"
    CATEGORY = "MAGI-2/Simple Chain"

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("NaN")

    def start(self, plan, start_clip, source_audio=None, scene_range="", external_context=None, initial_state=None):
        if initial_state is None:
            prepared = _plan_with_external_context(plan, external_context)
            prepared = _plan_with_source_audio(prepared, source_audio)
            r_start, r_end = _parse_scene_range(scene_range, len(prepared["shots"]), start_clip)
            state = _initial_state(
                prepared, r_start, r_end, external_context=external_context if r_start == 1 else None
            )
            if r_start == 1 and prepared["compatibility"]["audio_mode"] == "source_intro_generated":
                state["source_audio_intro"] = _slice_audio(
                    source_audio, 0.0, float(prepared["compatibility"]["source_audio_intro_seconds"])
                )
        else:
            state = dict(initial_state)
            prepared = state["plan"]
            if prepared.get("base_plan_hash") != plan.get("plan_hash"):
                raise ValueError("MAGI-2 chain plan changed during recursive execution.")
        end_clip = int(state.get("end_clip", len(prepared["shots"])))
        status = f"clip {state['index']}/{len(prepared['shots'])}; range {state.get('range_start', state['index'])}:{end_clip}"
        if state.get("resumed_from"):
            status += f"; resumed from clip {state['resumed_from']}"
        return "magi2_chain", state, status


class Magi2ChainCurrent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"state": (STATE_TYPE,)},
            "optional": {"source_audio": ("AUDIO",)},
        }

    RETURN_TYPES = (
        STATE_TYPE, "INT", "INT", "STRING", "STRING",
        "INT", "FLOAT", "FLOAT", "INT", "INT", "INT", "INT",
        "FLOAT", "FLOAT", "AUDIO", "STRING"
    )
    RETURN_NAMES = (
        "state", "clip_index", "clip_count", "shot_id", "prompt",
        "noise_seed", "seconds", "fps", "raw_frames", "steps", "width", "height",
        "audio_start", "audio_duration", "source_audio_slice", "status"
    )
    OUTPUT_TOOLTIPS = (
        "Current state for Context, Trim, Save, and Loop End.",
        "1-based scene index.",
        "Total scenes in plan.",
        "Scene ID.",
        "Full prompt for MAGI-2 Home Text Encode.",
        "Scene seed for MAGI-2 Home Sampler.",
        "Exact duration in seconds: connect directly to 'seconds' on MAGI-2 Home Empty Latent.",
        "Frame rate (12.5 or 25.0): connect to 'fps' on MAGI-2 Home Empty Latent.",
        "Raw frame count before overlap/pre-still trim.",
        "Sampler steps for MAGI-2 Home Sampler.",
        "Scene width (connect to MAGI-2 Home Empty Latent).",
        "Scene height (connect to MAGI-2 Home Empty Latent).",
        "Start time (s) of source audio slice.",
        "Duration (s) of source audio slice.",
        "Optional guide_audio slice for MAGI-2 Home Empty Latent.",
        "Status line.",
    )
    FUNCTION = "current"
    CATEGORY = "MAGI-2/Simple Chain"

    def current(self, state, source_audio=None):
        plan = state["plan"]
        fps = _fps_of(plan)
        index = int(state["index"])
        shot = plan["shots"][index - 1]
        cfg = plan["compatibility"]
        mode = cfg["audio_mode"]
        audio_slice = None
        if mode in ("source_track", "source_plus_timeline"):
            _validate_source_audio_hash(cfg, source_audio, "MAGI-2 Current Scene")
            ext_lead = int(shot.get("external_context_frames", 0))
            if index == 1 and ext_lead > 0:
                audio_slice = _slice_audio_after_external_context(
                    source_audio, state.get("previous_audio"), int(shot["raw_frames"]), ext_lead,
                    pad_silence=bool(cfg.get("source_audio_silent_padding")), fps=fps,
                )
            else:
                audio_slice = _slice_audio(
                    source_audio, shot["audio_start_seconds"], shot["audio_duration_seconds"],
                    pad_silence=bool(cfg.get("source_audio_silent_padding")),
                )
        elif mode == "source_intro_generated" and index == 1:
            audio_slice = state.get("source_audio_intro")

        seconds = float(shot.get("seconds", int(shot["raw_frames"]) / fps))
        status = (
            f"clip {index}/{len(plan['shots'])} {shot['id']}; "
            f"seconds={seconds:.2f}s ({fps:g} fps) raw={shot['raw_frames']}f "
            f"delivered={shot['delivered_frames']}f; seed={shot['seed']}"
        )
        return (
            state, index, len(plan["shots"]), shot["id"], shot["prompt"],
            shot["seed"], seconds, fps, shot["raw_frames"], shot["steps"],
            cfg["width"], cfg["height"], shot["audio_start_seconds"],
            shot["audio_duration_seconds"], audio_slice, status,
        )


class Magi2ChainContext:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "state": (STATE_TYPE,),
                "conditioning": ("CONDITIONING,MAGI2_TEXT,MAGI2_COND",),
                "vae": ("VAE", {"tooltip": "Wan 2.2 48-channel VAE."}),
                "latent": ("LATENT", {"tooltip": "Empty latent from MAGI-2 Home Empty Latent."}),
            },
            "optional": {
                "audio_vae": ("VAE", {"tooltip": "Optional audio_vae from MAGI-2 Home for KSampler."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "INT", "BOOLEAN", "LATENT")
    RETURN_NAMES = ("conditioning", "trim_frames", "is_continuation", "latent")
    FUNCTION = "apply"
    CATEGORY = "MAGI-2/Simple Chain"

    def apply(self, state, conditioning, vae, latent, audio_vae=None):
        index = int(state["index"])
        external_first = index == 1 and bool(state.get("external_context"))
        if index == 1 and not external_first:
            return _prepare_native_guide_conditioning(conditioning), 0, False, latent
        previous_frames = state.get("previous_frames")
        if previous_frames is None:
            raise ValueError("MAGI-2 continuation has no previous frame checkpoint.")
        plan = state["plan"]
        cfg = plan["compatibility"]
        fps = _fps_of(plan)
        use_audio = cfg["audio_mode"] in ("generated_audio", "source_plus_timeline", "source_intro_generated")
        prev_lat = state.get("previous_latent") if use_audio else None
        prev_aud = state.get("previous_audio") if (use_audio and external_first) else None
        cond, trim, out_latent = Magi2MotionContext().apply(
            conditioning=conditioning,
            vae=vae,
            latent=latent,
            context_frames=previous_frames,
            context_length=cfg["context_length"],
            crop=cfg["crop"],
            fps=fps,
            audio_context_length=cfg["audio_context_length"] if use_audio else 0,
            context_latent=prev_lat,
            audio_vae=audio_vae,
            context_audio=prev_aud,
        )
        return cond, trim, True, out_latent


class Magi2ChainSegmentSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "state": (STATE_TYPE,),
                "images": ("IMAGE", {"tooltip": "Delivered images AFTER Simple MAGI-2 Trim."}),
                "sampled_latent": ("LATENT", {"tooltip": "Raw latent output from MAGI-2 Home Sampler."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Delivered audio AFTER Simple MAGI-2 Trim."}),
                "delivery_images": ("IMAGE",),
                "show_preview": ("BOOLEAN", {"default": False}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = (SEGMENT_TYPE, "STRING")
    RETURN_NAMES = ("segment", "status")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "MAGI-2/Simple Chain"

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("NaN")

    def save(
        self, state, images, sampled_latent, audio=None, prompt=None,
        extra_pnginfo=None, delivery_images=None, show_preview=False
    ):
        plan = state["plan"]
        fps = _fps_of(plan)
        index = int(state["index"])
        shot = plan["shots"][index - 1]
        actual_frames = int(images.shape[0])
        expected_frames = int(shot["delivered_frames"])
        base_preview = bool(plan.get("base_preview", True))
        expected_images = expected_frames if base_preview else int(plan["compatibility"]["context_length"])
        if actual_frames != expected_images:
            raise ValueError(
                f"MAGI-2 clip {index} supplied {actual_frames} decoded frames; expected {expected_images} "
                f"(base_preview={base_preview}). Make sure MAGI-2 Home Decode has drop_last_frames=True "
                "and is wired through Simple MAGI-2 Trim."
            )

        mode = plan["compatibility"]["audio_mode"]
        if mode in ("generated_audio", "source_intro_generated") and audio is None:
            raise ValueError("Generated-audio mode requires decoded audio connected to Segment Save.")

        compact = _compact_latent(sampled_latent)
        context_length = int(plan["compatibility"]["context_length"])
        context_frames = _tensor_cpu_clone(images[-context_length:])
        parts = compact["samples"]
        tensors = {
            "context_frames": context_frames,
            "video": parts[0],
            "audio": parts[1],
        }
        sample_rate = 0
        if audio is not None:
            if mode == "source_track":
                sw, sr = _validate_audio(audio, f"clip {index} source audio", fps=fps)
                want = int(round(expected_frames / fps * sr))
                sw = sw[..., :want] if sw.shape[-1] >= want else F.pad(sw, (0, want - sw.shape[-1]))
                audio = {**audio, "waveform": sw.contiguous(), "sample_rate": sr}
            waveform, sample_rate = _validate_audio(
                audio, f"clip {index} delivered audio", expected_frames=expected_frames, fps=fps
            )
            tensors["delivered_audio"] = _tensor_cpu_clone(waveform)

        paths = _artifact_paths(plan, index)
        encode_scene_preview = bool(plan.get("base_preview", True)) or delivery_images is not None
        if encode_scene_preview:
            os.makedirs(os.path.dirname(paths["segment"]), exist_ok=True)
        os.makedirs(os.path.dirname(paths["checkpoint"]), exist_ok=True)
        archives = _write_run_archives(plan, prompt, extra_pnginfo)
        previous_metadata = _read_json(paths["metadata"]) if os.path.isfile(paths["metadata"]) else None

        transaction = uuid.uuid4().hex
        published_segment = _versioned_path(paths["segment"], transaction) if encode_scene_preview else None
        published_checkpoint = _versioned_path(paths["checkpoint"], transaction)
        published_prompt = os.path.splitext(published_segment or published_checkpoint)[0] + ".prompt.txt"
        checkpoint_tmp = f"{published_checkpoint}.{uuid.uuid4().hex}.tmp"
        committed = False
        try:
            video_metadata = _archive_media_metadata(archives)
            video_metadata.update({
                "title": f"MAGI-2 scene {index} - {shot['id']}",
                "comment": shot["prompt"],
                "magi2_prompt": shot["prompt"],
                "magi2_seed": str(shot["seed"]),
            })
            if published_segment is not None:
                _write_segment_video(
                    delivery_images if delivery_images is not None else images,
                    published_segment, fps, plan["segment_crf"], metadata=video_metadata,
                )
                if show_preview and audio is not None:
                    muxed = published_segment + ".muxed.mp4"
                    try:
                        _pyav_mux_audio(published_segment, audio, muxed, 256, expected_frames, fps=fps)
                        os.replace(muxed, published_segment)
                    finally:
                        _safe_unlink(muxed)
            _atomic_text(published_prompt, shot["prompt"])
            _st_save(tensors, checkpoint_tmp, metadata={
                "format": "magi2_chain_checkpoint_v1",
                "index": str(index),
                "history_hash": _history_hash(plan, index),
                "prompt": str(shot["prompt"]),
                "prompt_hash": str(shot["prompt_hash"]),
                "seed": str(shot["seed"]),
                "sample_rate": str(sample_rate),
            })
            os.replace(checkpoint_tmp, published_checkpoint)

            segment = {
                "index": index,
                "id": shot["id"],
                "checkpoint": _relative_output_path(published_checkpoint),
                "metadata": _relative_output_path(paths["metadata"]),
                "prompt_file": _relative_output_path(published_prompt),
                "raw_frames": shot["raw_frames"],
                "delivered_frames": shot["delivered_frames"],
                "history_hash": _history_hash(plan, index),
                **_prompt_fields(plan, index),
                "archives": archives,
                "seed": shot["seed"],
                "steps": shot["steps"],
                "sample_rate": sample_rate,
                "checkpoint_sha256": _file_sha256(published_checkpoint),
                "prompt_file_sha256": _file_sha256(published_prompt),
            }
            if published_segment is not None:
                segment["segment"] = _relative_output_path(published_segment)
                segment["segment_sha256"] = _file_sha256(published_segment)
                if show_preview and audio is not None:
                    segment["embedded_audio"] = True
            metadata = {
                "format": "magi2_chain_segment_v1",
                "run_name": plan["run_name"],
                "plan_hash": plan["plan_hash"],
                "history_hash": segment["history_hash"],
                "compatibility": plan["compatibility"],
                "archives": archives,
                "segment": segment,
            }
            _atomic_json(paths["metadata"], metadata)
            committed = True
        finally:
            _safe_unlink(checkpoint_tmp)
            if not committed:
                if published_segment is not None:
                    _safe_unlink(published_segment)
                _safe_unlink(published_checkpoint)
                _safe_unlink(published_prompt)

        _cleanup_previous_artifacts(
            plan, index, previous_metadata,
            {v for v in (published_segment, published_checkpoint, published_prompt) if v},
        )
        status = (
            f"saved clip {index}/{len(plan['shots'])}: {published_segment or 'latent-only'} "
            f"+ checkpoint {published_checkpoint}"
        )
        ui = {"text": [status]}
        if show_preview and published_segment is not None:
            ui["videos"] = [_video_output_item(published_segment)]
        return {"ui": ui, "result": (segment, status)}


def _manifest_from_segments(plan: dict[str, Any], values: list[dict[str, Any]], complete: bool) -> dict[str, Any]:
    fps = _fps_of(plan)
    segments = []
    archives = _available_run_archives(plan)
    for item in values:
        seg = _public_segment(item)
        idx = int(seg.get("index", -1))
        if 1 <= idx <= len(plan["shots"]):
            for k, v in _prompt_fields(plan, idx).items():
                seg.setdefault(k, v)
        if archives:
            seg.setdefault("archives", archives)
        segments.append(seg)
    expected_count = len(plan["shots"]) if complete else len(segments)
    total_frames = (
        int(plan["total_delivered_frames"]) if complete
        else sum(int(s.get("delivered_frames", 0)) for s in segments)
    )
    manifest = {
        "format": "magi2_chain_manifest_v1" if complete else "magi2_chain_partial_manifest_v1",
        "run_name": plan["run_name"],
        "plan_hash": plan["plan_hash"],
        "prompt_prefix": str(plan.get("prompt_prefix") or ""),
        "compatibility": plan["compatibility"],
        "clip_count": expected_count,
        "total_delivered_frames": total_frames,
        "duration_seconds": total_frames / fps,
        "segments": segments,
    }
    if archives:
        manifest["archives"] = archives
    if isinstance(plan.get("prelude"), dict):
        manifest["prelude"] = _json_document(plan["prelude"])
    return manifest


class Magi2ChainLoopEnd:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "flow": (FLOW_TYPE, {"rawLink": True}),
                "state": (STATE_TYPE,),
                "images": ("IMAGE",),
                "sampled_latent": ("LATENT",),
                "segment": (SEGMENT_TYPE,),
            },
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = (MANIFEST_TYPE, "STRING", "IMAGE", "LATENT")
    RETURN_NAMES = ("manifest", "manifest_json", "last_context_frames", "last_context_latent")
    FUNCTION = "end"
    CATEGORY = "MAGI-2/Simple Chain"

    def _explore_dependencies(self, node_id, dynprompt, upstream, parent_ids):
        node_info = dynprompt.get_node(node_id)
        for value in node_info.get("inputs", {}).values():
            if not is_link(value):
                continue
            parent_id = value[0]
            display_id = dynprompt.get_display_node_id(parent_id)
            display_node = dynprompt.get_node(display_id)
            if display_node["class_type"] not in ("Magi2ChainLoopEnd", "SimpleMagi2ChainLoopEnd", "SimpleMagi2ChainSaveFinish"):
                parent_ids.append(display_id)
            if parent_id not in upstream:
                upstream[parent_id] = []
                self._explore_dependencies(parent_id, dynprompt, upstream, parent_ids)
            upstream[parent_id].append(node_id)

    def _explore_output_nodes(self, dynprompt, upstream, parent_ids):
        try:
            import nodes as comfy_nodes
            mappings = comfy_nodes.NODE_CLASS_MAPPINGS
        except Exception:
            return
        output_nodes = {}
        for node_id, node in dynprompt.get_original_prompt().items():
            class_def = mappings.get(node.get("class_type"))
            if not class_def or not getattr(class_def, "OUTPUT_NODE", False):
                continue
            for value in node.get("inputs", {}).values():
                if is_link(value):
                    output_nodes[node_id] = value
        for parent_id in list(upstream):
            display_id = dynprompt.get_display_node_id(parent_id)
            for output_id, link in output_nodes.items():
                if link[0] in parent_ids and display_id == link[0] and output_id not in upstream[parent_id]:
                    if "." in parent_id:
                        parts = parent_id.split(".")
                        parts[-1] = output_id
                        upstream[parent_id].append(".".join(parts))
                    else:
                        upstream[parent_id].append(output_id)

    def _collect_contained(self, node_id, upstream, contained):
        for child_id in upstream.get(node_id, []):
            if child_id not in contained:
                contained[child_id] = True
                self._collect_contained(child_id, upstream, contained)

    def _recurse(self, flow, next_state, dynprompt, unique_id):
        if GraphBuilder is None:
            raise RuntimeError("MAGI-2 Chain Loop requires ComfyUI GraphBuilder.")
        unique_id = str(unique_id)
        upstream, parent_ids = {}, []
        self._explore_dependencies(unique_id, dynprompt, upstream, parent_ids)
        self._explore_output_nodes(dynprompt, upstream, list(set(parent_ids)))

        open_node = str(flow[0])
        start_info = dynprompt.get_node(open_node)
        if start_info["class_type"] not in {"Magi2ChainLoopStart", "SimpleMagi2ChainLoopStart"}:
            raise ValueError("Loop End must receive flow from Simple MAGI-2 Start / Resume.")
        contained = {unique_id: True, open_node: True}
        self._collect_contained(open_node, upstream, contained)

        graph = GraphBuilder()
        for node_id in contained:
            original = dynprompt.get_node(node_id)
            clone_id = "Recurse" if node_id == unique_id else node_id
            node = graph.node(original["class_type"], clone_id)
            node.set_override_display_id(node_id)
        for node_id in contained:
            original = dynprompt.get_node(node_id)
            clone_id = "Recurse" if node_id == unique_id else node_id
            node = graph.lookup_node(clone_id)
            for key, value in original.get("inputs", {}).items():
                if is_link(value) and value[0] in contained:
                    parent_id = "Recurse" if str(value[0]) == unique_id else value[0]
                    parent = graph.lookup_node(parent_id)
                    node.set_input(key, parent.out(value[1]))
                else:
                    node.set_input(key, value)
        graph.lookup_node(open_node).set_input("initial_state", next_state)
        if "external_context" in start_info.get("inputs", {}):
            graph.lookup_node(open_node).set_input("external_context", None)
        recurse = graph.lookup_node("Recurse")
        return {
            "result": tuple(recurse.out(i) for i in range(len(self.RETURN_TYPES))),
            "expand": graph.finalize(),
        }

    def end(self, flow, state, images, sampled_latent, segment, dynprompt=None, unique_id=None):
        plan = state["plan"]
        index = int(state["index"])
        if int(segment.get("index", -1)) != index:
            raise ValueError(f"MAGI-2 Loop End received wrong segment for clip {index}.")
        review = segment.get("_magi2_review_decision")
        if isinstance(review, dict) and review.get("action") == "retry":
            revised_plan = _plan_with_review_revision(
                plan, index, review.get("scene_prompt", ""), int(review.get("seed", plan["shots"][index - 1]["seed"]))
            )
            retry_state = dict(state, plan=revised_plan)
            return self._recurse(flow, retry_state, dynprompt, unique_id)

        context_length = int(plan["compatibility"]["context_length"])
        prev_latent = _compact_latent(sampled_latent)
        shot = plan["shots"][index - 1]
        lead = int(prev_latent.get("magi2_lead", 0))
        external_first = index == 1 and bool(state.get("external_context"))
        if index > 1 or external_first:
            planned_trim = max(0, int(shot["raw_frames"]) - int(shot["delivered_frames"]))
            pre_still = int(plan["compatibility"].get("pre_still_trim", 0))
            head_trim = max(0, planned_trim - pre_still)
        else:
            head_trim = 0
        raw_v_frames = 1 + 4 * (int(prev_latent["samples"][0].shape[2]) - 1)
        raw_end_frame = min(raw_v_frames, lead + head_trim + int(images.shape[0]))
        prev_latent["raw_end_frame"] = raw_end_frame
        if "magi2_still" not in prev_latent:
            prev_latent["magi2_still"] = max(0, raw_v_frames - raw_end_frame)

        next_state = {
            "plan": plan,
            "index": index + 1,
            "range_start": int(state.get("range_start", 1)),
            "end_clip": int(state.get("end_clip", len(plan["shots"]))),
            "previous_frames": _tensor_cpu_clone(images[-context_length:]),
            "previous_latent": prev_latent,
            "keystone_latent": state.get("keystone_latent"),
            "segments": list(state.get("segments", [])) + [_public_segment(segment)],
            "resumed_from": state.get("resumed_from", 0),
        }
        end_clip = int(next_state["end_clip"])
        if index < end_clip:
            return self._recurse(flow, next_state, dynprompt, unique_id)

        complete = end_clip == len(plan["shots"])
        manifest = _manifest_from_segments(plan, next_state["segments"], complete=complete)
        if os.path.isdir(_run_dir(plan)):
            manifest_path = (
                os.path.join(_run_dir(plan), "manifest.json") if complete
                else os.path.join(_run_dir(plan), "partial", f"through_clip_{end_clip:04d}.manifest.json")
            )
            _atomic_json(manifest_path, manifest)
        manifest_json = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True)
        return manifest, manifest_json, next_state["previous_frames"], next_state["previous_latent"]


def _generated_audio(manifest: dict[str, Any]) -> dict[str, Any]:
    fps = _fps_of(manifest)
    waveforms = []
    sample_rate = None
    for segment in manifest["segments"]:
        tensors = _st_load(_absolute_output_path(segment["checkpoint"]))
        if "delivered_audio" not in tensors:
            raise ValueError(f"Checkpoint for clip {segment['index']} has no delivered_audio.")
        rate = int(segment.get("sample_rate", 0))
        if sample_rate is None:
            sample_rate = rate
        elif rate != sample_rate:
            raise ValueError("Segment audio sample rates do not match.")
        wf = tensors["delivered_audio"]
        expected = int(round(int(segment["delivered_frames"]) / fps * rate))
        if int(wf.shape[-1]) != expected:
            wf = wf[..., :expected] if wf.shape[-1] > expected else F.pad(wf, (0, expected - wf.shape[-1]))
        waveforms.append(wf)
    return {"waveform": torch.cat(waveforms, dim=-1), "sample_rate": int(sample_rate)}


def _validate_prelude(manifest: dict[str, Any]) -> dict[str, Any] | None:
    value = manifest.get("prelude")
    if value is None:
        return None
    if not isinstance(value, dict) or not bool(value.get("prepend")):
        raise ValueError("Invalid prelude record in manifest.")
    video_path = _absolute_output_path(value["video"])
    if not os.path.isfile(video_path) or _file_sha256(video_path) != str(value.get("video_sha256") or ""):
        raise ValueError("Prelude video missing or failed SHA-256 verification.")
    return value


def _audio_with_prelude(
    audio: dict[str, Any], extension_frames: int, prelude: dict[str, Any], fps: float
) -> dict[str, Any]:
    waveform, sample_rate = _audio_waveform_3d(audio, "extension assembly audio")
    channels = int(waveform.shape[1])
    ext_samples = int(round(int(extension_frames) / fps * sample_rate))
    norm_ext = _resample_audio_exact(
        {"waveform": waveform, "sample_rate": sample_rate}, sample_rate, ext_samples, channels, "extension"
    )
    prelude_samples = int(round(int(prelude["frame_count"]) / fps * sample_rate))
    if prelude.get("audio"):
        tensors = _st_load(_absolute_output_path(prelude["audio"]))
        saved = {"waveform": tensors["waveform"], "sample_rate": int(prelude["audio_sample_rate"])}
        prefix = _resample_audio_exact(saved, sample_rate, prelude_samples, channels, "prelude")["waveform"]
    else:
        prefix = torch.zeros((1, channels, prelude_samples), dtype=torch.float32)
    return {"waveform": torch.cat((prefix, norm_ext["waveform"]), dim=-1), "sample_rate": sample_rate}


def _run_ffmpeg(command: list[str], timeout_seconds: float | None = None) -> None:
    result = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", timeout=timeout_seconds
    )
    if result.returncode:
        tail = "\n".join(result.stderr.splitlines()[-20:])
        raise RuntimeError(f"ffmpeg failed ({result.returncode}):\n{tail}")


def _pyav_mux_audio(
    video_path: str, audio: dict[str, Any], path: str, bitrate_kbps: int, total_frames: int, fps: float = DEFAULT_CHAIN_FPS
) -> None:
    waveform, sample_rate = _validate_audio(audio, "PyAV mux audio", fps=fps)
    if waveform.ndim == 3:
        waveform = waveform[0]
    elif waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    channels = int(waveform.shape[0])
    required_samples = int(round(int(total_frames) / float(fps) * sample_rate))
    if int(waveform.shape[-1]) < required_samples:
        waveform = F.pad(waveform, (0, required_samples - int(waveform.shape[-1])))
    waveform = torch.clamp(waveform[..., :required_samples], -1.0, 1.0).to(device="cpu", dtype=torch.float32).contiguous().numpy()
    layout = "mono" if channels == 1 else "stereo"

    source = output = None
    try:
        source = av.open(video_path, mode="r")
        in_v = list(source.streams.video)[0]
        output = av.open(path, mode="w", options={"movflags": "use_metadata_tags+faststart"})
        for k, v in source.metadata.items():
            output.metadata[str(k)] = str(v)
        out_v = output.add_stream_from_template(in_v)
        out_a = output.add_stream("aac", rate=sample_rate)
        out_a.bit_rate = int(bitrate_kbps) * 1000
        out_a.layout = layout
        for pkt in source.demux(in_v):
            if pkt.dts is not None:
                pkt.stream = out_v
                output.mux(pkt)
        for start in range(0, required_samples, 1024):
            stop = min(required_samples, start + 1024)
            frame = av.AudioFrame.from_ndarray(waveform[:, start:stop], format="fltp", layout=layout)
            frame.sample_rate = sample_rate
            frame.pts = start
            frame.time_base = Fraction(1, sample_rate)
            for pkt in out_a.encode(frame):
                output.mux(pkt)
        for pkt in out_a.encode():
            output.mux(pkt)
        output.close()
        source.close()
    except Exception:
        if output is not None:
            output.close()
        if source is not None:
            source.close()
        _safe_unlink(path)
        raise


def _write_ffmetadata(path: str, metadata: dict[str, Any]) -> None:
    def escape(val: Any) -> str:
        t = str(val).replace("\\", "\\\\")
        for ch in ("=", ";", "#"):
            t = t.replace(ch, "\\" + ch)
        return t.replace("\n", "\\\n")

    lines = [";FFMETADATA1"] + [f"{escape(k)}={escape(v)}" for k, v in metadata.items() if v is not None]
    _atomic_text(path, "\n".join(lines) + "\n")


class Magi2ChainAssemble:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "manifest": (MANIFEST_TYPE,),
                "audio_source": (["plan", "source", "generated", "none"], {"default": "plan"}),
                "filename": ("STRING", {"default": "final"}),
                "audio_bitrate": ("INT", {"default": 256, "min": 64, "max": 512}),
            },
            "optional": {"source_audio": ("AUDIO",)},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("video_path",)
    FUNCTION = "assemble"
    OUTPUT_NODE = True
    CATEGORY = "MAGI-2/Simple Chain"

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("NaN")

    def assemble(self, manifest, audio_source, filename, audio_bitrate, source_audio=None, publish_review=True):
        fps = _fps_of(manifest)
        segments = manifest.get("segments") or []
        for idx, seg in enumerate(segments, 1):
            _verify_segment_artifacts(seg, idx)
        prelude = _validate_prelude(manifest)
        selected = audio_source
        if selected == "plan":
            mode = manifest["compatibility"]["audio_mode"]
            selected = "source" if mode in ("source_track", "source_plus_timeline") else "generated"

        audio = None
        if selected == "source":
            _validate_source_audio_hash(manifest["compatibility"], source_audio, "Assemble")
            wf, sr = _validate_audio(source_audio, "Assemble source audio", fps=fps)
            req = int(round(int(manifest["total_delivered_frames"]) / fps * sr))
            audio = _pad_audio_to_samples(source_audio, req, "Assemble source") if wf.shape[-1] < req else source_audio
        elif selected == "generated":
            audio = _generated_audio(manifest)

        ext_frames = int(manifest["total_delivered_frames"])
        prelude_frames = int(prelude["frame_count"]) if prelude is not None else 0
        total_frames = prelude_frames + ext_frames
        if audio is not None and prelude is not None:
            audio = _audio_with_prelude(audio, ext_frames, prelude, fps)

        run_name = _safe_name(manifest.get("run_name"), "magi2_chain")
        final_dir = os.path.join(_output_root(), run_name, "final")
        os.makedirs(final_dir, exist_ok=True)
        final_path = os.path.join(final_dir, _safe_name(filename, "final") + ".mp4")
        concat_path = os.path.join(final_dir, ".concat.txt")
        video_tmp = os.path.join(final_dir, ".video.tmp.mp4")
        final_tmp = os.path.join(final_dir, ".final.tmp.mp4")
        wav_tmp = os.path.join(final_dir, ".audio.tmp.wav")
        meta_tmp = os.path.join(final_dir, ".metadata.tmp.txt")

        segment_paths = []
        if prelude is not None:
            segment_paths.append(_absolute_output_path(prelude["video"]))
        for item in segments:
            if not item.get("segment"):
                raise ValueError(f"Scene {item.get('index')} was saved latent-only; enable base_preview.")
            segment_paths.append(_absolute_output_path(item["segment"]))

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            try:
                import imageio_ffmpeg
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg = None
        if not ffmpeg:
            raise RuntimeError("MAGI-2 Chain Assemble requires ffmpeg (or imageio-ffmpeg).")

        try:
            media_meta = _archive_media_metadata(manifest.get("archives"))
            media_meta.update({
                "title": f"MAGI-2 chain - {run_name}",
                "magi2_manifest": json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
            })
            with open(concat_path, "w", encoding="utf-8") as handle:
                for p in segment_paths:
                    escaped = p.replace("\\", "\\\\").replace("'", "'\\''")
                    handle.write(f"file '{escaped}'\n")
            _write_ffmetadata(meta_tmp, media_meta)
            _run_ffmpeg([
                ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", concat_path,
                "-f", "ffmetadata", "-i", meta_tmp,
                "-map", "0:v:0", "-map_metadata", "1", "-c", "copy",
                "-movflags", "use_metadata_tags+faststart", video_tmp,
            ])
            if audio is None:
                os.replace(video_tmp, final_tmp)
            else:
                _write_wav(audio, wav_tmp)
                _run_ffmpeg([
                    ffmpeg, "-y", "-i", video_tmp, "-i", wav_tmp,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", f"{int(audio_bitrate)}k",
                    "-t", f"{total_frames / fps:.9f}",
                    "-map_metadata", "0",
                    "-movflags", "use_metadata_tags+faststart", final_tmp,
                ])
            os.replace(final_tmp, final_path)
        finally:
            for tmp in (concat_path, video_tmp, final_tmp, wav_tmp, meta_tmp):
                _safe_unlink(tmp)

        status = f"assembled {len(segments)} MAGI-2 clips -> {final_path}"
        if publish_review:
            _publish_final_review_preview(manifest, final_path, status)
        return {
            "ui": {"text": [status], "videos": [_video_output_item(final_path)]},
            "result": (final_path,),
        }


async def _submit_review_decision(request):
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "Expected JSON body."}, status=400)
    token = str(body.get("token") or "")
    pending = _PENDING_REVIEWS.get(token)
    if pending is None or pending["future"].done():
        return web.json_response({"error": "Review no longer pending."}, status=404)
    action = str(body.get("action") or "")
    if action not in ("approve", "retry", "reroll", "stop"):
        return web.json_response({"error": "Unknown action."}, status=400)
    decision: dict[str, Any] = {"action": action}
    if action in ("retry", "reroll"):
        scene_prompt = str(body.get("scene_prompt") or "").strip()
        seed = secrets.randbits(64) if action == "reroll" else int(str(body.get("seed") or 0))
        decision = {"action": "retry", "scene_prompt": scene_prompt, "seed": seed}
    pending["loop"].call_soon_threadsafe(
        lambda: not pending["future"].done() and pending["future"].set_result(decision)
    )
    return web.json_response({"ok": True, "action": decision["action"], "seed": str(decision.get("seed", 0))})


async def _list_pending_reviews(_request):
    reviews = [
        {**item["public"], "server_now": time.time()}
        for item in list(_PENDING_REVIEWS.values())
        if not item["future"].done()
    ]
    return web.json_response({"reviews": reviews})


if PromptServer is not None and web is not None and getattr(PromptServer, "instance", None) is not None:
    PromptServer.instance.routes.post("/simple_magi2_chain/review")(_submit_review_decision)
    PromptServer.instance.routes.get("/simple_magi2_chain/reviews")(_list_pending_reviews)


CHAIN_NODE_CLASS_MAPPINGS = {
    "Magi2ChainPlan": Magi2ChainPlan,
    "Magi2ChainExternalVideo": Magi2ChainExternalVideo,
    "Magi2ChainLoopStart": Magi2ChainLoopStart,
    "Magi2ChainCurrent": Magi2ChainCurrent,
    "Magi2ChainContext": Magi2ChainContext,
    "Magi2ChainSegmentSave": Magi2ChainSegmentSave,
    "Magi2ChainLoopEnd": Magi2ChainLoopEnd,
    "Magi2ChainAssemble": Magi2ChainAssemble,
}

CHAIN_NODE_DISPLAY_NAME_MAPPINGS = {
    "Magi2ChainPlan": "MAGI-2 Context Loop Plan",
    "Magi2ChainExternalVideo": "MAGI-2 Existing Video Context",
    "Magi2ChainLoopStart": "MAGI-2 Context Loop Start",
    "Magi2ChainCurrent": "MAGI-2 Context Loop Current Shot",
    "Magi2ChainContext": "MAGI-2 Context Loop Context",
    "Magi2ChainSegmentSave": "MAGI-2 Context Loop Segment + Checkpoint",
    "Magi2ChainLoopEnd": "MAGI-2 Context Loop End",
    "Magi2ChainAssemble": "MAGI-2 Context Loop Assemble",
}
