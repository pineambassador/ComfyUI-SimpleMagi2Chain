"""Focused MAGI-2 scene chaining nodes for ComfyUI (designed for ComfyUI-MAGI2-Mamad)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import threading
import uuid
from datetime import datetime

import comfy.sd
import comfy.utils
import folder_paths
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .frame_gate import SimpleMagi2FrameGate
from .masked_context import (
    MAGI2_CONTEXT_LENGTHS,
    STILL_FRAMES,
    apply_masked_av_continuation,
    compose_previous_av_context,
    composed_memory_start,
    latent_steps_for_frames,
)
from .stable_engine import chain_nodes as _chain
from .stable_engine import nodes as _context


class _AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False


ANY_MODEL = _AnyType("*")


def _latent_fits(previous, latent) -> bool:
    """A saved MAGI-2 clip latent can continue directly only into a scene of identical spatial layout."""
    try:
        before = _context._streams_from_latent(previous)
        now = _context._streams_from_latent(latent)
        video_ok = (
            before[0].dim() == now[0].dim()
            and before[0].shape[1] == now[0].shape[1]
            and tuple(before[0].shape[3:]) == tuple(now[0].shape[3:])
        )
        audio_ok = len(before) > 1 and len(now) > 1 and before[1].shape[1] == now[1].shape[1]
        return bool(video_ok and audio_ok)
    except Exception:
        return False


class _SplitTrim(int):
    """INT-compatible contract carrying head overlap trim + MAGI-2 pre-still tail alignment trim."""

    def __new__(cls, head: int, tail: int):
        obj = int.__new__(cls, max(0, int(head)) + max(0, int(tail)))
        obj.head = max(0, int(head))
        obj.tail = max(0, int(tail))
        return obj


WORK_FOLDER = "_work"
_work_cleared: set[str] = set()


def _safe_run_name(value: str) -> str:
    if "/" in str(value).replace("\\", "/").strip().strip("/"):
        return _chain._safe_name(value, "magi2_chain")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "magi2_chain")).strip("._-")
    return cleaned or "magi2_chain"


_DATE_TOKEN = re.compile(r"%date:([^%]+)%", re.IGNORECASE)


def _expand_date_tokens(value: str, now=None) -> str:
    now = now or datetime.now()

    def replace(match):
        pattern = match.group(1)
        for source, target in (
            ("yyyy", "%Y"), ("YYYY", "%Y"),
            ("yy", "%y"), ("YY", "%y"),
            ("MM", "%m"), ("dd", "%d"), ("DD", "%d"),
            ("HH", "%H"), ("hh", "%H"),
            ("mm", "%M"), ("ss", "%S"),
        ):
            pattern = pattern.replace(source, target)
        try:
            return now.strftime(pattern)
        except ValueError:
            return now.strftime("%Y-%m-%d")

    return _DATE_TOKEN.sub(replace, str(value or "final"))


def _versioned_final_name(manifest: dict, requested: str) -> str:
    expanded = _expand_date_tokens(requested)
    base = _chain._safe_name(expanded, "final")
    run_name = _chain._safe_name(manifest.get("run_name"), "magi2_chain")
    final_dir = os.path.join(_chain._output_root(), run_name, "final")
    candidate = base
    version = 2
    while os.path.exists(os.path.join(final_dir, candidate + ".mp4")):
        candidate = f"{base}_v{version}"
        version += 1
    return candidate


class SimpleMagi2ChainPlan(_chain.Magi2ChainPlan):
    """Streamlined front-end planner for MAGI-2 multi-shot Story Director chains."""

    RETURN_TYPES = (
        _chain.PLAN_TYPE, "STRING", "INT", "INT", "INT", "FLOAT", "STRING", "BOOLEAN"
    )
    RETURN_NAMES = (
        "plan", "summary", "clip_count", "width", "height", "fps", "plan_preview", "base_preview"
    )
    CATEGORY = "MAGI-2/Simple Chain"
    DESCRIPTION = "Turn a Story Director JSON plan into MAGI-2 shots with seamless binary Masked AV or clean cuts."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan_json_input": ("STRING", {
                    "forceInput": True,
                    "tooltip": "Connect the JSON plan produced by Story Director / Compact Continuous Plan.",
                }),
                "width": ("INT", {"default": 896, "min": 64, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 16}),
                "fps": (list(_chain.SUPPORTED_FPS), {
                    "default": 12.5,
                    "tooltip": "MAGI-2 native frame rate (12.5 or 25.0 fps).",
                }),
                "audio_mode": (list(_chain.AUDIO_MODES), {"default": "generated_audio"}),
                "output_name": ("STRING", {
                    "default": "",
                    "tooltip": "Working folder of the run. Leave empty to use <Clip Bin>/_work automatically.",
                }),
                "base_preview": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Save per-scene MP4 segments for assembly and Clip Bin.",
                }),
            },
            "optional": {
                "block_config": ("STRING", {"forceInput": True}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    @staticmethod
    def _context_configuration(prompt):
        found = []
        if isinstance(prompt, dict):
            for node in prompt.values():
                if not isinstance(node, dict) or node.get("class_type") != "SimpleMagi2ChainContext":
                    continue
                inputs = node.get("inputs") or {}
                found.append((
                    str(inputs.get("context_frames", "21")),
                    str(inputs.get("context_type", "masked_av")),
                    str(inputs.get("audio_context_frames", "match_video")),
                    int(inputs.get("audio_feather_ticks", 0)),
                ))
        unique = list(dict.fromkeys(found))
        if len(unique) > 1:
            raise ValueError("Found multiple Simple MAGI-2 Context nodes with different settings in one graph.")
        return unique[0] if unique else ("21", "masked_av", "match_video", 0)

    @staticmethod
    def _composed_memory_configuration(prompt):
        if isinstance(prompt, dict):
            values = {
                (node.get("inputs") or {}).get("composed_memory", "Previous Scene")
                for node in prompt.values()
                if isinstance(node, dict)
                and node.get("class_type") == "SimpleMagi2ChainContext"
                and (node.get("inputs") or {}).get("context_type") == "composed_av"
            }
            if "First Scene" in values:
                return "First Scene"
        return "Previous Scene"

    @staticmethod
    def _bin_of(prompt):
        if isinstance(prompt, dict):
            for node in prompt.values():
                if isinstance(node, dict) and node.get("class_type") == "SimpleMagi2ClipBin":
                    val = (node.get("inputs") or {}).get("bin_name")
                    if isinstance(val, str) and val.strip():
                        return val
        return "Clip_Bin"

    @classmethod
    def IS_CHANGED(cls, prompt=None, **kwargs):
        return hashlib.sha256(json.dumps(
            (cls._context_configuration(prompt), cls._composed_memory_configuration(prompt), cls._bin_of(prompt)),
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()

    @staticmethod
    def _work_run_name(output_name: str, prompt) -> str:
        if str(output_name or "").strip():
            return _safe_run_name(output_name)
        from . import clip_bin
        name = f"{clip_bin.safe_bin_name(clip_bin.bin_from_prompt(prompt))}/{WORK_FOLDER}"
        if name not in _work_cleared:
            _work_cleared.add(name)
            try:
                path = os.path.join(clip_bin.bin_dir(clip_bin.bin_from_prompt(prompt)), WORK_FOLDER)
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
            except Exception as exc:
                _chain._LOG.warning("Simple MAGI-2: could not empty %s: %s", name, exc)
        return name

    @staticmethod
    def _resolve_context(context_frames: str, context_type: str, director_mode: str) -> tuple[str, str]:
        mode = str(director_mode or "Continuous Story")
        req = str(context_type)
        if req in ("clean_cut", "masked_cut"):
            return "cut", req
        if req in ("masked_av", "composed_av", "video"):
            frames = "21" if context_frames == "cut" else str(context_frames)
            if int(frames) not in MAGI2_CONTEXT_LENGTHS:
                frames = "21"
            return frames, req
        return ("cut", "clean_cut") if mode == "Cinematic Cuts" else ("21", "masked_av")

    @staticmethod
    def _audio_context_value(context_frames: str, context_type: str, setting: str) -> int:
        if context_type in ("clean_cut", "masked_cut") or setting == "off":
            return 0
        if setting == "match_video":
            return 0 if context_frames == "cut" else int(context_frames)
        return int(setting)

    def build(
        self, plan_json_input, width, height, fps, audio_mode, output_name, base_preview,
        block_config=None, prompt=None,
    ):
        context_frames, context_type, audio_context_frames, audio_feather_ticks = self._context_configuration(prompt)
        try:
            raw_plan = json.loads(str(plan_json_input or ""))
            director_mode = raw_plan.get("director_mode", "Continuous Story") if isinstance(raw_plan, dict) else "Continuous Story"
        except json.JSONDecodeError:
            director_mode = "Continuous Story"

        context_frames, context_type = self._resolve_context(context_frames, context_type, director_mode)
        audio_context = self._audio_context_value(context_frames, context_type, audio_context_frames)
        fps_val = float(fps)
        # Only raw-latent composed_av drops the entire final video latent token (skipping 2 or 3 active
        # pre-still frames alongside STILL=2). Hybrid masked_av re-encodes delivered RGB tail frames from t=0,
        # matching `video` mode with zero pre-still frame loss.
        pre_still_trim = (3 if abs(fps_val - 25.0) < 1e-3 else 2) if context_type == "composed_av" else 0
        if context_frames == "cut":
            planned_context = 1
            anchor_mode = "before"
        else:
            planned_context = int(context_frames)
            anchor_mode = "head"

        run_name = self._work_run_name(output_name, prompt)
        fingerprint = (
            f"simple-magi2-chain-v1:{width}x{height}@{fps_val:g}:audio={audio_mode}:"
            f"frames={context_frames}:type={context_type}:audio_ctx={audio_context_frames}:"
            f"feather={audio_feather_ticks}:base_preview={int(bool(base_preview))}"
        )
        if context_type == "composed_av" and self._composed_memory_configuration(prompt) == "First Scene":
            fingerprint += ":composed_memory=first_scene_v1"

        result = super().build(
            plan_json=plan_json_input,
            run_name=run_name,
            generation_fingerprint=fingerprint,
            width=width,
            height=height,
            fps=fps_val,
            context_length=planned_context,
            encode_mode="video",
            anchor_mode=anchor_mode,
            crop="disabled",
            audio_mode=audio_mode,
            audio_context_length=audio_context,
            default_duration_seconds=5.0,
            default_steps=16,
            base_seed=42,
            segment_crf=18,
            _preserve_delivered_duration=True,
            _compensate_final_overlap_loss=False,
            _pre_still_trim=pre_still_trim,
        )
        result[0]["base_preview"] = bool(base_preview)
        result[0]["compatibility"]["base_preview"] = bool(base_preview)
        return result + (self._format_plan_preview(result[0], context_type), bool(base_preview))

    @staticmethod
    def _format_plan_preview(plan: dict, context_type: str = "masked_av") -> str:
        compat = plan.get("compatibility", {})
        lines = [
            "SIMPLE MAGI-2 CHAIN PLAN",
            "=" * 58,
            str(plan.get("summary", "")),
            f"Resolution: {compat.get('width', '?')} × {compat.get('height', '?')} @ {compat.get('fps', 12.5):g} fps",
            f"Output: {plan.get('run_name', 'magi2_chain')}",
            f"Context mode: {context_type}",
        ]
        prefix = str(plan.get("prompt_prefix") or "").strip()
        if prefix:
            lines.extend(["", "GLOBAL INSTRUCTIONS", "-" * 58, prefix])
        for shot in plan.get("shots", []):
            lines.extend([
                "",
                f"SCENE {int(shot.get('index', 0)):02d} — {shot.get('id', '')}",
                "-" * 58,
                f"Empty Latent Seconds: {float(shot.get('seconds', 0.0)):.2f} s | "
                f"Delivered: {int(shot.get('delivered_frames', 0))} frames | Steps: {int(shot.get('steps', 16))}",
                f"Seed: {shot.get('seed', 0)}",
                "",
                str(shot.get("scene_prompt") or shot.get("prompt") or "").strip(),
            ])
        return "\n".join(lines).strip()


class SimpleMagi2ChainLoopStart(_chain.Magi2ChainLoopStart):
    CATEGORY = "MAGI-2/Simple Chain"
    DESCRIPTION = "Start a new MAGI-2 chain or resume from a saved scene checkpoint."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": (_chain.PLAN_TYPE, {"tooltip": "Plan from Simple MAGI-2 Chain Plan."}),
                "start_clip": ("INT", {"default": 1, "min": 1, "max": _chain.MAX_SHOTS}),
            },
            "optional": {
                "external_context": (_chain.EXTERNAL_CONTEXT_TYPE, {
                    "tooltip": "Prepared tail of an existing video or Clip Bin clip to continue.",
                }),
                "source_audio": ("AUDIO",),
            },
            "hidden": {"initial_state": (_chain.STATE_TYPE,)},
        }


class SimpleMagi2ExistingVideoContext(_chain.Magi2ChainExternalVideo):
    CATEGORY = "MAGI-2/Simple Chain"


class SimpleMagi2ChainCurrent(_chain.Magi2ChainCurrent):
    CATEGORY = "MAGI-2/Simple Chain"


class SimpleMagi2ChainContext(_chain.Magi2ChainContext):
    CATEGORY = "MAGI-2/Simple Chain"
    DESCRIPTION = (
        "Carry 5, 13, 21, or 37 frames from the previous MAGI-2 scene via lossless binary "
        "Masked AV continuation (keeping MAGI-2 Home Sampler on its fast native loop), or start on a clean cut."
    )

    @classmethod
    def INPUT_TYPES(cls):
        ctx_choices = ["cut", *[str(n) for n in MAGI2_CONTEXT_LENGTHS]]
        return {
            "required": {
                "state": (_chain.STATE_TYPE, {"tooltip": "State from Simple MAGI-2 Current Scene."}),
                "conditioning": ("CONDITIONING,MAGI2_TEXT,MAGI2_COND", {
                    "tooltip": "Encoded text from MAGI-2 Home Text Encode (or CLIP Text Encode).",
                }),
                "vae": ("VAE", {"tooltip": "Wan 2.2 48-channel VAE (wan2.2_vae.safetensors)."}),
                "latent": ("LATENT", {"tooltip": "Empty AV latent from MAGI-2 Home Empty Latent."}),
                "context_frames": (ctx_choices, {
                    "default": "21",
                    "tooltip": "MAGI-2 (4k+1) prefix overlap frames: 5 (2 tokens), 13 (4 tokens), 21 (6 tokens), or 37 (10 tokens).",
                }),
                "audio_context_frames": (["match_video", "off", *[str(n) for n in MAGI2_CONTEXT_LENGTHS]], {
                    "default": "match_video",
                }),
                "context_type": (["masked_av", "composed_av", "video", "clean_cut"], {
                    "default": "masked_av",
                    "tooltip": (
                        "masked_av: lossless binary-masked video+audio latent continuation (recommended). "
                        "composed_av: 2 anchor tokens + recent tail tokens. "
                        "video: VAE-encoded pixel tail continuation. "
                        "clean_cut: independent shot cut with no latent overlap."
                    ),
                }),
                "audio_feather_ticks": ("INT", {
                    "default": 0, "min": 0, "max": 64, "step": 1,
                    "tooltip": "Keep 0 (binary mask) so MAGI-2 Home Sampler runs on its fast native engine loop!",
                }),
            },
            "optional": {
                "audio_vae": ("VAE", {
                    "tooltip": "Optional audio_vae output from 'MAGI-2 Home for KSampler' (only used when continuing an external MP4 with sound).",
                }),
                "composed_memory": (["Previous Scene", "First Scene"], {"default": "Previous Scene"}),
                "keystone": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Lock the take's first video latent frame into index 0 of the carried prefix to prevent color/brightness drift over long chains.",
                }),
            },
        }

    RETURN_TYPES = ("CONDITIONING,MAGI2_TEXT,MAGI2_COND", "INT", "BOOLEAN", "LATENT")
    RETURN_NAMES = ("conditioning", "trim_frames", "is_continuation", "latent")

    @staticmethod
    def _keystone_of(state):
        keystone = state.get("keystone_latent")
        if keystone is not None:
            return keystone
        segment = next((s for s in state.get("segments", []) if int(s["index"]) == 1), None)
        if segment is None:
            return None
        try:
            with safe_open(_chain._absolute_output_path(segment["checkpoint"]), framework="pt", device="cpu") as ckpt:
                video = ckpt.get_slice("video")
                return (video[:, :, 0:1] if len(video.get_shape()) == 5 else video[:, 0:1].unsqueeze(0)).clone()
        except Exception as exc:
            _chain._LOG.warning("Simple MAGI-2: keystone unavailable (%s); continuing without it.", exc)
            return None

    @classmethod
    def _lock_keystone(cls, masked_latent: dict, state: dict) -> dict:
        keystone = cls._keystone_of(state)
        if keystone is None:
            return masked_latent
        import comfy.nested_tensor
        video, audio = masked_latent["samples"].unbind()[:2]
        keystone = keystone if keystone.ndim == 5 else keystone.unsqueeze(0)
        if tuple(keystone.shape[1:2] + keystone.shape[3:]) != tuple(video.shape[1:2] + video.shape[3:]):
            return masked_latent
        result = dict(masked_latent)
        result["_simple_magi2_keystone_real"] = video[:, :, 0:1].clone()
        video = video.clone()
        video[:, :, 0:1] = keystone[:, :, 0:1].to(device=video.device, dtype=video.dtype)
        result["samples"] = comfy.nested_tensor.NestedTensor([video, audio])
        return result

    @staticmethod
    def _first_scene_memory(state: dict):
        segment = next((s for s in state.get("segments", []) if int(s["index"]) == 1), None)
        if segment is None:
            return None
        path = _chain._absolute_output_path(segment["checkpoint"])
        head = max(0, int(segment["raw_frames"]) - int(segment["delivered_frames"]))
        with safe_open(path, framework="pt", device="cpu") as ckpt:
            video = ckpt.get_slice("video")
            shape = video.get_shape()
            usable = (shape[2] if len(shape) == 5 else shape[1]) - 1
            start = composed_memory_start(usable, head)
            if start is None:
                return None
            return (video[:, :, start:start + 2] if len(shape) == 5 else video[:, start:start + 2].unsqueeze(0)).clone()

    def apply(
        self, state, conditioning, vae, latent, context_frames="21",
        audio_context_frames="match_video", context_type="masked_av",
        audio_feather_ticks=0, audio_vae=None, composed_memory="Previous Scene", keystone=False,
    ):
        plan = state["plan"]
        fps = _chain._fps_of(plan)
        director_mode = str(plan.get("director_mode") or "Continuous Story")
        context_frames, context_type = SimpleMagi2ChainPlan._resolve_context(
            context_frames, context_type, director_mode
        )
        index = int(state["index"])
        current_shot = plan["shots"][index - 1]
        planned_trim = max(0, int(current_shot["raw_frames"]) - int(current_shot["delivered_frames"]))
        pre_still_trim = int(plan["compatibility"].get("pre_still_trim", 0))
        external_first = index == 1 and bool(state.get("external_context"))

        if context_type in ("masked_av", "composed_av") and external_first:
            exact = state.get("previous_latent")
            if exact is not None and _latent_fits(exact, latent):
                context_type = "masked_av"
            else:
                state = dict(state, previous_latent=None)
                context_type = "video"

        if index == 1 and not external_first:
            return conditioning, _SplitTrim(0, planned_trim), False, latent

        if context_type == "clean_cut" or context_frames == "cut":
            return conditioning, _SplitTrim(0, planned_trim), False, latent

        if context_type in ("masked_av", "composed_av"):
            previous_latent = state.get("previous_latent")
            if previous_latent is None:
                raise ValueError("Masked AV Continuation has no previous sampled MAGI-2 latent.")
            req_frames = int(context_frames)
            if context_type == "composed_av":
                prev_shot = plan["shots"][index - 2]
                prev_head = max(0, int(prev_shot["raw_frames"]) - int(prev_shot["delivered_frames"]) - pre_still_trim)
                memory = self._first_scene_memory(state) if (composed_memory == "First Scene" and index > 2) else None
                previous_latent = compose_previous_av_context(
                    previous_latent, prev_head, memory, context_frames=req_frames
                )
            reencode_frames = state.get("previous_frames") if context_type == "masked_av" else None
            masked_latent, head_trim, _ = apply_masked_av_continuation(
                latent,
                previous_latent,
                context_frames=req_frames,
                fps=fps,
                audio_feather_ticks=audio_feather_ticks,
                drop_still_token=True,
                vae=vae if reencode_frames is not None else None,
                source_frames=reencode_frames,
            )
            if keystone:
                masked_latent = self._lock_keystone(masked_latent, state)
            tail_trim = max(0, planned_trim - int(head_trim))
            return conditioning, _SplitTrim(int(head_trim), tail_trim), True, masked_latent

        # VAE-encoded pixel tail path (e.g. external imported MP4 without .magi2ctx.safetensors)
        previous_frames = state.get("previous_frames")
        if previous_frames is None:
            raise ValueError("Simple MAGI-2 context has no previous scene frames.")
        req_audio = SimpleMagi2ChainPlan._audio_context_value(context_frames, context_type, audio_context_frames)
        cond, head_trim, out_latent = _context.Magi2MotionContext().apply(
            conditioning=conditioning,
            vae=vae,
            latent=latent,
            context_frames=previous_frames,
            context_length=int(context_frames),
            crop=plan["compatibility"]["crop"],
            fps=fps,
            audio_context_length=req_audio,
            context_latent=state.get("previous_latent"),
            audio_vae=audio_vae,
            context_audio=state.get("previous_audio") if external_first else None,
        )
        tail_trim = max(0, planned_trim - int(head_trim))
        return cond, _SplitTrim(int(head_trim), tail_trim), True, out_latent


class SimpleMagi2BaseContextDecode:
    """Optional video-only tail decoder using Wan 2.2 VAE."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"state": (_chain.STATE_TYPE,), "samples": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "status")
    FUNCTION = "decode"
    CATEGORY = "MAGI-2/Simple Chain"

    def decode(self, state, samples, vae):
        video = _context._streams_from_latent(samples)[0]
        context_frames = int(state["plan"]["compatibility"]["context_length"])
        full = bool(state["plan"].get("base_preview", True))
        tokens = latent_steps_for_frames(context_frames) + 1
        selected = video if full else video[:, :, -min(int(video.shape[2]), tokens):].contiguous()
        images = vae.decode(selected)
        if images.ndim == 5:
            images = images.reshape(-1, *images.shape[-3:])
        if int(samples.get("magi2_still", STILL_FRAMES)) > 0 and int(images.shape[0]) > STILL_FRAMES:
            images = images[:-int(samples.get("magi2_still", STILL_FRAMES))]
        if not full:
            images = images[-context_frames:]
        return images, f"Decoded {'full scene' if full else 'context tail'}: {int(images.shape[0])} frames"


class SimpleMagi2LoopTrim(_context.Magi2LoopTrim):
    CATEGORY = "MAGI-2/Simple Chain"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Decoded frames from MAGI-2 Home Decode (with drop_last_frames=True)."}),
                "trim_frames": ("INT", {"default": 0, "min": 0, "max": 4096}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Decoded audio from MAGI-2 Home Decode."}),
                "state": (_chain.STATE_TYPE, {"tooltip": "Connect Current Scene state to auto-lock to the plan's fps (12.5 or 25.0)."}),
                "fps": ("FLOAT", {"default": 12.5, "min": 1.0, "max": 120.0, "step": 0.5}),
            },
        }

    def trim(self, images, trim_frames, audio=None, state=None, fps=12.5):
        head_trim = int(getattr(trim_frames, "head", int(trim_frames)))
        tail_trim = int(getattr(trim_frames, "tail", 0))
        plan = state["plan"] if isinstance(state, dict) else None
        effective_fps = _chain._fps_of(plan, fallback=fps)

        total = int(images.shape[0])
        if head_trim + tail_trim >= total:
            raise ValueError(
                f"Simple MAGI-2 split trim would remove the entire clip "
                f"(head={head_trim}, tail={tail_trim}, total={total})."
            )
        end_idx = total - tail_trim if tail_trim > 0 else total
        out_images = images[head_trim:end_idx]

        out_audio = audio
        if audio is not None:
            waveform = audio["waveform"]
            sr = int(audio["sample_rate"])
            head_samples = int(round((head_trim / effective_fps) * sr))
            wanted = int(round((int(out_images.shape[0]) / effective_fps) * sr))
            available = waveform[..., head_samples:]
            if int(available.shape[-1]) >= wanted:
                delivered_wf = available[..., :wanted]
            else:
                delivered_wf = F.pad(available, (0, wanted - int(available.shape[-1])))
            out_audio = {"waveform": delivered_wf, "sample_rate": sr}
        return out_images, out_audio


class SimpleMagi2ChainSegmentSave(_chain.Magi2ChainSegmentSave):
    CATEGORY = "MAGI-2/Simple Chain"


class SimpleMagi2ChainLoopEnd(_chain.Magi2ChainLoopEnd):
    CATEGORY = "MAGI-2/Simple Chain"


class SimpleMagi2ChainAssemble(_chain.Magi2ChainAssemble):
    CATEGORY = "MAGI-2/Simple Chain"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "manifest": (_chain.MANIFEST_TYPE,),
                "filename": ("STRING", {"default": "%date:yyyy-MM-dd%"}),
                "save_output": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "source_audio": ("AUDIO",),
                "preserve_recovery": ("BOOLEAN", {"default": False}),
                "use_video_audio": ("BOOLEAN", {"default": False}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    @staticmethod
    def _temporary_preview_path(manifest: dict) -> str:
        output_root = os.path.abspath(folder_paths.get_output_directory())
        run_name = _safe_run_name(manifest.get("run_name", "magi2_chain"))
        preview_dir = os.path.abspath(os.path.join(output_root, run_name, "previews", "base"))
        os.makedirs(preview_dir, exist_ok=True)
        for name in os.listdir(preview_dir):
            if name.startswith("temporary_base_preview."):
                _chain._safe_unlink(os.path.join(preview_dir, name))
        return os.path.join(preview_dir, f"temporary_base_preview.{uuid.uuid4().hex}.mp4")

    @staticmethod
    def _remove_completed_run(manifest: dict, keep_path: str | None = None):
        output_root = os.path.abspath(folder_paths.get_output_directory())
        run_name = _safe_run_name(manifest.get("run_name", "magi2_chain"))
        run_dir = os.path.abspath(os.path.join(output_root, run_name))
        retained = {os.path.abspath(keep_path)} if keep_path else set()

        def purge(path):
            resolved = os.path.abspath(path)
            if resolved in retained:
                return
            if os.path.isdir(resolved) and not os.path.islink(resolved):
                for entry in os.listdir(resolved):
                    purge(os.path.join(resolved, entry))
                try:
                    os.rmdir(resolved)
                except OSError:
                    pass
            else:
                _chain._safe_unlink(resolved)

        artifacts = {"previews", "checkpoints", "reviews", "source", "manifest.json", "plan.json", "workflow.json", "api_prompt.json"}
        if os.path.isdir(run_dir):
            for name in os.listdir(run_dir):
                if name in artifacts:
                    purge(os.path.join(run_dir, name))

    def assemble(
        self, manifest, filename, save_output, source_audio=None,
        preserve_recovery=False, use_video_audio=False, prompt=None, unique_id=None
    ):
        final_name = _versioned_final_name(manifest, filename)
        audio_source = "plan"
        assembly_manifest = manifest
        fps = _chain._fps_of(manifest)
        if use_video_audio:
            source_audio = _chain._source_audio_from_vhs(
                prompt, unique_id, int(manifest["total_delivered_frames"]) / fps
            )
            if source_audio is None:
                audio_source = "none"
            else:
                audio_source = "source"
                assembly_manifest = dict(
                    manifest,
                    compatibility=dict(manifest["compatibility"], source_audio_hash=_chain._audio_fingerprint(source_audio)),
                )
        result = super().assemble(
            manifest=assembly_manifest,
            audio_source=audio_source,
            filename=final_name,
            audio_bitrate=256,
            source_audio=source_audio,
            publish_review=bool(save_output),
        )
        if save_output:
            return result

        final_path = os.path.abspath(result["result"][0])
        preview_path = self._temporary_preview_path(manifest)
        os.replace(final_path, preview_path)
        if not bool(preserve_recovery):
            self._remove_completed_run(manifest, keep_path=preview_path)
        status = "temporary final preview ready"
        _chain._publish_final_review_preview(manifest, preview_path, status)
        return {
            "ui": {"text": [status], "videos": [_chain._video_output_item(preview_path)]},
            "result": (preview_path,),
        }


class SimpleMagi2OptionalLoraLoader:
    """Optional LoRA loader supporting BOTH MAGI2_HOME_MODEL dicts and ComfyUI MODEL patchers."""

    def __init__(self):
        self.loaded_lora = None

    @staticmethod
    def _magi2_loras():
        names = list(folder_paths.get_filename_list("loras"))
        magi2_lora_dir = os.path.join(folder_paths.models_dir, "magi2", "loras")
        if os.path.isdir(magi2_lora_dir):
            for root, _, files in os.walk(magi2_lora_dir):
                for f in sorted(files):
                    if f.endswith(".safetensors"):
                        rel = os.path.relpath(os.path.join(root, f), magi2_lora_dir).replace("\\", "/")
                        entry = f"magi2/{rel}"
                        if entry not in names:
                            names.append(entry)
        return ["None", *names]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (ANY_MODEL, {"tooltip": "Connect either MAGI2_HOME_MODEL or ComfyUI MODEL."}),
                "lora_name": (cls._magi2_loras(),),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
            },
            "optional": {
                "skip_layers": ("STRING", {"default": "", "tooltip": "MAGI-2 layers (0-39) to skip, e.g. 0,1,38,39."}),
            },
        }

    RETURN_TYPES = (ANY_MODEL,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_optional_lora"
    CATEGORY = "MAGI-2/Simple Chain/Loaders"

    def load_optional_lora(self, model, lora_name, strength_model, skip_layers=""):
        if str(lora_name).strip().lower() == "none" or float(strength_model) == 0.0:
            return (model,)

        # 1. Native MAGI2_HOME_MODEL dict from ComfyUI-MAGI2-Mamad
        if isinstance(model, dict) and "experts" in model:
            import nodes as comfy_nodes
            cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("MAGI2HomeLoadLoRA")
            if cls is None:
                raise RuntimeError("ComfyUI-MAGI2-Mamad is required to load LoRAs onto MAGI2_HOME_MODEL.")
            return cls().load(model, lora_name, float(strength_model), skip_layers=skip_layers)

        # 2. MAGI-2 KSampler ModelPatcher from 'MAGI-2 Home for KSampler'
        if hasattr(getattr(model, "model", None), "home"):
            import nodes as comfy_nodes
            cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("MAGI2HomeLoadLoRAModel")
            if cls is not None:
                return cls().load(model, lora_name, float(strength_model), skip_layers=skip_layers)

        # 3. Standard ComfyUI ModelPatcher fallback
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora, lora_metadata = None, None
        if self.loaded_lora is not None and self.loaded_lora[0] == lora_path:
            _, lora, lora_metadata = self.loaded_lora
        if lora is None:
            lora, lora_metadata = comfy.utils.load_torch_file(lora_path, safe_load=True, return_metadata=True)
            self.loaded_lora = (lora_path, lora, lora_metadata)
        patched, _ = comfy.sd.load_lora_for_models(model, None, lora, float(strength_model), 0.0, lora_metadata=lora_metadata)
        return (patched,)


class SimpleMagi2DirectEditPreview:
    """Encode and preview a single-pass MAGI-2 clip with frame-exact audio."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("FLOAT", {"default": 12.5, "min": 1.0, "max": 120.0, "step": 0.5}),
                "filename": ("STRING", {"default": "%date:yyyy-MM-dd%_magi2_preview"}),
                "save_output": ("BOOLEAN", {"default": True}),
                "show_preview": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "preview_output_subfolder": ("STRING", {"default": ""}),
                "audio": ("AUDIO",),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "video_path", "status")
    FUNCTION = "preview"
    OUTPUT_NODE = True
    CATEGORY = "MAGI-2/Simple Chain/Preview"

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("NaN")

    def preview(
        self, images, fps, filename, save_output, show_preview, audio=None,
        prompt=None, extra_pnginfo=None, unique_id=None, preview_output_subfolder="",
    ):
        frame_rate = float(fps)
        height, width = int(images.shape[1]), int(images.shape[2])
        if not bool(save_output) and not bool(show_preview):
            return {"ui": {"text": ["Preview disabled"]}, "result": (images, "", "Preview disabled")}

        output_preview = bool(str(preview_output_subfolder).strip())
        root = folder_paths.get_output_directory() if (bool(save_output) or output_preview) else folder_paths.get_temp_directory()
        subfolder = (
            _chain._safe_name(str(preview_output_subfolder).strip())
            if output_preview else os.path.join("video", "magi2_preview")
        )
        directory = os.path.join(root, subfolder)
        os.makedirs(directory, exist_ok=True)
        base = _chain._safe_name(_expand_date_tokens(str(filename)), "magi2_preview")
        if bool(save_output):
            path = os.path.join(directory, base + ".mp4")
            ver = 2
            while os.path.exists(path):
                path = os.path.join(directory, f"{base}_v{ver}.mp4")
                ver += 1
        else:
            path = os.path.join(directory, f"preview_{_chain._safe_name(str(unique_id or 'preview'), 'preview')}.mp4")

        tx = uuid.uuid4().hex
        silent = os.path.join(directory, f".{tx}.silent.mp4")
        wav_path = os.path.join(directory, f".{tx}.wav")
        muxed = os.path.join(directory, f".{tx}.muxed.mp4")
        meta_path = os.path.join(directory, f".{tx}.meta.txt")
        try:
            _chain._write_segment_video(images, silent, frame_rate, 18)
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                import imageio_ffmpeg
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            video_meta = {}
            if prompt is not None:
                video_meta["prompt"] = json.dumps(prompt)
            if isinstance(extra_pnginfo, dict):
                video_meta.update(extra_pnginfo)
            _chain._write_ffmetadata(meta_path, {"comment": json.dumps(video_meta)})
            if audio is None:
                _chain._run_ffmpeg([
                    ffmpeg, "-y", "-i", silent, "-i", meta_path,
                    "-map", "0:v:0", "-map_metadata", "1", "-c:v", "copy", "-movflags", "+faststart", muxed,
                ])
            else:
                _chain._write_wav(audio, wav_path)
                dur = float(images.shape[0]) / frame_rate
                _chain._run_ffmpeg([
                    ffmpeg, "-y", "-i", silent, "-i", wav_path, "-i", meta_path,
                    "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "2",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                    "-t", f"{dur:.9f}", "-movflags", "+faststart", muxed,
                ])
            os.replace(muxed, path)
            status = f"MAGI-2 preview ready · {int(images.shape[0])} frames · {width}x{height} · {frame_rate:g} fps"
            ui_res = {"text": [status]}
            if bool(show_preview):
                ui_res["videos"] = [{
                    "filename": os.path.basename(path),
                    "subfolder": subfolder,
                    "type": "output" if (bool(save_output) or output_preview) else "temp",
                }]
            return {"ui": ui_res, "result": (images, os.path.abspath(path), status)}
        finally:
            for tmp in (silent, wav_path, muxed, meta_path):
                _chain._safe_unlink(tmp)


class SimpleMagi2DimensionsScale:
    """Calculate a 16-pixel-aligned target canvas for MAGI-2."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 1920, "min": 1, "max": 1048576, "forceInput": True}),
                "height": ("INT", {"default": 1080, "min": 1, "max": 1048576, "forceInput": True}),
                "megapixels": ("FLOAT", {"default": 0.46, "min": 0.05, "max": 16.0, "step": 0.05,
                                         "tooltip": "0.46 MP matches MAGI-2's native 896x512 area."}),
                "multiple": ("INT", {"default": 16, "min": 2, "max": 256, "step": 2}),
            }
        }

    RETURN_TYPES = ("INT", "INT")
    RETURN_NAMES = ("width", "height")
    FUNCTION = "scale"
    CATEGORY = "MAGI-2/Simple Chain"

    def scale(self, width, height, megapixels, multiple):
        factor = math.sqrt(float(megapixels) * 1_000_000 / (int(width) * int(height)))
        return tuple(max(int(multiple), round(int(d) * factor / int(multiple)) * int(multiple)) for d in (width, height))


class SimpleMagi2CompactContinuousPlanJSON:
    """Build a multi-scene MAGI-2 plan JSON from Director Chat scene_prompts or a single prompt."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"forceInput": True}),
                "scene_count": ("INT", {"default": 2, "min": 1, "max": 16}),
                "seconds_per_scene": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 30.0, "step": 0.5}),
            },
            "optional": {
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 16, "min": 1, "max": 100}),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("plan_json", "scene_count", "output_seconds", "status")
    FUNCTION = "build"
    CATEGORY = "MAGI-2/Simple Chain"

    def build(self, prompt, scene_count, seconds_per_scene, seed=42, steps=16):
        payload_text = str(prompt or "").strip()
        if not payload_text:
            raise ValueError("Compact continuous plan received an empty prompt.")
        count = max(1, min(16, int(scene_count)))
        scene_prompts = None
        try:
            parsed = json.loads(payload_text)
            if isinstance(parsed, dict) and isinstance(parsed.get("scene_prompts"), list):
                scene_prompts = [str(item or "").strip() for item in parsed["scene_prompts"]]
        except json.JSONDecodeError:
            pass
        if scene_prompts is None:
            scene_prompts = [payload_text] * count
        if len(scene_prompts) != count or any(not p for p in scene_prompts):
            raise ValueError(f"Expected {count} non-empty scene prompts; received {len(scene_prompts)}.")

        sec = float(seconds_per_scene)
        shots = [
            {
                "id": f"continuous_scene_{idx:03d}",
                "duration_seconds": sec,
                "steps": int(steps),
                "seed": int(seed) + idx - 1,
                "prompt": scene_prompts[idx - 1],
            }
            for idx in range(1, count + 1)
        ]
        payload = {
            "summary": f"{count} continuous MAGI-2 scenes ({sec:.1f}s each).",
            "director_mode": "Continuous Story",
            "prompt_prefix": "",
            "shots": shots,
        }
        total_sec = count * sec
        return json.dumps(payload, ensure_ascii=False), count, total_sec, f"{count} scene(s) × {sec:.1f}s = {total_sec:.1f}s"


from .chain_finish import (
    NODE_CLASS_MAPPINGS as _FINISH_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _FINISH_NAMES,
)
from .clip_bin import (
    NODE_CLASS_MAPPINGS as _BIN_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _BIN_NAMES,
)
from .previous_clip import (
    NODE_CLASS_MAPPINGS as _PREVIOUS_CLASSES,
    NODE_DISPLAY_NAME_MAPPINGS as _PREVIOUS_NAMES,
)

NODE_CLASS_MAPPINGS = {
    "SimpleMagi2ChainPlan": SimpleMagi2ChainPlan,
    "SimpleMagi2ChainLoopStart": SimpleMagi2ChainLoopStart,
    "SimpleMagi2ExistingVideoContext": SimpleMagi2ExistingVideoContext,
    "SimpleMagi2ChainCurrent": SimpleMagi2ChainCurrent,
    "SimpleMagi2ChainContext": SimpleMagi2ChainContext,
    "SimpleMagi2LoopTrim": SimpleMagi2LoopTrim,
    "SimpleMagi2BaseContextDecode": SimpleMagi2BaseContextDecode,
    "SimpleMagi2ChainSegmentSave": SimpleMagi2ChainSegmentSave,
    "SimpleMagi2ChainLoopEnd": SimpleMagi2ChainLoopEnd,
    "SimpleMagi2ChainAssemble": SimpleMagi2ChainAssemble,
    "SimpleMagi2DirectEditPreview": SimpleMagi2DirectEditPreview,
    "SimpleMagi2FrameGate": SimpleMagi2FrameGate,
    "SimpleMagi2OptionalLoraLoader": SimpleMagi2OptionalLoraLoader,
    "SimpleMagi2DimensionsScale": SimpleMagi2DimensionsScale,
    "SimpleMagi2CompactContinuousPlanJSON": SimpleMagi2CompactContinuousPlanJSON,
    **_BIN_CLASSES,
    **_FINISH_CLASSES,
    **_PREVIOUS_CLASSES,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SimpleMagi2ChainPlan": "Simple MAGI-2 Chain Plan",
    "SimpleMagi2ChainLoopStart": "Simple MAGI-2 Start / Resume",
    "SimpleMagi2ExistingVideoContext": "Simple MAGI-2 Existing Video — Continuation Context",
    "SimpleMagi2ChainCurrent": "Simple MAGI-2 Current Scene — Prompt / Seed / Timing",
    "SimpleMagi2ChainContext": "Simple MAGI-2 Context — Masked AV / Clean Cut",
    "SimpleMagi2LoopTrim": "Simple MAGI-2 Trim + Lock Audio",
    "SimpleMagi2BaseContextDecode": "Simple MAGI-2 Base Decode — Context Tail Only",
    "SimpleMagi2ChainSegmentSave": "Simple MAGI-2 Save Scene + Checkpoint",
    "SimpleMagi2ChainLoopEnd": "Simple MAGI-2 Loop Until Final Scene",
    "SimpleMagi2ChainAssemble": "Simple MAGI-2 Assemble Final Video",
    "SimpleMagi2DirectEditPreview": "Simple MAGI-2 Direct Preview — Video + Audio",
    "SimpleMagi2FrameGate": "Simple MAGI-2 Frame Gate — First / Last Frame",
    "SimpleMagi2OptionalLoraLoader": "Simple MAGI-2 Load LoRA — Optional",
    "SimpleMagi2DimensionsScale": "Simple MAGI-2 Dimensions Scale (16px)",
    "SimpleMagi2CompactContinuousPlanJSON": "Simple MAGI-2 Compact Continuous — Scene Count",
    **_BIN_NAMES,
    **_FINISH_NAMES,
    **_PREVIOUS_NAMES,
}

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
