"""Simple MAGI-2 Previous Clip: continue seamlessly from the newest clip in the Clip Bin."""

import os

from . import clip_bin
from .masked_context import STILL_FRAMES
from .stable_engine import chain_nodes as _chain


def newest_clip(bin_name, root=None):
    data = clip_bin.listing(bin_name, root)
    if not data["clips"]:
        return None
    clip = data["clips"][-1]
    return os.path.join(clip_bin.bin_dir(bin_name, root), clip_bin.CLIPS, clip["file"])


def load_continuation(clip_path):
    """Load the sampled MAGI-2 AV latent saved next to a Clip Bin clip, if present."""
    path = str(clip_path) + clip_bin.CONTINUATION_SUFFIX
    if not os.path.isfile(path):
        return None
    try:
        from safetensors import safe_open
        tensors = {}
        still = STILL_FRAMES
        lead = 0
        raw_end_frame = None
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if "magi2_still" in meta:
                still = int(meta["magi2_still"])
            if "magi2_lead" in meta:
                lead = int(meta["magi2_lead"])
            if "raw_end_frame" in meta:
                raw_end_frame = int(meta["raw_end_frame"])
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    except Exception as error:
        _chain._LOG.warning("Simple MAGI-2 Previous Clip: cannot read %s (%s); continuing from video.", path, error)
        return None
    if "video" not in tensors or "audio" not in tensors:
        return None
    prev_latent = {
        "samples": [tensors["video"], tensors["audio"]],
        "magi2_still": still,
        "magi2_lead": lead,
    }
    if raw_end_frame is not None:
        prev_latent["raw_end_frame"] = raw_end_frame
    exact = {"previous_latent": prev_latent}
    exact["keystone_latent"] = (
        tensors["keystone_video"] if "keystone_video" in tensors else tensors["video"][:, :, 0:1]
    )
    return exact


class SimpleMagi2PreviousClip:
    CATEGORY = "MAGI-2/Simple Chain"
    FUNCTION = "prepare"
    RETURN_TYPES = (_chain.EXTERNAL_CONTEXT_TYPE, "STRING")
    RETURN_NAMES = ("external_context", "status")
    OUTPUT_TOOLTIPS = (
        "Continuation context for Simple MAGI-2 Start / Resume, or None when starting fresh.",
        "Which clip is continued, or why the run starts fresh.",
    )
    DESCRIPTION = (
        "Continue from the newest clip of the Clip Bin when continue_previous is on "
        "(connect the `continue` output of Director Chat). Otherwise starts fresh."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": (_chain.PLAN_TYPE,),
                "bin_name": ("STRING", {
                    "default": "",
                    "tooltip": "Leave empty to follow this workflow's Simple MAGI-2 Clip Bin.",
                }),
                "continue_previous": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Connect the `continue` output of Director Chat.",
                }),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    @staticmethod
    def _bin(bin_name, prompt):
        return bin_name if str(bin_name or "").strip() else clip_bin.bin_from_prompt(prompt)

    @classmethod
    def IS_CHANGED(cls, plan=None, bin_name="", continue_previous=False, prompt=None, **_):
        if not continue_previous:
            return "fresh"
        path = newest_clip(cls._bin(bin_name, prompt))
        try:
            return f"{path}:{os.path.getmtime(path)}" if path else "empty"
        except OSError:
            return "missing"

    def prepare(self, plan, bin_name="", continue_previous=False, prompt=None):
        if not continue_previous:
            return None, "New scene: starts fresh (Use)."
        path = newest_clip(self._bin(bin_name, prompt))
        if not path or not os.path.isfile(path):
            _chain._LOG.warning("Simple MAGI-2 Previous Clip: Clip Bin is empty; starting fresh.")
            return None, "Continue requested, but the Clip Bin is empty: starting fresh."
        from comfy_api.latest import InputImpl
        from . import SimpleMagi2ExistingVideoContext

        target_fps = _chain._fps_of(plan)
        context, status = SimpleMagi2ExistingVideoContext().prepare(
            plan, source_fps=target_fps, prepend_original=False, source_video=InputImpl.VideoFromFile(path)
        )
        exact = load_continuation(path)
        if exact and isinstance(context, dict):
            context.update(exact)
            return context, f"Continues from {os.path.basename(path)} (same take, from its MAGI-2 latent). {status}"
        return context, f"Continues from {os.path.basename(path)} (from decoded video). {status}"


NODE_CLASS_MAPPINGS = {"SimpleMagi2PreviousClip": SimpleMagi2PreviousClip}
NODE_DISPLAY_NAME_MAPPINGS = {"SimpleMagi2PreviousClip": "Simple MAGI-2 Previous Clip (Continue)"}
