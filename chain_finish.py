"""Simple MAGI-2 Finish Clip (to Clip Bin): combines Segment Save + Loop End + Assemble Final Video."""

import os

from .clip_bin import CONTINUATION_SUFFIX
from .masked_context import STILL_FRAMES
from .stable_engine import chain_nodes as _chain

def save_continuation(video_path, state, images, sampled_latent):
    """Save the last scene's sampled MAGI-2 AV latent and context frames next to the finished MP4."""
    from safetensors.torch import save_file

    compact = _chain._compact_latent(sampled_latent)
    video, audio = compact["samples"]
    plan = state["plan"]
    index = int(state.get("index", 1))
    shot = plan["shots"][index - 1]
    length = int(plan["compatibility"]["context_length"])
    tensors = {
        "video": video.contiguous(),
        "audio": audio.contiguous(),
        "context_frames": images[-length:].detach().cpu().contiguous(),
    }
    keystone = _keystone_to_keep(state, video, sampled_latent)
    if keystone is not None:
        tensors["keystone_video"] = keystone.detach().cpu().contiguous()

    lead = int(sampled_latent.get("magi2_lead", 0)) if isinstance(sampled_latent, dict) else 0
    # Compute exact head_trim applied to this scene so raw_end_frame is anchored to t=0 of `audio`
    external_first = index == 1 and bool(state.get("external_context"))
    if index > 1 or external_first:
        planned_trim = max(0, int(shot["raw_frames"]) - int(shot["delivered_frames"]))
        pre_still = int(plan["compatibility"].get("pre_still_trim", 0))
        head_trim = max(0, planned_trim - pre_still)
    else:
        head_trim = 0
    delivered_frames = int(images.shape[0])
    raw_v_frames = 1 + 4 * (int(video.shape[2]) - 1)
    raw_end_frame = min(raw_v_frames, lead + head_trim + delivered_frames)
    inferred_still = max(0, raw_v_frames - raw_end_frame)
    still = int(sampled_latent.get("magi2_still", inferred_still)) if isinstance(sampled_latent, dict) else inferred_still

    path = str(video_path) + CONTINUATION_SUFFIX
    save_file(
        tensors,
        path + ".tmp",
        metadata={
            "format": "simple_magi2_continuation_v1",
            "magi2_still": str(still),
            "magi2_lead": str(lead),
            "raw_end_frame": str(raw_end_frame),
        },
    )
    os.replace(path + ".tmp", path)
    return path

def _keystone_to_keep(state, video, sampled_latent):
    if isinstance(sampled_latent, dict) and "_simple_magi2_keystone_real" in sampled_latent:
        return video[:, :, 0:1]
    inherited = state.get("keystone_latent") if isinstance(state, dict) else None
    if inherited is not None:
        return inherited if inherited.ndim == 5 else inherited.unsqueeze(0)
    if not isinstance(state, dict) or state.get("external_context"):
        return None
    if int(state.get("index", 1)) <= 1:
        return video[:, :, 0:1]
    try:
        from . import SimpleMagi2ChainContext
        return SimpleMagi2ChainContext._keystone_of(state)
    except Exception:
        return None


class SimpleMagi2ChainSaveFinish(_chain.Magi2ChainLoopEnd):
    CATEGORY = "MAGI-2/Simple Chain"
    FUNCTION = "finish"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING", _chain.MANIFEST_TYPE)
    RETURN_NAMES = ("video_path", "manifest")
    OUTPUT_TOOLTIPS = (
        "Temporary finished clip of this run: connect to Simple MAGI-2 Clip Bin.",
        "Completed MAGI-2 chain manifest.",
    )
    DESCRIPTION = (
        "Saves each scene, continues the loop, and after the last scene joins them into the run's clip "
        "(with its .magi2ctx.safetensors continuation latent) for Simple MAGI-2 Clip Bin."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "flow": (_chain.FLOW_TYPE, {"rawLink": True}),
                "state": (_chain.STATE_TYPE,),
                "images": ("IMAGE", {"tooltip": "Delivered scene images AFTER Simple MAGI-2 Trim."}),
                "sampled_latent": ("LATENT", {"tooltip": "Raw sampler output from MAGI-2 Home Sampler."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Delivered decoded audio AFTER Simple MAGI-2 Trim."}),
                "delivery_images": ("IMAGE",),
                "source_audio": ("AUDIO",),
                "preserve_recovery": ("BOOLEAN", {"default": False}),
                "use_video_audio": ("BOOLEAN", {"default": False}),
            },
            "hidden": {
                "dynprompt": "DYNPROMPT",
                "unique_id": "UNIQUE_ID",
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    @classmethod
    def IS_CHANGED(cls, *args, **kwargs):
        return float("NaN")

    def finish(
        self, flow, state, images, sampled_latent, audio=None, delivery_images=None,
        source_audio=None, preserve_recovery=False, use_video_audio=False,
        dynprompt=None, unique_id=None, prompt=None, extra_pnginfo=None, **_ignored,
    ):
        saved = _chain.Magi2ChainSegmentSave().save(
            state, images, sampled_latent, audio=audio, prompt=prompt,
            extra_pnginfo=extra_pnginfo, delivery_images=delivery_images, show_preview=False,
        )
        segment = saved["result"][0]
        ended = self.end(flow, state, images, sampled_latent, segment, dynprompt=dynprompt, unique_id=unique_id)
        if isinstance(ended, dict):
            return ended
        manifest = ended[0]
        from . import SimpleMagi2ChainAssemble
        final = SimpleMagi2ChainAssemble().assemble(
            manifest, "%date:yyyy-MM-dd_HH-mm-ss%", False, source_audio=source_audio,
            preserve_recovery=bool(preserve_recovery), use_video_audio=bool(use_video_audio),
            prompt=prompt, unique_id=unique_id,
        )
        try:
            save_continuation(final["result"][0], state, images, sampled_latent)
        except Exception as error:
            _chain._LOG.warning("Simple MAGI-2 Finish Clip: no continuation latent saved (%s).", error)
        status = (final.get("ui") or {}).get("text") or ["clip ready for Simple MAGI-2 Clip Bin"]
        return {"ui": {"text": list(status)}, "result": (final["result"][0], manifest)}


NODE_CLASS_MAPPINGS = {"SimpleMagi2ChainSaveFinish": SimpleMagi2ChainSaveFinish}
NODE_DISPLAY_NAME_MAPPINGS = {"SimpleMagi2ChainSaveFinish": "Simple MAGI-2 Finish Clip (to Clip Bin)"}
