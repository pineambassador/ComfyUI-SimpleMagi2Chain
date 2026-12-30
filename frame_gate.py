"""First/last frame routing for Simple MAGI-2 scene chains."""


class SimpleMagi2FrameGate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "state": ("MAGI2_CHAIN_STATE",),
                "image": ("IMAGE",),
            },
            "optional": {"last_frame": ("IMAGE",)},
        }

    RETURN_TYPES = ("IMAGE", "BOOLEAN", "STRING", "IMAGE")
    RETURN_NAMES = ("first_frame", "is_first_scene", "status", "last_frame")
    FUNCTION = "select"
    CATEGORY = "MAGI-2/Simple Chain"
    DESCRIPTION = (
        "Pass the original opening image only on scene 1 of a new chain (not when it continues a clip of "
        "the Clip Bin or another video: then the previous clip's frames open the scene). "
        "The optional last frame passes through on every scene. "
        "Connect first_frame/last_frame directly to MAGI-2 Home Empty Latent."
    )

    def select(self, state, image, last_frame=None):
        scene = int(state["index"])
        first = scene == 1 and not state.get("external_context")
        status = (
            f"Scene {scene}: first frame {'connected' if first else 'omitted'}"
            f"{' (continuing a previous clip)' if scene == 1 and not first else ''}; "
            f"last frame {'connected' if last_frame is not None else 'omitted'}"
        )
        return image if first else None, first, status, last_frame
