"""Local operations and an explicit allowlist for optional generative editors."""
from dataclasses import dataclass
import io
from pathlib import Path
import tempfile
import time

from PIL import Image

import switch_hub as hub
from .prompts_and_memory import COLOR, CROP, LIGHT


@dataclass
class ExecutionResult:
    image: Image.Image
    tool_id: str
    used_cloud_api: bool
    low_res: bool
    elapsed_sec: float
    meta: dict


def downsample_for_simulation(img, scale=.5):
    if not 0 < scale <= 1:
        raise ValueError("Scale must be in (0, 1]")
    factor = min(1., max(scale, 192/min(img.size)))
    if factor == 1:
        return img.copy()
    return img.resize(tuple(round(n*factor) for n in img.size), Image.Resampling.LANCZOS)


class ActionExecutor:
    def __init__(self, editor_ids=(), *, allow_cloud=False, seed=42, cancel_event=None):
        self.editor_ids = frozenset(editor_ids)
        self.allow_cloud = allow_cloud
        self.used_cloud_api = False
        self.seed = seed
        self.cancel_event = cancel_event

    def execute(self, image, action, *, low_res=False):
        """The caller scales the root once. Descendants inherit the parent resolution."""
        start = time.monotonic()
        tool = action.tool
        cloud = False
        if tool == COLOR:
            aliases = {"warmth": "temperature", "saturation": "vibrance", "sharpness": "sharpen"}
            params = {aliases.get(k, k): v for k, v in action.params.items()}
            edited, meta = hub.cpu_pro_color_adjust(image, params, return_image=True)
        elif tool == CROP:
            edited, meta = hub.cpu_smart_crop(image, action.params, return_image=True)
        elif tool == LIGHT:
            edited, meta = hub.cpu_retouch_light(image, return_image=True, **action.params)
        else:
            cloud = hub.is_api_editor_id(tool)
            if tool not in self.editor_ids or (cloud and not self.allow_cloud):
                raise ValueError("Editor is not enabled")
            import photoagent_engine as engine
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "input.png"
                image.save(path)
                self.used_cloud_api |= cloud
                engine._record_provider(tool, cloud)
                raw, meta = engine.call_local_editor(tool, path, action.instruction, seed=self.seed,
                                                     cancel_event=self.cancel_event)
            with hub.open_checked_image(io.BytesIO(raw)) as result:
                edited = result.convert("RGB")
        return ExecutionResult(edited, tool, cloud, low_res, time.monotonic()-start, meta)
