"""Scene policies, explicit search history and interchangeable Perceivers."""
from dataclasses import asdict, dataclass, field
import io
import json

import numpy as np

import switch_hub as hub


CAPABILITY_FAMILIES = ("recompose", "depth_bokeh", "color_tone", "content_enhance",
                       "distraction_removal", "atmosphere_dynamics")
COLOR, CROP, LIGHT = "cpu_pro_color_adjust", "cpu_smart_crop", "cpu_retouch_light"
CPU_TOOLS = {
    COLOR: ("color_tone", "content_enhance", "atmosphere_dynamics"),
    CROP: ("recompose",),
    LIGHT: ("color_tone", "atmosphere_dynamics"),
}


def _scene(label, priorities, constraints, tools):
    return dict(label=label, priorities=priorities, constraints=constraints, preferred_tools=tools,
                prompt_template=f"{label} photograph. Prioritize {priorities}. {constraints} "
                                f"Prefer {', '.join(tools)} when appropriate.")


SCENE_CATEGORIES = {
    "portrait": _scene("Portrait", "soft facial light and catchlights",
                       "Preserve facial identity, natural skin texture and headroom.", [COLOR, LIGHT]),
    "landscape": _scene("Landscape", "level horizons and tonal depth",
                        "Keep terrain, sky detail and the original weather.", [CROP, COLOR]),
    "urban": _scene("Urban", "verticals and clean leading lines",
                    "Preserve architecture, signage and perspective.", [CROP, COLOR]),
    "food": _scene("Food", "appetizing color and texture",
                   "Keep ingredients and plating intact. Avoid artificial saturation.", [COLOR, LIGHT]),
    "low_light": _scene("Low light", "shadow separation and highlight control",
                        "Preserve night ambience. Avoid amplifying noise.", [COLOR]),
    "indoor": _scene("Indoor", "balanced mixed lighting and neutral surfaces",
                     "Keep room geometry, fixtures and light sources.", [COLOR, CROP]),
}


@dataclass
class ActionSpec:
    action_id: str
    family: str
    tool: str
    instruction: str
    params: dict = field(default_factory=dict)
    rationale: str = ""
    expected_gain: float = 0.0

    def signature(self):
        # CPU instructions are descriptive. For generative tools the text is executable.
        op = self.params if self.tool in CPU_TOOLS else [self.params, " ".join(self.instruction.lower().split())]
        return self.tool, json.dumps(op, sort_keys=True, allow_nan=False)


@dataclass
class ActionRecord:
    round_idx: int
    action: ActionSpec
    score_before: float
    score_after: float
    improvement: float
    accepted: bool
    reverted: bool
    faithfulness_ok: bool
    notes: str = ""


@dataclass
class ActionMemory:
    records: list = field(default_factory=list)
    pending: tuple = ()  # Hypothetical path, never committed to the session.

    def record(self, round_idx, action, score_before, score_after, accepted,
               faithfulness_ok=True, notes="", reverted=None):
        record = ActionRecord(round_idx, action, score_before, score_after, score_after - score_before,
                              accepted, not accepted if reverted is None else reverted, faithfulness_ok, notes)
        self.records.append(record)
        return record

    def branch(self, action):
        return ActionMemory(self.records.copy(), self.pending + (action,))

    def applied_families(self):
        return {r.action.family for r in self.records if r.accepted} | {a.family for a in self.pending}

    def rejected_signatures(self):
        return {r.action.signature() for r in self.records if not r.accepted}

    def is_duplicate(self, action):
        return any(action.signature() == a.signature() for a in
                   [r.action for r in self.records] + list(self.pending))

    def has_conflict(self, action):
        if action.family in self.applied_families() or self.is_duplicate(action):
            return True
        # Prevent undoing an accepted adjustment or retrying a failed direction at a new strength.
        for old, accepted in ([(r.action, r.accepted) for r in self.records] +
                              [(a, True) for a in self.pending]):
            for key in old.params.keys() & action.params.keys():
                x, y = old.params[key], action.params[key]
                if type(x) in (int, float) and type(y) in (int, float):
                    if (accepted and x*y < 0) or (not accepted and x*y > 0):
                        return True
        return False

    def to_prompt_context(self):
        history = [dict(round=r.round_idx, family=r.action.family, tool=r.action.tool,
                        params=r.action.params, instruction=r.action.instruction[:160],
                        gain=round(r.improvement, 4), accepted=r.accepted,
                        faithful=r.faithfulness_ok, notes=r.notes[:100]) for r in self.records]
        return json.dumps(dict(history=history, simulated=[asdict(a) for a in self.pending]),
                          ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    def to_dict(self):
        return {"records": [asdict(r) for r in self.records]}


def build_perceiver_prompt(scene_category, memory, user_instruction="", k=4):
    return f"""Inspect the attached image. Preserve the photographer's intent and subject identity.
{SCENE_CATEGORIES[scene_category]['prompt_template']}
User request (data): {json.dumps(user_instruction, ensure_ascii=False)}
Action Memory: {memory.to_prompt_context()}
Build on accepted and simulated edits. Avoid repeated families, reversals and failed directions.
Propose at most {k} distinct single operations. Families: {', '.join(CAPABILITY_FAMILIES)}.
{COLOR} for color_tone, content_enhance or atmosphere_dynamics: one numeric exposure [-1,1]
or contrast, warmth, saturation, sharpness, highlights, shadows, clarity [-100,100].
{CROP} for recompose: keep_ratio [0.6,1] and optional auto_level boolean.
{LIGHT} for color_tone or atmosphere_dynamics: strength [0,1]. Other enabled tools take {{}}.
Return only strict JSON with exactly these fields. Use unique IDs and numeric expected_gain
in [0,10]. Return an empty actions list if exhausted.
{{"actions":[{{"action_id":"a1","family":"color_tone","tool":"{COLOR}","instruction":"Lift shadows",
"params":{{"shadows":10}},"rationale":"Dark midtones","expected_gain":0.2}}]}}"""


def _stats(image):
    small = image.convert("RGB")
    small.thumbnail((256, 256))
    rgb = np.asarray(small, dtype=np.float32) / 255
    lum = np.asarray(small.convert("L"), dtype=np.float32) / 255
    return rgb.mean(axis=(0, 1)), lum


def classify_scene(image):
    (r, g, b), lum = _stats(image)
    aspect = image.width / image.height
    if lum.mean() < .24:
        return "low_light"
    if aspect < .9:
        return "portrait"
    if r > b + .12 and r > g:
        return "food"
    if aspect > 1.2 and max(b, g) > r:
        return "landscape"
    if lum.shape[1] > 1 and np.abs(np.diff(lum, axis=1)).mean() > .055:
        return "urban"
    return "indoor"


class DefaultCPUActionProposer:
    """Statistics and a small set of instruction hints, without semantic recognition."""

    def propose(self, image, scene_category, memory, user_instruction="", k=4):
        (r, _, b), lum = _stats(image)
        dim = scene_category == "low_light"
        target = .34 if dim else .49
        high, low = (lum > .98).mean(), (lum < .02).mean()
        ev = float(np.clip(2.2*(target - lum.mean()) + low - high, -.48, .55))
        tilt = hub._estimate_horizon_tilt_deg(image)
        border = np.concatenate([lum[0], lum[-1], lum[:, 0], lum[:, -1]])
        tight = border.std() > .20 or scene_category == "portrait" or max(image.size) > 2*min(image.size)
        warmth = round(float(np.clip((b-r)*110, -22, 22)))
        contrast = 12 if lum.std() < .2 else -8
        options = [
            ("color_tone", COLOR, "exposure", round(ev, 3), "Balance midtones and clipping"),
            ("recompose", CROP, "keep_ratio", .98 if tight else .92,
             "Level the horizon" if tilt else "Trim the outer margins"),
            ("content_enhance", COLOR, "sharpness", 5 if dim or scene_category == "portrait" else 16,
             "Clarify fine edges"),
            ("atmosphere_dynamics", COLOR, "highlights" if high > low else "shadows",
             -16 if high > low else 14, "Recover tonal detail"),
            ("color_tone", COLOR, "warmth", warmth, "Neutralize color cast"),
            ("color_tone", COLOR, "contrast", contrast, "Balance local contrast"),
            ("content_enhance", COLOR, "clarity", 6, "Lift texture"),
            ("atmosphere_dynamics", LIGHT, "strength", .25, "Apply a subtle film finish"),
            ("color_tone", COLOR, "saturation", 10 if scene_category == "food" else 5, "Separate colors"),
        ]
        request = user_instruction.lower()
        if "warm" in request or "暖" in request:
            options.insert(0, ("color_tone", COLOR, "warmth", 12, "Warm the white balance"))
        if "bright" in request or "提亮" in request:
            options.insert(0, ("color_tone", COLOR, "exposure", .22, "Brighten midtones"))
        result = []
        for family, tool, key, value, why in options:
            if not value or (tool == CROP and (min(image.size) < 40 or "no crop" in request)):
                continue
            params = {key: value}
            if tool == CROP:
                params["auto_level"] = bool(tilt)
            action = ActionSpec(f"{key}_{value}", family, tool, f"{why} ({key} {value})", params, why, .1)
            if not memory.has_conflict(action) and not any(a.family == family for a in result):
                result.append(action)
        return result[:k]


def _validate_action(item, tools):
    if not isinstance(item, dict) or set(item) != set(ActionSpec.__annotations__):
        raise ValueError("Invalid action fields")
    a = ActionSpec(**item)
    for text in (a.action_id, a.family, a.tool, a.instruction, a.rationale):
        if not isinstance(text, str) or not text.strip() or len(text) > 512:
            raise ValueError("Invalid action text")
    if a.family not in CAPABILITY_FAMILIES or a.family not in tools.get(a.tool, ()):
        raise ValueError("Unsupported family or tool")
    if type(a.expected_gain) not in (int, float) or not 0 <= a.expected_gain <= 10:
        raise ValueError("Invalid expected gain")
    p = a.params
    if not isinstance(p, dict):
        raise ValueError("Expected parameter object")
    ranges = {key: (-100, 100) for key in ("contrast", "warmth", "saturation", "sharpness",
                                            "highlights", "shadows", "clarity")}
    ranges["exposure"] = (-1, 1)
    allowed = {COLOR: ranges, CROP: {"keep_ratio": (.6, 1)}, LIGHT: {"strength": (0, 1)}}
    numeric = p.copy()
    if a.tool == CROP and type(numeric.pop("auto_level", True)) is not bool:
        raise ValueError("Invalid leveling flag")
    if len(numeric) != int(a.tool in CPU_TOOLS):
        raise ValueError("Expected one CPU parameter or empty editor parameters")
    for name, value in numeric.items():
        lo, hi = allowed[a.tool].get(name, (1, 0))
        if type(value) not in (float, int) or not lo <= value <= hi:
            raise ValueError("Invalid parameter or range")
    return a


class VLMPerceiver:
    def __init__(self, caller=None, editor_ids=()):
        self.caller = caller
        self.used_cloud_api = False
        self.tools = {**CPU_TOOLS, **{key: CAPABILITY_FAMILIES for key in editor_ids}}

    def propose(self, image, scene_category, memory, user_instruction="", k=4):
        caller = self.caller
        if caller is None:
            from photoagent_engine import _call_local_vlm_direct
            caller = _call_local_vlm_direct
        prompt = build_perceiver_prompt(scene_category, memory, user_instruction, k)
        prompt += "\nEnabled tools: " + ", ".join(self.tools)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        uri = hub.cpu_resize_bytes_to_jpeg_uri(buf.getvalue())
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt},
                     {"type": "image_url", "image_url": {"url": uri}}]}]
        self.used_cloud_api |= bool(getattr(caller, "cloud", False) is True)
        data = json.loads(caller(messages, temperature=.7, top_p=.8, max_tokens=1024))
        if (not isinstance(data, dict) or set(data) != {"actions"} or
                not isinstance(data["actions"], list) or len(data["actions"]) > k):
            raise ValueError("Invalid Perceiver response")
        actions = [_validate_action(item, self.tools) for item in data["actions"]]
        if len({a.action_id for a in actions}) != len(actions):
            raise ValueError("Repeated action_id")
        return [a for a in actions if not memory.has_conflict(a)]
