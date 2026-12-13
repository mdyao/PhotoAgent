"""Conservative prompt wrapping for generative image editors."""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, Set

# Prompts that tend to cause hallucinated content / heavy color shifts.
_RISKY_PHRASES = (
    "film grain",
    "add mist",
    "add fog",
    "add haze",
    "atmospheric fog",
    "light ray",
    "light rays",
    "particle",
    "dreamy",
    "nostalgic mood",
    "atmosphere by adding",
)

_PRESERVE_SUFFIX = (
    " Keep the same objects, people, layout and composition. "
    "Do not add fog, mist, grain, glow, particles, or new objects. "
    "Preserve natural colors."
)

_SUBTLE_ILLUMINATION = (
    "Subtly balance exposure and contrast on the existing scene. "
    "Keep all objects and composition unchanged. Preserve natural colors."
)

_COMPOSITION_PROMPT = (
    "Crop and reframe to better emphasize the main subject using the rule of thirds; "
    "remove excess empty margins only. Do not add or remove objects."
)

_OBJECT_REMOVE_PROMPT = (
    "Remove only small distracting background clutter; "
    "keep the main subject and scene layout unchanged."
)

_GENERATIVE_EDITOR_TYPES = frozenset({
    "local_diffusion",
    "gemini",
    "openai_image",
    "nano_banana",
    "zimage",
    "local_icedit",
    "qwen_image_edit",
    "longcat_image_edit",
    "local_step1x",
    "bagel",
})

_HEAVY_KONTEXT_EDITORS = frozenset({"flux"})


def is_risky_generative_prompt(prompt: str) -> bool:
    lower = (prompt or "").lower()
    return any(p in lower for p in _RISKY_PHRASES)


def _clean_redundant_text(text: str) -> str:
    text = re.sub(r"\b(and|with|plus)\s+(and|with|plus)\b", r"\1", text, flags=re.I)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,;.")
    return text


def _soften_risky_but_keep_intent(prompt: str) -> str:
    text = str(prompt or "").strip()
    if not text:
        return text
    replacements = (
        ("film grain", "fine detail"),
        ("add mist", ""),
        ("mist", ""),
        ("add fog", ""),
        ("fog", ""),
        ("add haze", ""),
        ("haze", ""),
        ("light ray", "subtle lighting"),
        ("particle", ""),
        ("vignette", "gentle tone balance"),
        ("golden hour", "warm lighting"),
        ("blue tint", "natural color balance"),
        ("color grade", "tone balance"),
        ("cinematic glow", "subtle lighting"),
        ("warm glow", "subtle lighting"),
        ("enhance the glow", "subtly balance exposure"),
        ("glow of the", "lighting on the"),
        ("light rays", "subtle lighting"),
        ("light ray", "subtle lighting"),
        ("cool tint", "natural color balance"),
        ("dreamy", ""),
        ("nostalgic mood", ""),
        ("atmosphere by adding", "atmosphere with"),
    )
    out = text
    for old, new in replacements:
        out = re.sub(re.escape(old), new, out, flags=re.I)
    out = _clean_redundant_text(out)
    # Keep the original intent when there is still meaningful content left;
    # otherwise fall back to the conservative stock prompt.
    words = [w for w in re.split(r"\W+", out.lower()) if w]
    meaningful = [w for w in words if w not in {"add", "with", "and", "the", "a", "an"}]
    if len(meaningful) >= 3:
        return out + ". Keep natural colors and existing objects."
    return ""


def soften_risky_prompt(prompt: str, instruction_type: str = "") -> str:
    """Replace hallucination-prone instructions with conservative alternatives.

    Spatial crop/remove prompts must keep their target (side, person, car).
    Empty injected steps still fall back to the generic templates.
    """
    it = (instruction_type or "").strip().lower()
    text = (prompt or "").strip()
    if it in ("composition", "layout_adjust", "crop"):
        if not text:
            return _COMPOSITION_PROMPT
        if is_risky_generative_prompt(text):
            return _COMPOSITION_PROMPT
        return text
    if it in ("object_remove",):
        if not text:
            return _OBJECT_REMOVE_PROMPT
        if is_risky_generative_prompt(text):
            return _OBJECT_REMOVE_PROMPT
        return text
    if it in ("illumination_change", "brightness", "contrast", "color_grade", "atmosphere"):
        if not is_risky_generative_prompt(text):
            return text or _SUBTLE_ILLUMINATION
        kept = _soften_risky_but_keep_intent(prompt)
        return kept or _SUBTLE_ILLUMINATION
    if is_risky_generative_prompt(prompt):
        kept = _soften_risky_but_keep_intent(prompt)
        return kept or _SUBTLE_ILLUMINATION
    return prompt


def wrap_generative_prompt(prompt: str, *, op_type: str = "") -> str:
    text = (prompt or "").strip()
    if not text:
        return text
    if _PRESERVE_SUFFIX.strip().lower() in text.lower():
        return text
    op = (op_type or "").lower()
    if op in ("object_remove", "layout_adjust", "composition", "crop"):
        guard = (
            " Edit conservatively; remove only the specified clutter or adjust framing only."
        )
    elif op in ("illumination_change", "brightness", "contrast", "color_grade"):
        guard = " Apply a subtle adjustment only; do not restyle the image."
    else:
        guard = _PRESERVE_SUFFIX
    return f"{text.rstrip('.')}.{guard}"


def apply_editor_prompt_guard(
    action: Dict[str, Any],
    *,
    editor_name: str,
    model_type: str,
    op_type: str = "",
) -> Dict[str, Any]:
    """Return a shallow copy of action with a conservative prompt for generative editors."""
    if model_type not in _GENERATIVE_EDITOR_TYPES:
        return action
    out = copy.copy(action)
    prompt = (
        out.get("prompt")
        or out.get("description")
        or out.get("instruction")
        or ""
    )
    prompt = str(prompt).strip()
    it = str(out.get("instruction_type") or out.get("operation_type") or op_type)
    prompt = soften_risky_prompt(prompt, it)
    prompt = wrap_generative_prompt(prompt, op_type=it or op_type)
    out["prompt"] = prompt
    if "description" in out:
        out["description"] = prompt
    meta = dict(out.get("metadata") or {})
    meta["prompt_guard"] = True
    out["metadata"] = meta
    neg = str(out.get("negative_prompt") or "").strip()
    extra_neg = (
        "fog, mist, haze, film grain, oversaturated, color cast, "
        "new objects, duplicated people, artifacts, cartoon, illustration"
    )
    out["negative_prompt"] = f"{neg}, {extra_neg}".strip(", ") if neg else extra_neg
    if editor_name in _HEAVY_KONTEXT_EDITORS:
        meta["kontext_conservative"] = True
    return out


def editors_avoid_heavy_kontext(op_type: str) -> Set[str]:
    """Editors to deprioritize for look-only / geometry edits (avoid heavy re-render)."""
    op = (op_type or "").lower()
    if op in {
        "illumination_change", "brightness", "contrast", "color_grade",
        "sharpness", "denoise",
        # 几何构图应走 geom_crop，不走 Kontext 整图重绘
        "composition", "layout_adjust", "crop",
    }:
        return set(_HEAVY_KONTEXT_EDITORS)
    return set()
