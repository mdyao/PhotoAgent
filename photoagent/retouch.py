"""Social-media retouch helpers for the optional `retouch` preset.

* ``choose_scene_and_style``   – pick a scene and a color style with the VLM.
* ``holistic_pass``  – ask several strong editors *in parallel* for a complete retouch in
  one shot (clutter removal + recompose + color style), judge every result against the
  original, and return the best faithful one. The iterative agent then refines it.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import yaml
from PIL import Image

from photoagent.config_loader import REPO_ROOT

logger = logging.getLogger(__name__)

_STYLES_PATH = os.path.join(REPO_ROOT, "config", "xhs_styles.yaml")


def load_styles(path: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    with open(path or _STYLES_PATH, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("styles") or {}


def load_scenes(path: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    p = path or os.path.join(os.path.dirname(_STYLES_PATH), "scene_recipes.yaml")
    with open(p, encoding="utf-8") as f:
        return (yaml.safe_load(f) or {}).get("scenes") or {}


def choose_scene_and_style(
    image: Image.Image, vlm_cfg: Dict[str, Any],
    styles: Dict[str, Dict[str, str]], scenes: Dict[str, Dict[str, str]],
    *,
    allow_api: Optional[bool] = None,
    vlm_client: Any = None,
    credential_binding: Optional[tuple] = None,
) -> Tuple[str, str]:
    """One VLM call: what kind of photo is this (scene recipe) and which color style suits it."""
    from photoagent.providers import (
        CredentialBindingError,
        ProviderNotConfiguredError,
        VLMClient,
    )
    from photoagent.sub_agents.execution_common import parse_strict_bool

    scene, style = "other", next(iter(styles))
    env_offline = parse_strict_bool(os.getenv("PHOTOAGENT_API_OFFLINE"), default=False)
    explicit_allow = True if allow_api is None else parse_strict_bool(allow_api, default=True)
    if env_offline or not explicit_allow:
        logger.info("Offline API policy active; skipping VLM scene/style call")
        return scene, style
    style_menu = "\n".join(
        f"- {n}: {s.get('label', n)} — best for {s.get('when', '')}" for n, s in styles.items()
    )
    scene_menu = ", ".join(scenes)
    prompt = (
        "You are a professional photographer and editorial photo retoucher.\n"
        f"1) What kind of photo is this? One of: {scene_menu}.\n"
        f"2) Which ONE color style would make it look best?\n{style_menu}\n"
        'Return ONLY JSON: {"scene": "<scene>", "style": "<style>"}'
    )
    try:
        client = (
            vlm_client
            if vlm_client is not None and hasattr(vlm_client, "chat")
            else VLMClient(vlm_cfg, credential_binding=credential_binding)
        )
        txt = client.chat(
            prompt, [image], max_tokens=80, temperature=0.0, json_mode=True
        )
        j0, j1 = txt.find("{"), txt.rfind("}")
        obj = json.loads(txt[j0:j1 + 1])
        if str(obj.get("scene", "")).strip() in scenes:
            scene = str(obj["scene"]).strip()
        if str(obj.get("style", "")).strip() in styles:
            style = str(obj["style"]).strip()
    except CredentialBindingError:
        raise
    except ProviderNotConfiguredError:
        if vlm_client is not None or credential_binding is not None:
            raise
        logger.warning(
            "scene/style selection failed (ProviderNotConfiguredError); using %s / %s",
            scene,
            style,
        )
    except Exception as e:  # never break an edit because of this
        logger.warning(
            "scene/style selection failed (%s); using %s / %s", type(e).__name__, scene, style
        )
    return scene, style


def _build_adapters(
    catalog: List[Dict[str, Any]],
    names: List[str],
    *,
    allow_api: bool = True,
    editor: Any = None,
    blocked_editors: Tuple[str, ...] = (),
    root_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create eligible adapters from the effective runtime editor, root_config, or catalog."""
    from photoagent.sub_agents.editor_registry import EditorRegistry, create_adapter
    from photoagent.sub_agents.execution_common import (
        merge_endpoint_config,
        parse_strict_bool,
    )
    from photoagent.sub_agents.hybrid_editor import HybridImageEditor

    allow_api_flag = parse_strict_bool(allow_api, default=True)
    local_types = HybridImageEditor._LOCAL_MODEL_TYPES
    blocked = set(blocked_editors or ())
    out: Dict[str, Any] = {}

    if editor is not None and getattr(editor, "registry", None) is not None:
        blocked |= set(getattr(editor, "session_blocked_editors", ()) or ())
        reg = editor.registry
        for n in names:
            if n in blocked:
                continue
            prof = reg.get_profile(n)
            if prof is None:
                continue
            if not allow_api_flag and prof.model_type not in local_types:
                continue
            if hasattr(reg, "is_profile_likely_available") and not reg.is_profile_likely_available(
                prof
            ):
                continue
            ad = reg.get_adapter(n)
            if ad is not None and ad.is_available():
                out[n] = ad
        return out

    effective_catalog = catalog
    runtime_editor_cfg: Dict[str, Any] = {}
    if isinstance(root_config, dict) and isinstance(root_config.get("editor"), dict):
        from photoagent.agent_components import build_editor_runtime_config

        runtime_editor_cfg = build_editor_runtime_config(
            root_config["editor"], root_config, "exec"
        )
        if runtime_editor_cfg.get("editors") is not None:
            effective_catalog = list(runtime_editor_cfg["editors"])

    profiles = [
        p
        for p in effective_catalog
        if isinstance(p, dict)
        and p.get("name") in names
        and p.get("name") not in blocked
        and parse_strict_bool(p.get("enabled", True), default=True)
        and (allow_api_flag or str(p.get("model_type") or "") in local_types)
    ]
    reg = EditorRegistry.from_config(profiles)
    if runtime_editor_cfg:
        for prof in reg.list_all():
            rt_block = runtime_editor_cfg.get(f"{prof.name}_editor")
            if isinstance(rt_block, dict) and rt_block:
                prof.api_config = merge_endpoint_config(prof.api_config or {}, rt_block)
    for n in names:
        if n in blocked:
            continue
        prof = reg.get_profile(n)
        if prof is None:
            continue
        if not allow_api_flag and prof.model_type not in local_types:
            continue
        ad = create_adapter(prof)
        if ad is not None and ad.is_available():
            out[n] = ad
    return out


def holistic_pass(
    image: Image.Image,
    instruction: str,
    catalog: List[Dict[str, Any]],
    evaluator: Any,
    editor_names: List[str],
    *,
    max_workers: int = 4,
    allow_api: Optional[bool] = None,
    editor: Any = None,
    blocked_editors: Tuple[str, ...] = (),
    root_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Image.Image], List[Dict[str, Any]]]:
    """Run ``instruction`` on every eligible available editor in parallel, judge each result
    against ``image`` and return (best faithful result or None, per-editor report)."""
    from photoagent.sub_agents.execution_common import parse_strict_bool

    if not editor_names:
        return None, []
    env_offline = parse_strict_bool(os.getenv("PHOTOAGENT_API_OFFLINE"), default=False)
    explicit_allow = True if allow_api is None else parse_strict_bool(allow_api, default=True)
    if editor is not None and hasattr(editor, "_is_api_allowed"):
        explicit_allow = explicit_allow and bool(editor._is_api_allowed())
    effective_allow_api = bool(explicit_allow) and not env_offline
    adapters = _build_adapters(
        catalog,
        list(editor_names),
        allow_api=effective_allow_api,
        editor=editor,
        blocked_editors=tuple(blocked_editors or ()),
        root_config=root_config,
    )
    names = [n for n in editor_names if n in adapters]
    skipped = [n for n in editor_names if n not in adapters]
    if skipped:
        logger.info("holistic pass: skipping unavailable editors %s", skipped)
    if not names:
        logger.info("holistic pass: none of %s is available", editor_names)
        return None, []

    def _run(name):
        t0 = time.time()
        try:
            out = adapters[name].edit(image, {"description": instruction})
            return name, out, time.time() - t0, ""
        except Exception as e:
            return name, None, time.time() - t0, type(e).__name__

    with ThreadPoolExecutor(max_workers=min(max_workers, len(names))) as ex:
        futures = [ex.submit(contextvars.copy_context().run, _run, n) for n in names]
        results = [fut.result() for fut in futures]

    report, best, best_score = [], None, None
    for name, out, secs, err in results:
        row: Dict[str, Any] = {"editor": name, "seconds": round(secs, 1)}
        if out is None:
            row["error"] = err or "returned_none"
            report.append(row)
            continue
        detail = evaluator.score(out, before_image=image, instruction=instruction)
        verdict = getattr(evaluator, "last_pairwise_verdict", {}) or {}
        row.update(score=round(float(detail["overall_score"]), 4),
                   parse_ok=verdict.get("parse_ok", False),
                   preference=verdict.get("preference"), faithful=verdict.get("faithful"),
                   problems=verdict.get("problems", ""))
        report.append(row)
        if verdict.get("faithful", False) and (verdict.get("preference") or 0) > 0:
            if best_score is None or detail["overall_score"] > best_score:
                best, best_score = (name, out), detail["overall_score"]
    for row in report:
        if "error" in row:
            summary = str(row["error"])
        else:
            pref = row.get("preference")
            pref_s = f"{float(pref):+.2f}" if isinstance(pref, (int, float)) else "n/a"
            summary = (
                f"pref={pref_s} faithful={row.get('faithful')} "
                f"{str(row.get('problems') or '')[:80]}"
            )
        logger.warning("holistic %-26s %s", row["editor"], summary)
    if best is None:
        return None, report
    for row in report:
        row["chosen"] = row["editor"] == best[0]
    return best[1], report
