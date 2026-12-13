"""Resolve effective editor pools for runtime, preflight, and sanity checks.

When ``exec_editors`` / ``simple_editors`` profile lists are present, an optional
``enabled_editors`` whitelist filters which profiles become the effective pool.
Runtime registration, weight preflight, and config sanity must all use the same
resolved list.
"""

from __future__ import annotations

import logging
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple

import yaml

from photoagent.providers import resolve_value
from photoagent.sub_agents.execution_common import (
    ENDPOINT_CRED_KEYS,
    ENDPOINT_URL_KEYS,
    _norm_endpoint_cred,
    _norm_endpoint_url,
    merge_endpoint_config,
    parse_strict_bool,
)

logger = logging.getLogger(__name__)

Phase = Literal["exec", "simple"]


def custom_model_names(raw: Any = "env:PHOTOAGENT_CUSTOM_EDIT_MODELS") -> List[str]:
    """Preserve the relay's exact, case-sensitive model IDs and declaration order."""
    values = raw if isinstance(raw, list) else resolve_value(raw).split(",")
    return list(dict.fromkeys(str(v).strip() for v in values if v and str(v).strip()))


def _norm_url_identity(cfg: Mapping[str, Any], provider: str = "") -> str:
    """Resolve effective hosted-editor URL identity (explicit blank wins; ignores vllm_*)."""
    canon = canonical_editor_model_type(provider)
    primary_fields: Tuple[str, ...] = (
        ("api_base", "base_url") if canon in ("gemini", "nano_banana") else ("base_url", "api_base")
    )
    for k in primary_fields:
        if k in cfg and cfg[k] is not None:
            v = _norm_endpoint_url(cfg[k])
            return v if v else "__blank__"
    return ""


def _norm_cred_identity(cfg: Mapping[str, Any]) -> str:
    """Resolve effective hosted-editor credential identity (explicit blank wins)."""
    for k in ("api_key", "api_key_env"):
        if k in cfg and cfg[k] is not None:
            v = _norm_endpoint_cred(k, cfg[k])
            return v if v else "__blank__"
    return ""


def ambiguous_mcts_shared_editor_names(root_config: Optional[Mapping[str, Any]]) -> set[str]:
    """Return profile names whose shared flat ``{name}_editor`` endpoints are ambiguous
    under active MCTS (exec and simple declare or resolve incompatible adapter families)."""
    if not (isinstance(root_config, Mapping) and simulation_pool_active(dict(root_config))):
        return set()
    cfg_dict = dict(root_config)
    sim_safe = {**cfg_dict, "use_mcts": False}
    exec_profs = {
        name: canonical_editor_model_type(p.get("model_type"))
        for name, p in profiles_by_name_for_phase(cfg_dict, "exec").items()
        if isinstance(p, dict)
    }
    for p in resolve_editor_profiles(sim_safe, "exec"):
        if isinstance(p, dict) and p.get("name"):
            exec_profs[str(p["name"])] = canonical_editor_model_type(p.get("model_type"))
    sim_profs = {
        name: canonical_editor_model_type(p.get("model_type"))
        for name, p in profiles_by_name_for_phase(cfg_dict, "simple").items()
        if isinstance(p, dict)
    }
    for p in resolve_editor_profiles(sim_safe, "simple"):
        if isinstance(p, dict) and p.get("name"):
            sim_profs[str(p["name"])] = canonical_editor_model_type(p.get("model_type"))
    return {
        name
        for name in set(exec_profs) & set(sim_profs)
        if exec_profs[name] and sim_profs[name] and exec_profs[name] != sim_profs[name]
    }


def apply_flat_runtime_strip(
    editor: Mapping[str, Any],
    phase: Phase,
    name: str,
    rt_block: Dict[str, Any],
) -> None:
    """Apply any per-phase flat runtime suppression mask to *rt_block* in place."""
    if not rt_block or not isinstance(editor, Mapping):
        return
    strip_root = editor.get("_flat_rt_strip")
    if not isinstance(strip_root, Mapping):
        return
    ph_map = strip_root.get(phase)
    if not isinstance(ph_map, Mapping):
        return
    keys = ph_map.get(name)
    if isinstance(keys, (list, tuple, set)):
        for k in keys:
            rt_block.pop(k, None)


def apply_flat_runtime_strip_to_config(cfg: Dict[str, Any], phase: Phase) -> None:
    """Apply ``_flat_rt_strip`` for *phase* to all flat ``{name}_editor`` blocks in *cfg*."""
    strip_root = cfg.pop("_flat_rt_strip", None)
    if not isinstance(strip_root, Mapping):
        return
    ph_map = strip_root.get(phase)
    if not isinstance(ph_map, Mapping):
        return
    for name, keys in ph_map.items():
        if not isinstance(keys, (list, tuple, set)):
            continue
        rt_block = cfg.get(f"{name}_editor")
        if isinstance(rt_block, dict):
            for k in keys:
                rt_block.pop(k, None)


def resolve_phase_runtime_block(
    editor: Mapping[str, Any],
    name: str,
    phase: Phase = "exec",
    *,
    root_config: Optional[Mapping[str, Any]] = None,
    extra_runtime_blocks: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build the exact phase-scoped ``{name}_editor`` runtime block using production order:
    apply per-phase flat strip and ambiguous MCTS shared-endpoint strip, then merge nested."""
    if not name:
        return {}
    rt_key = f"{name}_editor"
    flat_raw: Optional[Mapping[str, Any]] = None
    if isinstance(editor.get(rt_key), Mapping):
        flat_raw = editor[rt_key]
    elif isinstance(extra_runtime_blocks, Mapping) and isinstance(
        extra_runtime_blocks.get(rt_key), Mapping
    ):
        flat_raw = extra_runtime_blocks[rt_key]

    flat_rt: Dict[str, Any] = deepcopy(dict(flat_raw)) if flat_raw is not None else {}
    if flat_rt:
        apply_flat_runtime_strip(editor, phase, name, flat_rt)
    if flat_rt and name in ambiguous_mcts_shared_editor_names(root_config):
        for k in ENDPOINT_CRED_KEYS + ENDPOINT_URL_KEYS + ("region",):
            flat_rt.pop(k, None)

    sec_key = "exec_editor" if phase == "exec" else "simple_editor"
    sec = editor.get(sec_key)
    nested_raw: Optional[Mapping[str, Any]] = None
    if isinstance(sec, Mapping) and isinstance(sec.get(rt_key), Mapping):
        nested_raw = sec[rt_key]
    elif isinstance(extra_runtime_blocks, Mapping) and isinstance(
        extra_runtime_blocks.get(f"{sec_key}.{rt_key}"), Mapping
    ):
        nested_raw = extra_runtime_blocks[f"{sec_key}.{rt_key}"]

    if nested_raw is not None:
        return merge_endpoint_config(flat_rt, nested_raw)
    return flat_rt


def _effective_row_api_config(
    row: Mapping[str, Any],
    editor: Mapping[str, Any],
    *,
    phase: Phase = "exec",
    root_config: Optional[Mapping[str, Any]] = None,
    extra_runtime_blocks: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute a profile's exact production ``api_config`` (flat+nested first, then profile)."""
    api_cfg: Dict[str, Any] = dict(row.get("api_config") or {})
    name = str(row.get("name") or "")
    if not name:
        return api_cfg
    combined_rt = resolve_phase_runtime_block(
        editor,
        name,
        phase=phase,
        root_config=root_config,
        extra_runtime_blocks=extra_runtime_blocks,
    )
    if combined_rt:
        api_cfg = merge_endpoint_config(api_cfg, combined_rt)
    return api_cfg


def _effective_exec_rows_by_name(rows: List[Any]) -> Dict[str, Mapping[str, Any]]:
    """Mirror production last-enabled-row-wins resolution while excluding disabled names."""
    disabled: set[str] = set()
    for row in rows:
        if not (isinstance(row, Mapping) and row.get("name")):
            continue
        try:
            if not parse_strict_bool(row.get("enabled", True), default=True):
                disabled.add(str(row["name"]))
        except ValueError:
            disabled.add(str(row["name"]))
    by_name: Dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not (isinstance(row, Mapping) and row.get("name")):
            continue
        name = str(row["name"])
        if name in disabled:
            continue
        by_name[name] = row
    return by_name


def _row_matches_custom_edit(
    row: Mapping[str, Any],
    provider: str,
    settings: Mapping[str, Any],
    editor: Mapping[str, Any],
    *,
    row_api: Optional[Mapping[str, Any]] = None,
    extra_runtime_blocks: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> bool:
    """Return True only when *row* is an enabled profile with the exact normalized identity."""
    if not (isinstance(row, Mapping) and row.get("name")):
        return False
    try:
        if not parse_strict_bool(row.get("enabled", True), default=True):
            return False
    except ValueError:
        return False
    if canonical_editor_model_type(row.get("model_type")) != canonical_editor_model_type(provider):
        return False
    eff_api = (
        row_api
        if row_api is not None
        else _effective_row_api_config(row, editor, extra_runtime_blocks=extra_runtime_blocks)
    )
    if _norm_url_identity(eff_api, provider) != _norm_url_identity(settings, provider):
        return False
    if _norm_cred_identity(eff_api) != _norm_cred_identity(settings):
        return False
    if bool(eff_api.get("use_chat_completions", False)) != bool(
        settings.get("use_chat_completions", False)
    ):
        return False
    if (
        str(eff_api.get("transport") or "").strip().lower()
        != str(settings.get("transport") or "").strip().lower()
    ):
        return False
    if canonical_editor_model_type(provider) == "dashscope_image":
        from photoagent.sub_agents.hosted_image_editors import DashScopeImageEditor

        try:
            if DashScopeImageEditor.resolve_region(
                eff_api.get("region")
            ) != DashScopeImageEditor.resolve_region(settings.get("region")):
                return False
        except ValueError:
            return False
    elif (
        str(eff_api.get("region") or "").strip().lower()
        != str(settings.get("region") or "").strip().lower()
    ):
        return False
    if bool(eff_api.get("require_base_url", False)) != bool(
        settings.get("require_base_url", False)
    ):
        return False
    for extra_k in ("headers", "extra_headers", "extra_body"):
        if (eff_api.get(extra_k) or None) != (settings.get(extra_k) or None):
            return False
    ignored = set(ENDPOINT_URL_KEYS) | set(ENDPOINT_CRED_KEYS) | {
        "provider",
        "model",
        "use_chat_completions",
        "transport",
        "region",
        "require_base_url",
        "headers",
        "extra_headers",
        "extra_body",
    }
    for k, v in settings.items():
        if k not in ignored and eff_api.get(k) != v:
            return False
    return True


def _has_inline_runtime_block(editor: Mapping[str, Any], name: str) -> bool:
    rt_key = f"{name}_editor"
    if isinstance(editor.get(rt_key), Mapping):
        return True
    for sec_key in ("exec_editor", "simple_editor"):
        sec = editor.get(sec_key)
        if isinstance(sec, Mapping) and isinstance(sec.get(rt_key), Mapping):
            return True
    return False


def expand_custom_editors(
    editor: Dict[str, Any],
    *,
    root_config: Optional[Mapping[str, Any]] = None,
    extra_runtime_blocks: Optional[Mapping[str, Mapping[str, Any]]] = None,
    avoid_conflicting_runtime_blocks: bool = True,
) -> None:
    """Expand the execution-only shorthand after merging the catalog and preset."""
    models = custom_model_names(editor.get("custom_models"))
    if not models:
        return
    settings = dict(editor.get("custom_edit") or {})
    provider = settings.pop("provider", "openai_compat")
    canon_provider = canonical_editor_model_type(provider)
    if canon_provider == "openai_image":
        for url_key in ("base_url", "api_base"):
            if settings.get(url_key) and not resolve_value(settings[url_key]):
                # An unresolved custom URL must never send a relay key to the SDK default.
                raise ValueError(
                    f"Set the environment variable named in editor.custom_edit.{url_key}"
                )
    if canon_provider == "dashscope_image" and "region" in settings:
        from photoagent.sub_agents.hosted_image_editors import DashScopeImageEditor

        DashScopeImageEditor.resolve_region(settings.get("region"))
    if not isinstance(editor.get("exec_editors"), list):
        editor["exec_editors"] = []
    rows = editor["exec_editors"]
    enabled = _enabled_names(editor, "exec")
    names = {row["name"] for row in rows if isinstance(row, dict) and row.get("name")}
    eff_root = (
        {**dict(root_config), "editor": editor} if isinstance(root_config, Mapping) else None
    )
    sim_declared_names = set(
        profiles_by_name_for_phase({"use_mcts": False, "editor": editor}, "simple")
    )
    registered: Dict[Any, str] = {}
    for row_name, row in _effective_exec_rows_by_name(rows).items():
        eff_api = _effective_row_api_config(
            row,
            editor,
            phase="exec",
            root_config=eff_root,
            extra_runtime_blocks=extra_runtime_blocks,
        )
        if _row_matches_custom_edit(row, provider, settings, editor, row_api=eff_api):
            eff_model = eff_api.get("model")
            if eff_model is not None:
                registered[eff_model] = row_name
    for model in models:
        name = registered.get(model)
        if not name:
            stem = "custom_" + re.sub(r"[^a-zA-Z0-9_-]+", "_", model)
            name = stem
            suffix = 2
            while True:
                if name not in names:
                    candidate_row = {
                        "name": name,
                        "model_type": provider,
                        "display_name": model,
                        "op_strengths": [
                            "global_edit",
                            "semantic_edit",
                            "style_transfer",
                            "free_form_edit",
                        ],
                        "quality_tier": "high",
                        "allow_in_search": False,
                        "api_config": {**settings, "model": model},
                    }
                    if not avoid_conflicting_runtime_blocks or not _has_inline_runtime_block(
                        editor, name
                    ):
                        break
                    eff_after = _effective_row_api_config(
                        candidate_row,
                        editor,
                        phase="exec",
                        root_config=eff_root,
                        extra_runtime_blocks=None,
                    )
                    exec_ok = (
                        _row_matches_custom_edit(
                            candidate_row, provider, settings, editor, row_api=eff_after
                        )
                        and eff_after.get("model") == model
                    )
                    sim_ok = True
                    if exec_ok and name not in sim_declared_names:
                        eff_sim = _effective_row_api_config(
                            candidate_row,
                            editor,
                            phase="simple",
                            root_config=eff_root,
                            extra_runtime_blocks=None,
                        )
                        sim_ok = (
                            _row_matches_custom_edit(
                                candidate_row, provider, settings, editor, row_api=eff_sim
                            )
                            and eff_sim.get("model") == model
                        )
                    if exec_ok and sim_ok:
                        break
                name = f"{stem}_{suffix}"
                suffix += 1
            names.add(name)
            rows.append(candidate_row)
        if enabled is not None and name not in enabled:
            enabled.append(name)
    if enabled is not None:
        editor["exec_editor"]["enabled_editors"] = enabled


def simulation_pool_active(config: Dict[str, Any]) -> bool:
    """MCTS always requires its independent simulation editor pool."""
    return bool(config.get("use_mcts", False))


def _phase_block(editor: Dict[str, Any], phase: Phase) -> Dict[str, Any]:
    if phase == "exec":
        block = editor.get("exec_editor") or {}
    else:
        block = editor.get("simple_editor") or {}
    return block if isinstance(block, dict) else {}


def _phase_raw_list(editor: Dict[str, Any], phase: Phase) -> Optional[List[Any]]:
    primary_key = "exec_editors" if phase == "exec" else "simple_editors"
    if primary_key in editor and editor.get(primary_key) is not None:
        rows = editor.get(primary_key)
    else:
        rows = editor.get("editors")
    return rows if isinstance(rows, list) else None


def _raw_profile_rows(editor: Dict[str, Any], phase: Phase) -> List[Dict[str, Any]]:
    rows = _phase_raw_list(editor, phase)
    if not rows:
        return []
    out: List[Dict[str, Any]] = []
    for row in rows:
        if (
            isinstance(row, dict)
            and row.get("name")
            and parse_strict_bool(row.get("enabled", True), default=True)
        ):
            out.append(row)
    return out


def _disabled_profile_names(editor: Dict[str, Any], phase: Phase) -> set[str]:
    rows = _phase_raw_list(editor, phase)
    if not rows:
        return set()
    disabled: set[str] = set()
    for row in rows:
        if (
            isinstance(row, dict)
            and row.get("name")
            and not parse_strict_bool(row.get("enabled", True), default=True)
        ):
            disabled.add(str(row["name"]))
    return disabled


def _enabled_names(editor: Dict[str, Any], phase: Phase) -> Optional[List[str]]:
    """Return enabled whitelist, or None when the key is absent (use all profiles)."""
    block = _phase_block(editor, phase)
    if "enabled_editors" not in block:
        return None
    names = block.get("enabled_editors")
    if not isinstance(names, list):
        return []
    return [str(n) for n in names if n]


def _fallback_name(editor: Dict[str, Any], phase: Phase) -> Optional[str]:
    block = _phase_block(editor, phase)
    fb = block.get("fallback_editor") or editor.get("fallback_editor")
    if fb is None:
        return None
    s = str(fb).strip()
    return s or None


def profiles_by_name_for_phase(
    config: Dict[str, Any], phase: Phase
) -> Dict[str, Dict[str, Any]]:
    """Map name → profile for one phase only (no cross-phase overwrite)."""
    editor = config.get("editor") or {}
    if not isinstance(editor, dict):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for row in _raw_profile_rows(editor, phase):
        out[str(row["name"])] = row
    return out


def resolve_editor_profiles(
    config: Dict[str, Any],
    phase: Phase,
) -> List[Dict[str, Any]]:
    """
    Effective profile list for ``phase``.

    - No ``enabled_editors`` key → all profiles in that phase's list.
    - Empty ``enabled_editors`` → empty pool (unless fallback can be added).
    - With whitelist → filter in enabled order; missing profiles warn and skip.
    - Missing simple names may be borrowed from the exec catalog (MCTS sim).
    - ``fallback_editor`` is appended if present in the catalog but not selected.
    - Under ``use_mcts``, unresolved simple enabled names raise ``ValueError``.
    """
    editor = config.get("editor") or {}
    if not isinstance(editor, dict):
        return []

    by_name = profiles_by_name_for_phase(config, phase)
    disabled_in_phase = _disabled_profile_names(editor, phase)
    other_phase: Phase = "exec" if phase == "simple" else "simple"
    other_by_name = profiles_by_name_for_phase(config, other_phase)

    enabled = _enabled_names(editor, phase)
    ordered_names: List[str] = []
    missing: List[str] = []
    if enabled is None:
        ordered_names = [str(r["name"]) for r in _raw_profile_rows(editor, phase)]
    else:
        for name in enabled:
            if name in disabled_in_phase:
                continue
            if name in by_name:
                ordered_names.append(name)
                continue
            # Only the MCTS simulation pool may borrow missing profiles from the
            # authoritative exec catalog; exec catalogs are never repopulated from simple.
            if phase == "simple" and name in other_by_name:
                by_name[name] = deepcopy(other_by_name[name])
                ordered_names.append(name)
                logger.warning(
                    "editor pool [%s]: enabled '%s' 从 %s catalog 借入",
                    phase,
                    name,
                    other_phase,
                )
                continue
            missing.append(name)
            logger.warning(
                "editor pool [%s]: enabled '%s' 无对应 profile，已跳过",
                phase,
                name,
            )

    if (
        missing
        and phase == "simple"
        and simulation_pool_active(config)
    ):
        raise ValueError(
            "use_mcts=true but simple_editor.enabled_editors missing profiles: "
            + ", ".join(missing)
            + " (add to editors_catalog.simple_editors or remove from enabled_editors)"
        )

    fb = _fallback_name(editor, phase)
    if fb and fb in by_name and fb not in ordered_names:
        ordered_names.append(fb)
        logger.warning(
            "editor pool [%s]: fallback '%s' 已自动并入有效池",
            phase,
            fb,
        )
    elif fb and fb not in by_name and enabled is not None:
        logger.warning(
            "editor pool [%s]: fallback '%s' 不在 profile 列表中",
            phase,
            fb,
        )

    return [deepcopy(by_name[n]) for n in ordered_names if n in by_name]


def resolve_editor_names(config: Dict[str, Any], phase: Phase) -> List[str]:
    return [
        str(p["name"])
        for p in resolve_editor_profiles(config, phase)
        if isinstance(p, dict) and p.get("name")
    ]


def attach_resolved_editors(
    config: Dict[str, Any],
    target: Dict[str, Any],
    phase: Phase,
) -> None:
    """Write effective pool into ``target['editors']`` for HybridImageEditor.

    Preserves an explicitly empty resolved pool (``[]``) whenever a catalog or
    ``enabled_editors`` whitelist is configured, so neither Retouch nor
    HybridImageEditor falls back to the raw catalog or legacy defaults.
    """
    lst = resolve_editor_profiles(config, phase)
    editor = config.get("editor") if isinstance(config, dict) else None
    phase_key = "exec_editors" if phase == "exec" else "simple_editors"
    has_catalog_or_pool = isinstance(editor, dict) and (
        isinstance(editor.get(phase_key), list)
        or isinstance(editor.get("editors"), list)
        or _enabled_names(editor, phase) is not None
    )
    if lst or has_catalog_or_pool:
        target["editors"] = lst


def canonical_editor_model_type(raw: Any) -> str:
    """Return canonical editor ``model_type`` name (resolving adapter aliases)."""
    s = str(raw or "").strip().lower()
    if not s:
        return ""
    try:
        from photoagent.sub_agents.editor_registry import _MODEL_TYPE_ALIASES

        return _MODEL_TYPE_ALIASES.get(s, s)
    except Exception:
        return s


def resolve_editor_catalog_path(
    raw: Any,
    *,
    config_path: Optional[str] = None,
    anchor_unresolved: bool = False,
) -> Optional[Path]:
    """Resolve ``editor.catalog`` using production order (config dir, else REPO_ROOT).

    When *anchor_unresolved* is True and neither candidate exists on disk, returns the
    config-directory-anchored path rather than leaving a relative string that could later
    bind to a child directory.
    """
    if raw is None or str(raw).strip() == "":
        return None
    catalog_path = Path(str(raw).strip())
    if not catalog_path.is_absolute():
        base = Path(config_path).resolve().parent if config_path else Path.cwd()
        local_candidate = (base / catalog_path).resolve()
        if local_candidate.is_file():
            return local_candidate
        # Configs outside the repo that `extends:` a preset: fall back to bundled asset root.
        from photoagent.config_loader import REPO_ROOT

        repo_candidate = (Path(REPO_ROOT) / catalog_path).resolve()
        if repo_candidate.is_file():
            return repo_candidate
        return local_candidate if anchor_unresolved else repo_candidate
    return catalog_path


def load_editor_catalog_data(
    raw: Any,
    *,
    config_path: Optional[str] = None,
) -> Tuple[Optional[Path], Dict[str, Any]]:
    """Best-effort load of an external ``editor.catalog`` mapping without raising."""
    catalog_path = resolve_editor_catalog_path(raw, config_path=config_path)
    if catalog_path is None or not catalog_path.is_file():
        return catalog_path, {}
    try:
        with catalog_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except Exception:
        return catalog_path, {}
    return catalog_path, (data if isinstance(data, dict) else {})


def profile_model_types_by_phase(
    mapping: Mapping[str, Any],
    *,
    catalog_data: Optional[Mapping[str, Any]] = None,
    include_custom: bool = True,
) -> Dict[str, Dict[str, str]]:
    """Return effective active ``{phase: {name: canonical_model_type}}`` matching production
    materialization (inline phase list > catalog phase list > inline generic ``editors`` >
    catalog generic ``editors``, enabled rows only, plus ``custom_models`` expansion)."""
    cat = catalog_data if isinstance(catalog_data, Mapping) else {}
    out: Dict[str, Dict[str, str]] = {"exec": {}, "simple": {}}
    phase_rows: Dict[str, List[Mapping[str, Any]]] = {"exec": [], "simple": []}
    for phase, phase_key in (("exec", "exec_editors"), ("simple", "simple_editors")):
        rows: Any = None
        if isinstance(mapping.get(phase_key), list):
            rows = mapping.get(phase_key)
        elif isinstance(cat.get(phase_key), list):
            rows = cat.get(phase_key)
        elif isinstance(mapping.get("editors"), list):
            rows = mapping.get("editors")
        elif isinstance(cat.get("editors"), list):
            rows = cat.get("editors")
        if isinstance(rows, list):
            for row in rows:
                if not (isinstance(row, Mapping) and row.get("name")):
                    continue
                phase_rows[phase].append(row)
                try:
                    is_enabled = parse_strict_bool(row.get("enabled", True), default=True)
                except ValueError:
                    is_enabled = True
                if is_enabled and row.get("model_type"):
                    out[phase][str(row["name"])] = canonical_editor_model_type(row["model_type"])

    if include_custom:
        raw_custom = (
            mapping.get("custom_models")
            if ("custom_models" in mapping and mapping.get("custom_models") is not None)
            else cat.get("custom_models")
        )
        models = custom_model_names(raw_custom)
        if models:
            settings_raw = (
                mapping.get("custom_edit")
                if isinstance(mapping.get("custom_edit"), Mapping)
                else cat.get("custom_edit")
            )
            settings = dict(settings_raw) if isinstance(settings_raw, Mapping) else {}
            raw_provider = str(settings.pop("provider", "openai_compat"))
            provider = canonical_editor_model_type(raw_provider)
            existing_names = {str(r["name"]) for r in phase_rows["exec"] if r.get("name")}
            registered: Dict[Any, str] = {}
            for r_name, r in _effective_exec_rows_by_name(phase_rows["exec"]).items():
                eff_api = _effective_row_api_config(r, mapping)
                if _row_matches_custom_edit(r, raw_provider, settings, mapping, row_api=eff_api):
                    eff_model = eff_api.get("model")
                    if eff_model is not None:
                        registered[eff_model] = r_name
            for model in models:
                name = registered.get(model)
                if not name:
                    stem = "custom_" + re.sub(r"[^a-zA-Z0-9_-]+", "_", model)
                    name = stem
                    suffix = 2
                    while name in existing_names:
                        name = f"{stem}_{suffix}"
                        suffix += 1
                    existing_names.add(name)
                    if provider:
                        out["exec"][name] = provider
    return out


def _is_editor_runtime_block_key(key: Any) -> bool:
    return (
        isinstance(key, str)
        and key.endswith("_editor")
        and key not in ("exec_editor", "simple_editor")
    )


def _sanitize_final_catalog_runtime_block(
    name: str,
    value: Dict[str, Any],
    *,
    cat_types: Dict[str, Dict[str, str]],
    final_mts: Dict[str, Dict[str, set[str]]],
    final_inline_rows: Dict[str, Dict[str, List[Dict[str, Any]]]],
    phases: Tuple[str, ...],
    generated_custom_names: Optional[set[str]] = None,
    borrowed_simple_names: Optional[set[str]] = None,
    inline_phase_replaced: Optional[Mapping[str, bool]] = None,
    is_flat: bool = False,
) -> Optional[Dict[str, Any]]:
    """Validate a deferred catalog ``{name}_editor`` runtime block against the ACTUAL
    final resolved profiles (including custom expansion, MCTS borrowing, and deletions)."""
    endpoint_keys = ENDPOINT_CRED_KEYS + ENDPOINT_URL_KEYS + ("region",)
    strip_endpoints = False
    strip_model = False
    gen_names = generated_custom_names or set()
    borrowed_sim = borrowed_simple_names or set()
    replaced = inline_phase_replaced or {}
    flat_block = is_flat or len(phases) > 1
    for ph in phases:
        if ph == "exec" and name in gen_names:
            return None
        if ph == "simple" and name in borrowed_sim:
            if name in gen_names or (
                not flat_block and (replaced.get("simple") or replaced.get("exec"))
            ):
                return None
        cat_mt = cat_types[ph].get(name, "")
        eff_cat_mt = (
            cat_mt
            if (cat_mt or not (flat_block and ph == "simple" and name in borrowed_sim))
            else cat_types["exec"].get(name, "")
        )
        f_mts = final_mts[ph].get(name, set())
        if f_mts and ((not eff_cat_mt) or any(mt != eff_cat_mt for mt in f_mts)):
            return None
        if flat_block:
            # A flat catalog block whose profile disappeared from the other phase must not
            # silently rebind to an incompatible adapter remaining in *ph*.
            other_ph = "simple" if ph == "exec" else "exec"
            other_cat_mt = cat_types[other_ph].get(name, "")
            if other_cat_mt and not final_mts[other_ph].get(name, set()):
                if any(mt != other_cat_mt for mt in f_mts):
                    return None
        for row in final_inline_rows[ph].get(name, ()):
            row_api = row.get("api_config") if isinstance(row.get("api_config"), dict) else {}
            if any(k in row_api and row_api[k] is not None for k in endpoint_keys):
                strip_endpoints = True
            elif any(k in row_api and row_api[k] is None and k in value for k in endpoint_keys):
                strip_endpoints = True
            if "model" in row_api and (row_api["model"] is not None or "model" in value):
                strip_model = True
    imported = deepcopy(value)
    if strip_endpoints:
        for k in endpoint_keys:
            imported.pop(k, None)
    if strip_model:
        imported.pop("model", None)
    return imported


def _collect_phase_profiles(
    editor: Dict[str, Any],
    inline_phase_replaced: Mapping[str, bool],
    generated_custom_names: set[str],
) -> Tuple[Dict[str, Dict[str, set[str]]], Dict[str, Dict[str, List[Dict[str, Any]]]]]:
    """Compute final declared + resolved phase profiles (including simulation borrowing)."""
    sim_cfg: Dict[str, Any] = {"use_mcts": False, "editor": editor}
    final_mts: Dict[str, Dict[str, set[str]]] = {"exec": {}, "simple": {}}
    final_inline_rows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"exec": {}, "simple": {}}
    for phase in ("exec", "simple"):
        declared = profiles_by_name_for_phase(sim_cfg, phase)
        for name, row in declared.items():
            mt = canonical_editor_model_type(row.get("model_type"))
            if mt:
                final_mts[phase].setdefault(name, set()).add(mt)
            if inline_phase_replaced[phase] or (phase == "exec" and name in generated_custom_names):
                final_inline_rows[phase].setdefault(name, []).append(row)
        try:
            resolved = resolve_editor_profiles(sim_cfg, phase)
        except Exception:
            resolved = []
        for row in resolved:
            if not (isinstance(row, dict) and row.get("name")):
                continue
            name = str(row["name"])
            mt = canonical_editor_model_type(row.get("model_type"))
            if mt:
                final_mts[phase].setdefault(name, set()).add(mt)
            is_borrowed = phase == "simple" and name not in declared
            if is_borrowed:
                row_is_inline = (
                    inline_phase_replaced["exec"] or name in generated_custom_names
                )
            else:
                row_is_inline = inline_phase_replaced[phase] or (
                    phase == "exec" and name in generated_custom_names
                )
            if row_is_inline:
                final_inline_rows[phase].setdefault(name, []).append(row)
    return final_mts, final_inline_rows


def _apply_catalog_data_to_editor(
    editor: Dict[str, Any],
    data: Dict[str, Any],
    *,
    root_config: Optional[Mapping[str, Any]] = None,
    strict_custom: bool = True,
    avoid_conflicting_runtime_blocks: bool = True,
) -> set[str]:
    """Merge catalog *data* into *editor*, expand custom models, and sanitize catalog
    runtime blocks against the final resolved phase identities (including MCTS borrowing)."""
    cat_types = profile_model_types_by_phase(data, include_custom=True)
    inline_top_keys = set(editor.keys())
    inline_has_section = {
        sec: (sec in editor and editor[sec] is not None)
        for sec in ("exec_editor", "simple_editor")
    }
    inline_phase_replaced = {
        "exec": isinstance(editor.get("exec_editors"), list)
        or (
            not isinstance(data.get("exec_editors"), list)
            and isinstance(editor.get("editors"), list)
        ),
        "simple": isinstance(editor.get("simple_editors"), list)
        or (
            not isinstance(data.get("simple_editors"), list)
            and isinstance(editor.get("editors"), list)
        ),
    }

    # Phase A: apply non-runtime catalog defaults first, deferring all *_editor runtime blocks.
    deferred_top_rt: Dict[str, Dict[str, Any]] = {}
    deferred_sec_rt: Dict[str, Dict[str, Dict[str, Any]]] = {
        "exec_editor": {},
        "simple_editor": {},
    }
    for key, value in data.items():
        if key == "catalog":
            continue
        if _is_editor_runtime_block_key(key):
            if key in inline_top_keys or value is None:
                continue
            if isinstance(value, dict):
                deferred_top_rt[key] = value
            else:
                editor[key] = deepcopy(value)
            continue
        if key in ("exec_editor", "simple_editor") and isinstance(value, dict):
            if inline_has_section[key]:
                continue
            sec_copy: Dict[str, Any] = {}
            for sub_k, sub_v in value.items():
                if _is_editor_runtime_block_key(sub_k) and isinstance(sub_v, dict):
                    deferred_sec_rt[key][sub_k] = sub_v
                else:
                    sec_copy[sub_k] = deepcopy(sub_v)
            editor[key] = sec_copy
            continue
        if key in editor and editor[key] is not None:
            continue
        if value is not None:
            editor[key] = deepcopy(value)

    # Phase B1: sanitize deferred catalog runtime blocks for already-existing exec profiles BEFORE
    # custom-model deduplication so stripped/withheld catalog blocks never spoof a match.
    endpoint_dest_keys = ENDPOINT_CRED_KEYS + ENDPOINT_URL_KEYS + ("region",)
    pre_mts, pre_inline_rows = _collect_phase_profiles(editor, inline_phase_replaced, set())
    sanitized_exec_rt: Dict[str, Mapping[str, Any]] = {}
    for key, value in deferred_top_rt.items():
        name = key[: -len("_editor")]
        sanitized = _sanitize_final_catalog_runtime_block(
            name,
            value,
            cat_types=cat_types,
            final_mts=pre_mts,
            final_inline_rows=pre_inline_rows,
            phases=("exec",),
            inline_phase_replaced=inline_phase_replaced,
            is_flat=True,
        )
        cat_ex = cat_types["exec"].get(name, "")
        cat_sm = cat_types["simple"].get(name, "")
        if sanitized is not None and cat_ex and cat_sm and cat_ex != cat_sm:
            pre_sim = _sanitize_final_catalog_runtime_block(
                name,
                value,
                cat_types=cat_types,
                final_mts=pre_mts,
                final_inline_rows=pre_inline_rows,
                phases=("simple",),
                inline_phase_replaced=inline_phase_replaced,
                is_flat=True,
            )
            if pre_sim != sanitized:
                for ek in endpoint_dest_keys:
                    sanitized.pop(ek, None)
        if sanitized is not None:
            sanitized_exec_rt[key] = sanitized
    for sub_k, sub_v in deferred_sec_rt["exec_editor"].items():
        sub_name = sub_k[: -len("_editor")]
        sanitized = _sanitize_final_catalog_runtime_block(
            sub_name,
            sub_v,
            cat_types=cat_types,
            final_mts=pre_mts,
            final_inline_rows=pre_inline_rows,
            phases=("exec",),
            inline_phase_replaced=inline_phase_replaced,
        )
        if sanitized is not None:
            sanitized_exec_rt[f"exec_editor.{sub_k}"] = sanitized

    # Phase B2: run production custom-model expansion against sanitized effective identities.
    pre_custom_exec_names = {
        str(r["name"])
        for r in (editor.get("exec_editors") or [])
        if isinstance(r, dict) and r.get("name")
    }
    if strict_custom:
        expand_custom_editors(
            editor,
            root_config=root_config,
            extra_runtime_blocks=sanitized_exec_rt,
            avoid_conflicting_runtime_blocks=avoid_conflicting_runtime_blocks,
        )
    else:
        try:
            expand_custom_editors(
                editor,
                root_config=root_config,
                extra_runtime_blocks=sanitized_exec_rt,
                avoid_conflicting_runtime_blocks=avoid_conflicting_runtime_blocks,
            )
        except Exception:
            pass
    generated_custom_names = {
        str(r["name"])
        for r in (editor.get("exec_editors") or [])
        if isinstance(r, dict) and r.get("name") and str(r["name"]) not in pre_custom_exec_names
    }

    # Phase C: compute actual final declared + resolved profiles per phase (including borrowing).
    final_mts, final_inline_rows = _collect_phase_profiles(
        editor, inline_phase_replaced, generated_custom_names
    )

    # Phase D: import only catalog runtime blocks verified compatible with final resolved phases.
    sim_cfg_d: Dict[str, Any] = {"use_mcts": False, "editor": editor}
    declared_sim_d = set(profiles_by_name_for_phase(sim_cfg_d, "simple"))
    try:
        resolved_sim_d = {
            str(r["name"])
            for r in resolve_editor_profiles(sim_cfg_d, "simple")
            if isinstance(r, dict) and r.get("name")
        }
    except Exception:
        resolved_sim_d = set()
    borrowed_sim_d = resolved_sim_d - declared_sim_d

    endpoint_dest_keys = ENDPOINT_CRED_KEYS + ENDPOINT_URL_KEYS + ("region",)
    for key, value in deferred_top_rt.items():
        name = key[: -len("_editor")]
        exec_san = _sanitize_final_catalog_runtime_block(
            name,
            value,
            cat_types=cat_types,
            final_mts=final_mts,
            final_inline_rows=final_inline_rows,
            phases=("exec",),
            generated_custom_names=generated_custom_names,
            borrowed_simple_names=borrowed_sim_d,
            inline_phase_replaced=inline_phase_replaced,
            is_flat=True,
        )
        sim_san = _sanitize_final_catalog_runtime_block(
            name,
            value,
            cat_types=cat_types,
            final_mts=final_mts,
            final_inline_rows=final_inline_rows,
            phases=("simple",),
            generated_custom_names=generated_custom_names,
            borrowed_simple_names=borrowed_sim_d,
            inline_phase_replaced=inline_phase_replaced,
            is_flat=True,
        )
        # If the catalog itself declared incompatible adapter families across exec and
        # simple under this shared flat name and either phase diverged, never carry
        # shared endpoint/credential fields into the other provider.
        cat_ex = cat_types["exec"].get(name, "")
        cat_sm = cat_types["simple"].get(name, "")
        if cat_ex and cat_sm and cat_ex != cat_sm and exec_san != sim_san:
            for san in (exec_san, sim_san):
                if isinstance(san, dict):
                    for ek in endpoint_dest_keys:
                        san.pop(ek, None)
        if exec_san == sim_san:
            if exec_san is not None:
                editor[key] = exec_san
            continue

        # Keep the block at FLAT precedence (never promoting into exec_editor/simple_editor)
        # and attach a per-phase suppression mask for keys excluded from one phase.
        exec_active = bool(final_mts["exec"].get(name))
        sim_active = bool(final_mts["simple"].get(name))
        union_block: Dict[str, Any] = {}
        for vk, vv in value.items():
            in_ex = exec_active and isinstance(exec_san, dict) and vk in exec_san
            in_sm = sim_active and isinstance(sim_san, dict) and vk in sim_san
            if in_ex or in_sm:
                union_block[vk] = deepcopy(vv)
        if not union_block:
            continue
        editor[key] = union_block
        for ph, ph_san, ph_active in (
            ("exec", exec_san, exec_active),
            ("simple", sim_san, sim_active),
        ):
            if not ph_active:
                continue
            suppressed = [
                vk for vk in union_block if not isinstance(ph_san, dict) or vk not in ph_san
            ]
            if suppressed:
                strip_root = editor.setdefault("_flat_rt_strip", {})
                if isinstance(strip_root, dict):
                    ph_map = strip_root.setdefault(ph, {})
                    if isinstance(ph_map, dict):
                        existing = set(ph_map.get(name) or ())
                        existing.update(suppressed)
                        ph_map[name] = sorted(existing)

    for sec_key, ph in (("exec_editor", "exec"), ("simple_editor", "simple")):
        if not deferred_sec_rt[sec_key] or not isinstance(editor.get(sec_key), dict):
            continue
        for sub_k, sub_v in deferred_sec_rt[sec_key].items():
            sub_name = sub_k[: -len("_editor")]
            sanitized = _sanitize_final_catalog_runtime_block(
                sub_name,
                sub_v,
                cat_types=cat_types,
                final_mts=final_mts,
                final_inline_rows=final_inline_rows,
                phases=(ph,),
                generated_custom_names=generated_custom_names,
                borrowed_simple_names=borrowed_sim_d,
                inline_phase_replaced=inline_phase_replaced,
            )
            if sanitized is not None:
                editor[sec_key][sub_k] = sanitized
    return generated_custom_names


def materialize_editor_preview(
    editor: Mapping[str, Any],
    *,
    root_config: Optional[Mapping[str, Any]] = None,
) -> Tuple[
    Dict[str, Dict[str, str]],
    Dict[str, Dict[str, Any]],
    set[str],
    Dict[str, Dict[str, Dict[str, Any]]],
    Dict[str, bool],
]:
    """Materialize an isolated copy of *editor* through the exact production catalog merge,
    ``expand_custom_editors()``, and pool resolver (including simulation borrowing), returning
    ``(model_types_by_phase, generated_custom_rows, borrowed_simple_names, eff_rows_by_phase,
    uses_generic_by_phase)``."""
    sim_ed = deepcopy(dict(editor))
    raw_cat = sim_ed.get("catalog")
    generated_names: set[str] = set()
    if raw_cat is not None and str(raw_cat).strip() != "":
        cat_path, cat_data = load_editor_catalog_data(raw_cat)
        if cat_path is not None and cat_path.is_file() and isinstance(cat_data, dict):
            generated_names = _apply_catalog_data_to_editor(
                sim_ed,
                cat_data,
                root_config=root_config,
                strict_custom=False,
                avoid_conflicting_runtime_blocks=False,
            )
        else:
            pre_names = {
                str(r["name"])
                for r in (sim_ed.get("exec_editors") or [])
                if isinstance(r, dict) and r.get("name")
            }
            try:
                expand_custom_editors(
                    sim_ed,
                    root_config=root_config,
                    avoid_conflicting_runtime_blocks=False,
                )
            except Exception:
                pass
            generated_names = {
                str(r["name"])
                for r in (sim_ed.get("exec_editors") or [])
                if isinstance(r, dict) and r.get("name") and str(r["name"]) not in pre_names
            }
    else:
        pre_names = {
            str(r["name"])
            for r in (sim_ed.get("exec_editors") or [])
            if isinstance(r, dict) and r.get("name")
        }
        try:
            expand_custom_editors(
                sim_ed,
                root_config=root_config,
                avoid_conflicting_runtime_blocks=False,
            )
        except Exception:
            pass
        generated_names = {
            str(r["name"])
            for r in (sim_ed.get("exec_editors") or [])
            if isinstance(r, dict) and r.get("name") and str(r["name"]) not in pre_names
        }

    generated_rows: Dict[str, Dict[str, Any]] = {}
    for row in sim_ed.get("exec_editors") or []:
        if isinstance(row, dict) and row.get("name") and str(row["name"]) in generated_names:
            generated_rows[str(row["name"])] = row

    out: Dict[str, Dict[str, str]] = {"exec": {}, "simple": {}}
    eff_rows: Dict[str, Dict[str, Dict[str, Any]]] = {"exec": {}, "simple": {}}
    sim_cfg: Dict[str, Any] = {"use_mcts": False, "editor": sim_ed}
    declared_simple = set(profiles_by_name_for_phase(sim_cfg, "simple"))
    borrowed_simple: set[str] = set()
    for phase in ("exec", "simple"):
        for name, row in profiles_by_name_for_phase(sim_cfg, phase).items():
            eff_rows[phase][name] = row
            mt = canonical_editor_model_type(row.get("model_type"))
            if mt:
                out[phase][name] = mt
        try:
            resolved = resolve_editor_profiles(sim_cfg, phase)
        except Exception:
            resolved = []
        for row in resolved:
            if isinstance(row, dict) and row.get("name"):
                r_name = str(row["name"])
                eff_rows[phase][r_name] = row
                if row.get("model_type"):
                    mt = canonical_editor_model_type(row["model_type"])
                    if mt:
                        out[phase][r_name] = mt
                if phase == "simple" and r_name not in declared_simple:
                    borrowed_simple.add(r_name)
    uses_generic: Dict[str, bool] = {
        "exec": not ("exec_editors" in sim_ed and sim_ed.get("exec_editors") is not None),
        "simple": not ("simple_editors" in sim_ed and sim_ed.get("simple_editors") is not None),
    }
    return out, generated_rows, borrowed_simple, eff_rows, uses_generic


def effective_editor_model_types_by_phase(
    editor: Mapping[str, Any],
    *,
    root_config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, str]]:
    """Return effective ``{'exec': {name: canonical_mt}, 'simple': {name: canonical_mt}}``."""
    out, _, _, _, _ = materialize_editor_preview(editor, root_config=root_config)
    return out


def merge_editor_catalog_into_config(
    cfg: Dict[str, Any],
    *,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    If ``editor.catalog`` points to a YAML file, merge its editor mappings
    into ``cfg['editor']``.

    This includes profile lists and editor-specific runtime blocks such as
    ``icedit_editor`` / ``bagel_editor`` / ``layered_editor``. Inline keys in
    the main config take precedence (not overwritten). Catalog runtime blocks
    whose adapter identity conflicts with an inline replacement profile—or that
    would clobber explicit inline profile credentials/URLs—are withheld.
    Paths are resolved relative to the main config file directory.
    """
    editor = cfg.get("editor")
    if not isinstance(editor, dict):
        return cfg
    raw = editor.get("catalog")
    if raw is None or str(raw).strip() == "":
        expand_custom_editors(editor, root_config=cfg)
        return cfg
    catalog_path = resolve_editor_catalog_path(raw, config_path=config_path)
    if catalog_path is None or not catalog_path.is_file():
        raise FileNotFoundError(
            f"editor.catalog not found: {catalog_path} (config: {config_path or 'N/A'})"
        )
    with catalog_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"editor.catalog root must be a mapping: {catalog_path}")

    _apply_catalog_data_to_editor(editor, data, root_config=cfg, strict_custom=True)
    editor["catalog"] = str(catalog_path)
    logger.info(
        "已加载 editor.catalog=%s (simple=%s, exec=%s)",
        catalog_path,
        len(editor.get("simple_editors") or [])
        if isinstance(editor.get("simple_editors"), list)
        else 0,
        len(editor.get("exec_editors") or [])
        if isinstance(editor.get("exec_editors"), list)
        else 0,
    )
    return cfg
