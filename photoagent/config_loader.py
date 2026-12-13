"""Config loading: presets, ``extends:`` inheritance, relative paths, device plan."""

from __future__ import annotations

import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def _is_hf_repo_id(path_str: str) -> bool:
    """Recognize a Hub namespace/model pair without probing the network."""
    part = r"[A-Za-z0-9][A-Za-z0-9._-]*"
    return bool(path_str and ".." not in path_str and re.fullmatch(f"{part}/{part}", path_str))


def _path_root(cfg: Dict[str, Any], base_dir: str) -> str:
    paths = cfg.get("paths") or {}
    if not isinstance(paths, dict):
        return base_dir
    prefix = paths.get("prefix") or paths.get("root")
    if not prefix:
        return base_dir
    if os.path.isabs(prefix):
        return os.path.normpath(prefix)
    return os.path.normpath(os.path.join(base_dir, prefix))


def _join_under_root(root: str, p: str) -> str:
    return os.path.normpath(os.path.join(root, p))


def state_dir() -> str:
    """Directory for PhotoAgent's runtime state (memory files, edit caches)."""
    root = os.environ.get("PHOTOAGENT_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "photoagent",
    )
    return os.path.abspath(os.path.expanduser(root))


def path_has_symlink_component(path: str, *, under_root: Optional[str] = None) -> bool:
    """Return True if *path* itself or any component under *under_root* is a symlink."""
    if not path:
        return False
    p = os.path.abspath(path)
    if os.path.islink(p):
        return True
    if under_root is not None:
        root_abs = os.path.abspath(under_root)
        try:
            rel = os.path.relpath(p, root_abs)
        except ValueError:
            rel = ""
        rel_parts = Path(rel).parts if rel else ()
        if rel_parts and rel_parts != (".",) and rel_parts[0] != "..":
            cur = root_abs
            for part in rel_parts:
                cur = os.path.join(cur, part)
                if os.path.islink(cur):
                    return True
    return False


def _resolve_state_path(
    raw: Any,
    state_root: str,
    *,
    field_name: str,
) -> Optional[str]:
    """Resolve a runtime state path; relative paths must stay inside *state_root*.

    Preserves lexical path identity so in-root symlinks remain detectable by callers
    (e.g. ``memory clear`` / ``memory status``) rather than silently redirecting to targets.
    """
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, str):
        raise ValueError(f"{field_name} must be a path string or null, got {type(raw).__name__}")
    val = raw.strip()
    if not val:
        raise ValueError(f"{field_name} must not be blank")
    if "://" in val:
        raise ValueError(f"{field_name} must be a local filesystem path, not a URI: {raw!r}")
    if ".." in Path(val).parts:
        raise ValueError(f"{field_name} must not contain '..' path segments: {raw!r}")
    if os.path.isabs(val):
        return os.path.normpath(val)
    rel = val
    while rel.startswith("./"):
        rel = rel[2:]
    root_abs = os.path.abspath(state_root)
    lexical = os.path.normpath(os.path.join(root_abs, rel))
    real_root = os.path.realpath(root_abs)
    real_candidate = os.path.realpath(lexical)
    try:
        inside_lex = os.path.commonpath([root_abs, lexical]) == root_abs
        inside_real = os.path.commonpath([real_root, real_candidate]) == real_root
    except ValueError:
        inside_lex = False
        inside_real = False
    if not (inside_lex and inside_real):
        raise ValueError(
            f"Relative {field_name}={raw!r} resolves outside state directory {state_root!r}"
        )
    return lexical


def _resolve_relative_paths(cfg: Dict[str, Any], base_dir: str) -> None:
    root = _path_root(cfg, base_dir)
    editor = cfg.get("editor")
    if isinstance(editor, dict):
        for subkey in (
            "step1x_editor",
            "icedit_editor",
            "bagel_editor",
            "lumina_editor",
            "rotation_editor",
            "crop_editor",
        ):
            sub = editor.get(subkey)
            if not isinstance(sub, dict):
                continue
            v = sub.get("server_info_path")
            if isinstance(v, str) and v.strip() and not os.path.isabs(v) and "://" not in v:
                sub["server_info_path"] = _join_under_root(root, v.strip())
            repo = sub.get("bagel_repo")
            if isinstance(repo, str) and repo.strip() and not os.path.isabs(repo):
                sub["bagel_repo"] = _join_under_root(root, repo.strip())
    ev = cfg.get("evaluator")
    if isinstance(ev, dict):
        ugc = ev.get("ugc")
        if isinstance(ugc, dict):
            v = ugc.get("model_path")
            if (
                isinstance(v, str)
                and v.strip()
                and not os.path.isabs(v)
                and "://" not in v
                and v.count("/") >= 2
            ):
                ugc["model_path"] = _join_under_root(root, v.strip())
    # Runtime state (memory, caches) lives outside the repo: $PHOTOAGENT_HOME or ~/.cache/photoagent
    state_root = state_dir()
    orch = cfg.get("orchestration")
    if isinstance(orch, dict):
        if "cache_dir" in orch and orch.get("cache_dir") is not None:
            orch["cache_dir"] = _resolve_state_path(
                orch.get("cache_dir"), state_root, field_name="orchestration.cache_dir"
            )
        if "dpo_log_path" in orch:
            orch["dpo_log_path"] = _resolve_state_path(
                orch.get("dpo_log_path"),
                state_root,
                field_name="orchestration.dpo_log_path",
            )
    mem = cfg.get("memory")
    if isinstance(mem, dict):
        for section, key in (
            ("task", "strategy_path"),
            ("episodic", "path"),
            ("editor", "path"),
            ("model_performance", "path"),
            ("archetype", "path"),
        ):
            block = mem.get(section)
            if isinstance(block, dict) and key in block and block.get(key) is not None:
                block[key] = _resolve_state_path(
                    block.get(key),
                    state_root,
                    field_name=f"memory.{section}.{key}",
                )


def _find_asset_root() -> str:
    """Locate bundled YAML configs in either a source checkout or an installed wheel."""
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(pkg_dir)
    if os.path.isfile(os.path.join(repo_root, "multimodal_config.yaml")) and os.path.isdir(
        os.path.join(repo_root, "config")
    ):
        return repo_root
    bundled = os.path.join(pkg_dir, "_pkg_data")
    if os.path.isfile(os.path.join(bundled, "multimodal_config.yaml")) and os.path.isdir(
        os.path.join(bundled, "config")
    ):
        return bundled
    return repo_root


REPO_ROOT = _find_asset_root()

# Short names accepted by ``--config`` / ``PhotoAgentService(config_path=...)``.
CONFIG_PRESETS = {
    "api": "config/presets/api.yaml",        # default: hosted APIs only, CPU is enough
    "retouch": "config/presets/retouch.yaml",
    "paper": "config/presets/paper.yaml",    # reproduce arXiv:2602.22809 (local GPUs)
    "full": "multimodal_config.yaml",        # every local + API tool (multi-GPU)
}
DEFAULT_PRESET = "api"


def resolve_config_path(name_or_path: Optional[str] = None) -> str:
    """Map a preset name (api / retouch / paper / full) or a file path to an absolute path."""
    key = (name_or_path or os.environ.get("PHOTOAGENT_CONFIG") or DEFAULT_PRESET).strip()
    if key in CONFIG_PRESETS:
        return os.path.join(REPO_ROOT, CONFIG_PRESETS[key])
    if os.path.exists(key):
        return os.path.abspath(key)
    raise FileNotFoundError(
        f"Config {key!r} not found. Use a preset ({', '.join(CONFIG_PRESETS)}) or a YAML path."
    )


class _MaterializedConfig(dict):
    """Plain ``dict`` subclass carrying the pre-materialization raw config snapshot as
    non-key metadata so Python ``config_overrides`` replay through the exact same pipeline
    as YAML ``extends:`` inheritance (catalog loading, custom-model expansion, and presets).

    Note: ``yaml.safe_dump()`` serializes the materialized mapping only (without private
    replay metadata); use ``read_config_with_extends()`` for declarative source configs."""

    def __init__(
        self,
        *args: Any,
        _raw_config: Optional[Dict[str, Any]] = None,
        _base_dir: Optional[str] = None,
        _config_path: Optional[str] = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self._raw_config = _raw_config
        self._base_dir = _base_dir
        self._config_path = _config_path

    def copy(self) -> "_MaterializedConfig":
        return _MaterializedConfig(
            super().copy(),
            _raw_config=(
                deepcopy(self._raw_config) if self._raw_config is not None else None
            ),
            _base_dir=self._base_dir,
            _config_path=self._config_path,
        )

    def __deepcopy__(self, memo: Dict[int, Any]) -> "_MaterializedConfig":
        copied = _MaterializedConfig(
            {k: deepcopy(v, memo) for k, v in self.items()},
            _raw_config=(
                deepcopy(self._raw_config, memo) if self._raw_config is not None else None
            ),
            _base_dir=self._base_dir,
            _config_path=self._config_path,
        )
        memo[id(self)] = copied
        return copied


yaml.SafeDumper.add_representer(
    _MaterializedConfig,
    lambda dumper, data: dumper.represent_dict(dict(data)),
)


def _editor_model_types_by_phase(editor: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Return effective active ``{phase: {name: canonical_model_type}}`` using the exact
    production catalog merge, ``expand_custom_editors()``, and pool/borrowing resolver."""
    from photoagent.sub_agents.editor_pools import effective_editor_model_types_by_phase

    return effective_editor_model_types_by_phase(editor)


def _norm_catalog_ref(raw: Any) -> str:
    if raw is None or str(raw).strip() == "":
        return ""
    from photoagent.sub_agents.editor_pools import resolve_editor_catalog_path

    p = resolve_editor_catalog_path(raw)
    return str(p) if p is not None else str(raw).strip()


def _iter_editor_runtime_blocks(
    out: Dict[str, Any], overlay: Dict[str, Any]
):
    """Yield ``(rt_base, rt_ov, profile_name, phases)`` for top-level and phase-nested blocks."""
    for rt_key, rt_base in out.items():
        if (
            isinstance(rt_key, str)
            and rt_key.endswith("_editor")
            and rt_key not in ("exec_editor", "simple_editor")
            and isinstance(rt_base, dict)
        ):
            name = rt_key[: -len("_editor")]
            rt_ov = overlay.get(rt_key) if isinstance(overlay.get(rt_key), dict) else {}
            yield rt_base, rt_ov, name, ("exec", "simple")
    for phase, sec_key in (("exec", "exec_editor"), ("simple", "simple_editor")):
        sec_base = out.get(sec_key)
        if not isinstance(sec_base, dict):
            continue
        sec_ov = overlay.get(sec_key) if isinstance(overlay.get(sec_key), dict) else {}
        for rt_key, rt_base in sec_base.items():
            if (
                isinstance(rt_key, str)
                and rt_key.endswith("_editor")
                and rt_key not in ("exec_editor", "simple_editor")
                and isinstance(rt_base, dict)
            ):
                name = rt_key[: -len("_editor")]
                rt_ov = sec_ov.get(rt_key) if isinstance(sec_ov.get(rt_key), dict) else {}
                yield rt_base, rt_ov, name, (phase,)


def _plain_merge_dict(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive merge for provenance preview matching endpoint-conflict stripping."""
    from photoagent.sub_agents.execution_common import strip_conflicting_endpoint_fields

    merged = deepcopy(base)
    strip_conflicting_endpoint_fields(merged, overlay)
    for k, v in overlay.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _plain_merge_dict(merged[k], v)
        else:
            merged[k] = deepcopy(v)
    return merged


def _clear_flat_strip_for_overlay(
    editor_dict: Dict[str, Any],
    overlay: Dict[str, Any],
    endpoint_cred_keys: tuple[str, ...],
    endpoint_url_keys: tuple[str, ...],
) -> None:
    """Release prior per-phase flat runtime masks for keys explicitly supplied in *overlay*."""
    strip_root = editor_dict.get("_flat_rt_strip")
    if not isinstance(strip_root, dict):
        return
    for rt_key, rt_val in overlay.items():
        if not (
            isinstance(rt_key, str)
            and rt_key.endswith("_editor")
            and rt_key not in ("exec_editor", "simple_editor")
        ):
            continue
        name = rt_key[: -len("_editor")]
        if not isinstance(rt_val, dict):
            for ph in ("exec", "simple"):
                ph_map = strip_root.get(ph)
                if isinstance(ph_map, dict):
                    ph_map.pop(name, None)
            continue
        ov_keys = set(rt_val.keys())
        if any(uk in ov_keys for uk in endpoint_url_keys):
            ov_keys.update(endpoint_url_keys)
        if any(ck in ov_keys for ck in endpoint_cred_keys):
            ov_keys.update(endpoint_cred_keys)
        for ph in ("exec", "simple"):
            ph_map = strip_root.get(ph)
            if isinstance(ph_map, dict) and isinstance(ph_map.get(name), list):
                rem = [sk for sk in ph_map[name] if sk not in ov_keys]
                if rem:
                    ph_map[name] = rem
                else:
                    ph_map.pop(name, None)
    for ph in ("exec", "simple"):
        ph_map = strip_root.get(ph)
        if isinstance(ph_map, dict) and not ph_map:
            strip_root.pop(ph, None)
    if not strip_root:
        editor_dict.pop("_flat_rt_strip", None)


def _strip_stale_editor_runtime_blocks(
    out: Dict[str, Any],
    overlay: Dict[str, Any],
    *,
    old_use_mcts: bool = False,
    new_use_mcts: bool = False,
    force_check: bool = False,
) -> None:
    """Drop inherited ``{name}_editor`` credentials/URLs (top-level and phase-nested)
    whenever the effective active adapter changes (including catalog fallback, generic
    fallback, custom-model expansion, and MCTS simulation borrowing), prior provenance
    cannot be established safely, or an inline/generated replacement supplies endpoints."""
    from photoagent.sub_agents.editor_pools import (
        load_editor_catalog_data,
        materialize_editor_preview,
        profile_model_types_by_phase,
    )
    from photoagent.sub_agents.execution_common import (
        ENDPOINT_CRED_KEYS,
        ENDPOINT_URL_KEYS,
    )

    trigger_keys = (
        "exec_editors",
        "simple_editors",
        "editors",
        "catalog",
        "custom_models",
        "custom_edit",
        "exec_editor",
        "simple_editor",
    )
    has_rt_override = any(isinstance(k, str) and k.endswith("_editor") for k in overlay)
    if not force_check and not has_rt_override and not any(k in overlay for k in trigger_keys):
        return

    _clear_flat_strip_for_overlay(out, overlay, ENDPOINT_CRED_KEYS, ENDPOINT_URL_KEYS)

    rt_entries = list(_iter_editor_runtime_blocks(out, overlay))
    if not rt_entries:
        return

    catalog_changed = (
        "catalog" in overlay
        and _norm_catalog_ref(overlay.get("catalog")) != _norm_catalog_ref(out.get("catalog"))
    )

    old_root = {"use_mcts": bool(old_use_mcts), "editor": out}
    preview = _plain_merge_dict(out, overlay)
    if "_flat_rt_strip" in out and "_flat_rt_strip" in overlay:
        preview["_flat_rt_strip"] = deepcopy(out["_flat_rt_strip"])
    new_root = {"use_mcts": bool(new_use_mcts), "editor": preview}
    old_by_phase, old_generated_custom, old_borrowed_simple, old_rows, _ = (
        materialize_editor_preview(out, root_config=old_root)
    )
    (
        new_by_phase,
        new_generated_custom,
        new_borrowed_simple,
        new_rows,
        new_uses_generic,
    ) = materialize_editor_preview(preview, root_config=new_root)

    eff_cat_data: Dict[str, Any] = {}
    eff_cat_ref = preview.get("catalog")
    if eff_cat_ref is not None and str(eff_cat_ref).strip() != "":
        _, loaded_cat = load_editor_catalog_data(eff_cat_ref)
        if isinstance(loaded_cat, dict):
            eff_cat_data = loaded_cat

    new_cat_loaded = True
    if catalog_changed and overlay.get("catalog"):
        cat_mts = profile_model_types_by_phase(eff_cat_data, include_custom=False)
        new_cat_loaded = bool(cat_mts["exec"]) or bool(cat_mts["simple"])

    phase_list_touched = {
        "exec": (
            ("exec_editors" in overlay and overlay.get("exec_editors") is not None)
            or (new_uses_generic["exec"] and "editors" in overlay)
        ),
        "simple": (
            ("simple_editors" in overlay and overlay.get("simple_editors") is not None)
            or (new_uses_generic["simple"] and "editors" in overlay)
        ),
    }

    endpoint_dest_keys = ENDPOINT_CRED_KEYS + ENDPOINT_URL_KEYS + ("region",)
    for rt_base, rt_ov, name, phases in rt_entries:
        is_flat = len(phases) > 1
        strip_ep_by_ph = {ph: False for ph in phases}
        strip_model_by_ph = {ph: False for ph in phases}
        for ph in phases:
            old_mt = old_by_phase[ph].get(name, "")
            eff_old_mt = (
                old_mt
                if (old_mt or not (is_flat and ph == "simple" and name in new_borrowed_simple))
                else old_by_phase["exec"].get(name, "")
            )
            new_mt = new_by_phase[ph].get(name, "")
            if new_mt and ((not eff_old_mt) or (new_mt != eff_old_mt)):
                strip_ep_by_ph[ph] = True
                strip_model_by_ph[ph] = True
            elif old_mt and not new_mt and is_flat:
                # A flat shared runtime block whose profile disappeared from one phase must not
                # silently rebind to an incompatible adapter remaining in the other phase.
                for other_ph in phases:
                    if other_ph != ph:
                        other_new = new_by_phase[other_ph].get(name, "")
                        if other_new and other_new != old_mt:
                            strip_ep_by_ph[other_ph] = True
                            strip_model_by_ph[other_ph] = True
            elif catalog_changed and overlay.get("catalog") and not new_cat_loaded:
                strip_ep_by_ph[ph] = True
                strip_model_by_ph[ph] = True
            elif ph == "exec" and name in new_generated_custom:
                # A newly generated custom profile (or one whose custom_edit/exec_editors changed)
                # must never inherit stale runtime credentials/endpoints/model.
                if (
                    name not in old_generated_custom
                    or "custom_models" in overlay
                    or "custom_edit" in overlay
                    or "exec_editors" in overlay
                    or phase_list_touched["exec"]
                    or catalog_changed
                ):
                    strip_ep_by_ph[ph] = True
                    strip_model_by_ph[ph] = True
            elif ph == "simple" and name in new_borrowed_simple:
                # A simulation-phase nested runtime block must never clobber a profile that
                # transitioned from simple_editors to borrowing from exec_editors, or that is
                # backed by a newly generated/updated custom profile. Do NOT strip an unchanged
                # shared flat execution block on an MCTS-only toggle or inactive sim edit.
                newly_borrowed = name not in old_borrowed_simple
                gen_changed = name in new_generated_custom and (
                    name not in old_generated_custom
                    or "custom_models" in overlay
                    or "custom_edit" in overlay
                    or "exec_editors" in overlay
                    or "simple_editors" in overlay
                    or phase_list_touched["exec"]
                    or phase_list_touched["simple"]
                    or catalog_changed
                )
                if (not is_flat and (newly_borrowed or gen_changed)) or (is_flat and gen_changed):
                    strip_ep_by_ph[ph] = True
                    strip_model_by_ph[ph] = True

            # Derive profile-replacement checks from the ACTUAL effective phase row selected
            # by production resolution (ignoring shadowed generic `editors:` rows).
            old_row = old_rows[ph].get(name)
            eff_old_row = (
                old_row
                if (
                    old_row is not None
                    or not (is_flat and ph == "simple" and name in new_borrowed_simple)
                )
                else old_rows["exec"].get(name)
            )
            new_row = new_rows[ph].get(name)
            source_list_touched = (
                phase_list_touched["exec"]
                if (ph == "exec" or (ph == "simple" and name in new_borrowed_simple))
                else (not is_flat and phase_list_touched["simple"])
            )
            row_replaced = new_row is not None and (
                new_row != eff_old_row or source_list_touched
            )
            if row_replaced:
                row_api = (
                    new_row.get("api_config")
                    if isinstance(new_row.get("api_config"), dict)
                    else {}
                )
                if any(k in row_api and row_api[k] is not None for k in endpoint_dest_keys):
                    strip_ep_by_ph[ph] = True
                elif any(
                    k in row_api and row_api[k] is None and k in rt_base
                    for k in endpoint_dest_keys
                ):
                    strip_ep_by_ph[ph] = True
                if "model" in row_api and (row_api["model"] is not None or "model" in rt_base):
                    strip_model_by_ph[ph] = True

        # Cross-provider safety: if parent already declared incompatible adapter families
        # under this flat name and either phase invalidated endpoints, never carry shared
        # credentials/endpoints into the other provider.
        if is_flat and any(strip_ep_by_ph.values()):
            old_ex = old_by_phase["exec"].get(name, "")
            old_sm = old_by_phase["simple"].get(name, "")
            if old_ex and old_sm and old_ex != old_sm:
                strip_ep_by_ph["exec"] = True
                strip_ep_by_ph["simple"] = True

        if not is_flat:
            ph = phases[0]
            if strip_ep_by_ph[ph]:
                if not any(k in rt_ov and rt_ov[k] is not None for k in ENDPOINT_CRED_KEYS):
                    for k in ENDPOINT_CRED_KEYS:
                        rt_base.pop(k, None)
                if not any(k in rt_ov and rt_ov[k] is not None for k in ENDPOINT_URL_KEYS):
                    for k in ENDPOINT_URL_KEYS:
                        rt_base.pop(k, None)
                if not ("region" in rt_ov and rt_ov["region"] is not None):
                    rt_base.pop("region", None)
            if strip_model_by_ph[ph] and not ("model" in rt_ov and rt_ov["model"] is not None):
                rt_base.pop("model", None)
            continue

        # Flat shared block: combine newly stripped keys with any prior per-phase mask.
        # Pop keys directly whenever every active phase suppresses them; otherwise keep the
        # block at FLAT precedence (never promoting to nested sections) and record a
        # per-phase suppression mask in ``out["_flat_rt_strip"]``.
        ov_has_cred = any(k in rt_ov and rt_ov[k] is not None for k in ENDPOINT_CRED_KEYS)
        ov_has_url = any(k in rt_ov and rt_ov[k] is not None for k in ENDPOINT_URL_KEYS)
        ov_has_region = "region" in rt_ov and rt_ov["region"] is not None
        ov_has_model = "model" in rt_ov and rt_ov["model"] is not None

        prior_root = out.get("_flat_rt_strip")
        eff_strip_keys: Dict[str, set[str]] = {}
        for ph in ("exec", "simple"):
            prior_set: set[str] = set()
            if isinstance(prior_root, dict) and isinstance(prior_root.get(ph), dict):
                raw_p = prior_root[ph].get(name)
                if isinstance(raw_p, list):
                    prior_set.update(raw_p)
            if (
                ph == "simple"
                and name in new_borrowed_simple
                and name not in old_borrowed_simple
                and not strip_ep_by_ph["simple"]
                and not strip_model_by_ph["simple"]
            ):
                prior_set = set(eff_strip_keys["exec"])
            if strip_ep_by_ph[ph]:
                if not ov_has_cred:
                    prior_set.update(ENDPOINT_CRED_KEYS)
                if not ov_has_url:
                    prior_set.update(ENDPOINT_URL_KEYS)
                if not ov_has_region:
                    prior_set.add("region")
            if strip_model_by_ph[ph] and not ov_has_model:
                prior_set.add("model")
            eff_strip_keys[ph] = prior_set

        if not eff_strip_keys["exec"] and not eff_strip_keys["simple"]:
            continue

        active_phases = [ph for ph in ("exec", "simple") if new_by_phase[ph].get(name)]
        popped_directly: set[str] = set()
        for k in list(rt_base.keys()):
            if not active_phases:
                if k in eff_strip_keys["exec"] or k in eff_strip_keys["simple"]:
                    rt_base.pop(k, None)
                    popped_directly.add(k)
            elif all(k in eff_strip_keys[ph] for ph in active_phases):
                rt_base.pop(k, None)
                popped_directly.add(k)

        for ph in ("exec", "simple"):
            eff_strip_keys[ph] -= popped_directly
            remaining_for_rt = sorted(k for k in eff_strip_keys[ph] if k in rt_base)
            if ph in active_phases and remaining_for_rt:
                strip_root = out.setdefault("_flat_rt_strip", {})
                if isinstance(strip_root, dict):
                    ph_map = strip_root.setdefault(ph, {})
                    if isinstance(ph_map, dict):
                        ph_map[name] = remaining_for_rt
            elif isinstance(out.get("_flat_rt_strip"), dict):
                ph_map = out["_flat_rt_strip"].get(ph)
                if isinstance(ph_map, dict):
                    ph_map.pop(name, None)

        if isinstance(out.get("_flat_rt_strip"), dict):
            for ph in ("exec", "simple"):
                ph_map = out["_flat_rt_strip"].get(ph)
                if isinstance(ph_map, dict) and not ph_map:
                    out["_flat_rt_strip"].pop(ph, None)
            if not out["_flat_rt_strip"]:
                out.pop("_flat_rt_strip", None)


def _materialize_agent_config(
    raw_cfg: Dict[str, Any],
    *,
    base_dir: str,
    config_path: Optional[str] = None,
) -> _MaterializedConfig:
    """Materialize a raw post-``extends`` config into a runtime agent config."""
    raw_snapshot = deepcopy(raw_cfg)
    cfg = deepcopy(raw_cfg)
    from photoagent.sub_agents.editor_pools import merge_editor_catalog_into_config

    eff_cfg_path = config_path or os.path.join(base_dir, "config.yaml")
    merge_editor_catalog_into_config(cfg, config_path=eff_cfg_path)
    _resolve_relative_paths(cfg, base_dir)
    from photoagent.sub_agents.memory_config import apply_memory_preset, normalize_agent_config

    apply_memory_preset(cfg)
    normalize_agent_config(cfg)
    from photoagent.sub_agents.device_planner import apply_device_plan

    apply_device_plan(cfg)
    cfg.setdefault("search", {})
    cfg.setdefault("use_mcts", False)
    cfg.setdefault("eval_repeat", 1)
    try:
        cfg["topk_mcts"] = int(cfg.get("topk_mcts", 1))
    except (TypeError, ValueError):
        cfg["topk_mcts"] = 1
    try:
        cfg["topk_simulation"] = int(cfg.get("topk_simulation", 1))
    except (TypeError, ValueError):
        cfg["topk_simulation"] = 1
    return _MaterializedConfig(
        cfg,
        _raw_config=raw_snapshot,
        _base_dir=base_dir,
        _config_path=config_path,
    )


def apply_config_overrides(
    base_cfg: Dict[str, Any],
    overrides: Dict[str, Any],
    *,
    config_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Merge runtime *overrides* onto a loaded config through the exact same
    materialization pipeline as YAML ``extends:`` inheritance."""
    if not isinstance(overrides, dict) or not overrides:
        return deepcopy(base_cfg)

    from photoagent.sub_agents.editor_pools import (
        expand_custom_editors,
        merge_editor_catalog_into_config,
        resolve_editor_catalog_path,
    )

    resolved_cfg_path: Optional[str] = None
    if isinstance(config_path, str) and config_path.strip():
        cleaned_cfg = config_path.strip()
        try:
            resolved_cfg_path = resolve_config_path(cleaned_cfg)
        except FileNotFoundError:
            resolved_cfg_path = os.path.abspath(cleaned_cfg)
    elif isinstance(base_cfg, _MaterializedConfig):
        if base_cfg._config_path:
            resolved_cfg_path = base_cfg._config_path
        elif base_cfg._base_dir:
            resolved_cfg_path = os.path.join(base_cfg._base_dir, "config.yaml")
    else:
        try:
            resolved_cfg_path = resolve_config_path(None)
        except FileNotFoundError:
            resolved_cfg_path = None

    ov_copy = deepcopy(overrides)
    ov_ed = ov_copy.get("editor") if isinstance(ov_copy.get("editor"), dict) else None
    if ov_ed is not None and ov_ed.get("catalog"):
        anchored_cat = resolve_editor_catalog_path(
            ov_ed.get("catalog"),
            config_path=resolved_cfg_path,
            anchor_unresolved=True,
        )
        if anchored_cat is not None:
            ov_ed["catalog"] = str(anchored_cat)

    # Preferred exact path: replay overrides on top of the pre-materialization raw config
    # so catalog defaults, nested catalog sections, custom_models, and presets match YAML
    # inheritance identically without guessing which keys came from a prior catalog.
    if isinstance(base_cfg, _MaterializedConfig) and base_cfg._raw_config is not None:
        raw_base = deepcopy(base_cfg._raw_config)
        ov_mem = ov_copy.get("memory")
        if (
            isinstance(ov_mem, dict)
            and "preset" in ov_mem
            and isinstance(raw_base.get("memory"), dict)
        ):
            from photoagent.sub_agents.memory_config import _strip_inherited_memory_switches

            raw_base["memory"] = _strip_inherited_memory_switches(raw_base["memory"])
        merged_raw = deep_merge(raw_base, ov_copy)
        base_dir = base_cfg._base_dir or REPO_ROOT
        return _materialize_agent_config(
            merged_raw,
            base_dir=base_dir,
            config_path=base_cfg._config_path or resolved_cfg_path,
        )

    # Fallback for plain caller-constructed dicts not loaded via load_agent_config_file().
    merged = deep_merge(base_cfg, ov_copy)
    merged_ed = merged.get("editor") if isinstance(merged.get("editor"), dict) else None
    if ov_ed is not None and merged_ed is not None:
        null_list_cleared = any(
            k in ov_ed and ov_ed.get(k) is None
            for k in ("exec_editors", "simple_editors", "editors")
        )
        touches_custom = "custom_models" in ov_ed or "custom_edit" in ov_ed
        if ("catalog" in ov_ed or null_list_cleared) and merged_ed.get("catalog"):
            merge_editor_catalog_into_config(merged, config_path=resolved_cfg_path)
        elif touches_custom:
            expand_custom_editors(merged_ed, root_config=merged)
    return merged


def deep_merge(
    base: Dict[str, Any],
    overlay: Dict[str, Any],
    *,
    _old_use_mcts: bool = False,
    _new_use_mcts: bool = False,
    _force_editor_strip: bool = False,
) -> Dict[str, Any]:
    from photoagent.sub_agents.execution_common import strip_conflicting_endpoint_fields

    out = deepcopy(base)
    strip_conflicting_endpoint_fields(out, overlay)
    _strip_stale_editor_runtime_blocks(
        out,
        overlay,
        old_use_mcts=_old_use_mcts,
        new_use_mcts=_new_use_mcts,
        force_check=_force_editor_strip,
    )
    root_old_mcts = bool(out.get("use_mcts", _old_use_mcts))
    root_new_mcts = bool(overlay.get("use_mcts", root_old_mcts))
    mcts_toggled = ("use_mcts" in overlay) and (root_old_mcts != root_new_mcts)
    if mcts_toggled and isinstance(out.get("editor"), dict) and "editor" not in overlay:
        _strip_stale_editor_runtime_blocks(
            out["editor"],
            {},
            old_use_mcts=root_old_mcts,
            new_use_mcts=root_new_mcts,
            force_check=True,
        )
    for key, val in overlay.items():
        if key == "_flat_rt_strip" and key in out:
            continue
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            if key == "editor":
                out[key] = deep_merge(
                    out[key],
                    val,
                    _old_use_mcts=root_old_mcts,
                    _new_use_mcts=root_new_mcts,
                    _force_editor_strip=mcts_toggled,
                )
            else:
                out[key] = deep_merge(out[key], val)
        else:
            out[key] = deepcopy(val)
    return out


def read_config_with_extends(path: str, _seen: Optional[set] = None) -> Dict[str, Any]:
    """Read YAML; if it has ``extends: other.yaml`` (relative to this file), deep-merge
    it on top of that base. Lists are replaced, mappings merged."""
    path = os.path.abspath(str(path).strip())
    seen = set(_seen or ())
    if path in seen:
        raise ValueError(f"circular `extends` in {path}")
    seen.add(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    ed_block = cfg.get("editor")
    if isinstance(ed_block, dict) and ed_block.get("catalog"):
        from photoagent.sub_agents.editor_pools import resolve_editor_catalog_path

        resolved_cat = resolve_editor_catalog_path(
            ed_block.get("catalog"), config_path=path, anchor_unresolved=True
        )
        if resolved_cat is not None:
            ed_block["catalog"] = str(resolved_cat)
    parent = cfg.pop("extends", None)
    if parent:
        parent_path = os.path.join(os.path.dirname(path), str(parent))
        base_cfg = read_config_with_extends(parent_path, seen)
        child_mem = cfg.get("memory")
        if (
            isinstance(child_mem, dict)
            and "preset" in child_mem
            and isinstance(base_cfg.get("memory"), dict)
        ):
            from photoagent.sub_agents.memory_config import _strip_inherited_memory_switches

            base_cfg = deepcopy(base_cfg)
            base_cfg["memory"] = _strip_inherited_memory_switches(base_cfg["memory"])
        cfg = deep_merge(base_cfg, cfg)
    return cfg


def load_agent_config_file(path: str) -> Dict[str, Any]:
    """Read YAML config (preset name or path) and normalize relative paths and presets.

    Relative paths inside the config are resolved against the repository root when the
    file lives inside the repo, otherwise against the config file's directory."""
    path = resolve_config_path(path)
    raw_cfg = read_config_with_extends(path)
    base_dir = REPO_ROOT if path.startswith(REPO_ROOT + os.sep) else os.path.dirname(path)
    return _materialize_agent_config(raw_cfg, base_dir=base_dir, config_path=path)


def merge_root_into_editor_config(
    editor_cfg: Dict[str, Any], root_cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Merge root routing/search into editor config; explicit allow_api=False always wins."""
    from photoagent.sub_agents.execution_common import parse_strict_bool

    out = deepcopy(editor_cfg)
    for key in ("routing", "search"):
        if key not in root_cfg or root_cfg[key] is None:
            continue
        sub = out.get(key)
        if not isinstance(sub, dict):
            sub = {}
        root_sub = deepcopy(root_cfg[key])
        merged = {**sub, **root_sub}
        if key == "routing":
            ed_allow = (
                parse_strict_bool(sub.get("allow_api"), default=True)
                if "allow_api" in sub
                else True
            )
            root_allow = (
                parse_strict_bool(root_sub.get("allow_api"), default=True)
                if isinstance(root_sub, dict) and "allow_api" in root_sub
                else True
            )
            if "allow_api" in sub or (isinstance(root_sub, dict) and "allow_api" in root_sub):
                merged["allow_api"] = bool(ed_allow and root_allow)
        out[key] = merged
    return out


def attach_editor_registry_list(
    editor_root: Dict[str, Any],
    target: Dict[str, Any],
    which: str,
    *,
    root_config: Optional[Dict[str, Any]] = None,
) -> None:
    """Attach the effective editor pool to `target['editors']`."""
    from photoagent.sub_agents.editor_pools import attach_resolved_editors

    phase = "exec" if which == "exec" else "simple"
    cfg = root_config if isinstance(root_config, dict) else {"editor": editor_root}
    attach_resolved_editors(cfg, target, phase)
