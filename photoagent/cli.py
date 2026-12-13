"""
PhotoAgent command line.

Commands::

    photoagent edit <input> ["<instruction>"] -o <output> [--gear light|standard|vivid|bold|none]
    photoagent batch <input_dir> -o <output_dir> [--gear standard]
    photoagent install <model_key>
    photoagent benchmark <name> [--input <dir>] [--output <dir>]
    photoagent list-models
    photoagent models plan|status|download [--config CONFIG] [--hub huggingface|modelscope]
    photoagent memory status|clear [--config CONFIG]
    photoagent debug-pipeline <input> "<instruction>" [-o output] [--config CONFIG]
    photoagent doctor

The CLI is a thin shell over ``photoagent.agent.SimpleImageEditingAgent``. By default it
prints a one-line summary and writes the full log next to the output
(``<output>.photoagent.log``); ``-v`` streams the full log to the console.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional


def _run_extra(extra: str, package: str, module: str) -> None:
    from importlib import import_module
    from importlib.util import find_spec

    if find_spec(package) is None:
        raise SystemExit(f"Install the {extra} extra with pip install -e '.[{extra}]'")
    import_module(module).main()


def server_main() -> None:
    _run_extra("server", "fastapi", "photoagent.api_server")


def mcp_main() -> None:
    _run_extra("mcp", "mcp", "photoagent.mcp_server")


def demo_main() -> None:
    _run_extra("demo", "gradio", "photoagent.demo")


def studio_main() -> None:
    from studio.run import main as run_studio

    run_studio()


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="photoagent", description="PhotoAgent CLI")
    p.add_argument("-v", "--verbose", action="store_true", help="stream full logs to the console")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Show detected API keys, editors, GPU and optional packages")

    p_edit = sub.add_parser("edit", help="Edit a single image with an instruction")
    p_edit.add_argument("input")
    p_edit.add_argument(
        "instruction",
        nargs="?",
        default="",
        help="Extra instruction; omitted uses the selected --gear prompt",
    )
    p_edit.add_argument("-o", "--output", default="output.png")
    p_edit.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS)
    p_edit.add_argument(
        "--gear",
        default=None,
        choices=["none", "light", "standard", "vivid", "bold"],
        help="Beautify intensity; 'none' = only your instruction (or fully autonomous if empty). "
        "Default: the preset's default_gear (api: standard, paper: none)",
    )
    p_edit.add_argument(
        "--config",
        default=None,
        help="Preset (api | retouch | paper | full) or path to a YAML config; default: api",
    )
    p_edit.add_argument("--max-rounds", type=int, choices=range(1, 21), default=None)
    p_edit.add_argument(
        "--style", default=None,
        help="Color style: auto, none (api default), or a name from config/xhs_styles.yaml "
        "(fresh_japanese, warm_film, clear_blue, moody_night, soft_portrait, cinematic)",
    )
    p_edit.add_argument(
        "--quality",
        default="balanced",
        choices=["fast", "balanced", "best"],
        help=(
            "Speed/cost vs quality: fast (1 round), balanced (default), best (more rounds, 2 "
            "candidates)"
        ),
    )
    p_edit.add_argument(
        "--ask-clarify", action="store_true", help="Pause if VLM returns clarifying_question"
    )
    p_edit.add_argument(
        "--wandb-project",
        default=None,
        help="Override observability.wandb_project and set tracker=wandb",
    )
    p_edit.add_argument(
        "--skip-weights-check",
        action="store_true",
        help="Skip local HF/MS weights pre-check (may download during edit)",
    )
    p_edit.add_argument(
        "--memory-preset",
        choices=["off", "minimal", "learning", "full"],
        default=None,
        help="Override memory.preset for this run",
    )

    p_batch = sub.add_parser("batch", help="Edit a directory of images")
    p_batch.add_argument("input_dir")
    p_batch.add_argument("-o", "--output-dir", default="outputs")
    p_batch.add_argument("--instruction", default="", help="Extra instruction appended to --gear")
    p_batch.add_argument(
        "--gear",
        default=None,
        choices=["none", "light", "standard", "vivid", "bold"],
        help="Beautify intensity; 'none' = only your instruction (or fully autonomous if empty). "
        "Default: the preset's default_gear (api: standard, paper: none)",
    )
    p_batch.add_argument("--config", default=None)
    p_batch.add_argument(
        "--wandb-project",
        default=None,
        help="Override observability.wandb_project and set tracker=wandb",
    )
    p_batch.add_argument(
        "--skip-weights-check",
        action="store_true",
        help="Skip local HF/MS weights pre-check",
    )
    p_batch.add_argument(
        "--memory-preset",
        choices=["off", "minimal", "learning", "full"],
        default=None,
        help="Override memory.preset for this run",
    )

    p_models = sub.add_parser("models", help="Plan / check / download local model weights")
    p_models_sub = p_models.add_subparsers(dest="models_cmd", required=True)

    def _add_models_common(pm: argparse.ArgumentParser) -> None:
        pm.add_argument(
            "--config",
            default=None,
            help="Preset (api | retouch | paper | full) or path to a YAML config; default: api",
        )
        pm.add_argument(
            "--phase",
            default="all",
            choices=["exec", "simple", "all"],
            help="Which enabled_editors phase to include in manifest",
        )

    p_mplan = p_models_sub.add_parser("plan", help="List models required by config")
    _add_models_common(p_mplan)

    p_mstatus = p_models_sub.add_parser("status", help="Show cache status (exit 1 if missing)")
    _add_models_common(p_mstatus)

    p_mdl = p_models_sub.add_parser("download", help="Download missing weights to HF/MS cache")
    _add_models_common(p_mdl)
    p_mdl.add_argument(
        "--hub",
        default="auto",
        choices=["auto", "huggingface", "modelscope", "hf", "ms"],
        help="Download hub when weights missing",
    )
    p_mdl.add_argument("--force", action="store_true", help="Re-download even if cached")
    p_mdl.add_argument("--dry-run", action="store_true", help="Only print what would download")

    p_install = sub.add_parser("install", help="Install a curated model via ModelHub")
    p_install.add_argument("model_key")
    p_install.add_argument("--force", action="store_true")
    p_install.add_argument("--interactive", action="store_true")
    p_install.add_argument(
        "--hub",
        default="auto",
        choices=["auto", "huggingface", "modelscope", "hf", "ms"],
        help="Download from HuggingFace or ModelScope (魔搭)",
    )

    p_bench = sub.add_parser("benchmark", help="Run a built-in benchmark")
    p_bench.add_argument("name", choices=["magicbrush", "editbench", "gedit", "emuedit"])
    p_bench.add_argument("--input", default=None)
    p_bench.add_argument("--output", default=None)
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.add_argument("--config", default=None)
    p_bench.add_argument("--limit", type=int, default=None)

    sub.add_parser("list-models", help="List curated models from ModelHub")

    p_dbg = sub.add_parser(
        "debug-pipeline",
        help="Run one Plan→Edit→Critic round (debug; not the default edit path)",
    )
    p_dbg.add_argument("input")
    p_dbg.add_argument("instruction")
    p_dbg.add_argument("-o", "--output", default=None, help="Save edited image if set")
    p_dbg.add_argument("--config", default=None)
    p_dbg.add_argument("--max-rounds", type=int, default=1)

    p_mem = sub.add_parser("memory", help="Inspect or reset persistent memory stores")
    p_mem_sub = p_mem.add_subparsers(dest="memory_cmd", required=True)
    p_mstat = p_mem_sub.add_parser("status", help="Show memory.preset and store files")
    p_mstat.add_argument(
        "--config",
        default=None,
        help="Preset (api | retouch | paper | full) or path to a YAML config; default: api",
    )
    p_mclear = p_mem_sub.add_parser(
        "clear",
        help="Delete persistent memory JSON files (does not change config)",
    )
    p_mclear.add_argument(
        "--config",
        default=None,
        help="Preset (api | retouch | paper | full) or path to a YAML config; default: api",
    )
    p_mclear.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompt",
    )
    p_mpref = p_mem_sub.add_parser(
        "prefer",
        help="Manage personal aesthetic taste rules and view learned preferences",
    )
    p_mpref.add_argument(
        "rule",
        nargs="?",
        default=None,
        help="Add an explicit aesthetic preference rule (e.g. 'Keep portrait skin natural')",
    )
    p_mpref.add_argument(
        "--scene",
        default="global",
        help="Scene scope for the rule (default: global, e.g. portrait, landscape, street, food)",
    )
    p_mpref.add_argument(
        "--delete",
        dest="delete_id",
        default=None,
        help="Delete an explicit preference rule by its ID",
    )
    p_mpref.add_argument(
        "--list",
        action="store_true",
        help="Show learned taste summary and explicit rules",
    )
    p_mpref.add_argument(
        "--enable",
        action="store_true",
        help="Enable preference learning",
    )
    p_mpref.add_argument(
        "--disable",
        action="store_true",
        help="Pause preference learning",
    )
    p_mpref.add_argument(
        "--reset",
        action="store_true",
        help="Reset learned preferences and explicit rules",
    )
    p_mpref.add_argument(
        "--config",
        default=None,
        help="Preset (api | retouch | paper | full) or path to a YAML config; default: api",
    )

    return p


def _load_config_dict(config_path: Optional[str], *, light: bool = False) -> dict:
    """读取 YAML。``light=True`` 时不 import agent（供 models 子命令，避免拉齐 CLIP 等）。"""
    from photoagent.config_loader import read_config_with_extends, resolve_config_path

    path = resolve_config_path(config_path)
    if light:
        from photoagent.config_loader import REPO_ROOT, _resolve_relative_paths
        from photoagent.sub_agents.editor_pools import merge_editor_catalog_into_config

        cfg = read_config_with_extends(path)
        base = REPO_ROOT if path.startswith(REPO_ROOT + os.sep) else os.path.dirname(path)
        merge_editor_catalog_into_config(cfg, config_path=os.path.join(base, "config.yaml"))
        from photoagent.sub_agents.memory_config import apply_memory_preset, normalize_agent_config

        apply_memory_preset(cfg)
        normalize_agent_config(cfg)
        _resolve_relative_paths(cfg, base)
        from photoagent.sub_agents.device_planner import apply_device_plan

        apply_device_plan(cfg)
        return cfg
    from photoagent.config_loader import load_agent_config_file

    return load_agent_config_file(path)


def _setup_logging(
    verbose: bool,
    config_path: Optional[str] = None,
    *,
    light_config: bool = False,
    log_file: Optional[str] = None,
) -> None:
    pkg_logger = logging.getLogger("photoagent")
    if not verbose:  # silence messages emitted while the config is read
        pkg_logger.setLevel(logging.ERROR)
    try:
        from photoagent.sub_agents.observability import setup_logging_from_config

        cfg = _load_config_dict(config_path, light=light_config)
        setup_logging_from_config(cfg, verbose=verbose)
    except Exception:
        logging.basicConfig(
            level=logging.DEBUG if verbose else logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        )
    pkg_logger.setLevel(logging.NOTSET)
    if verbose:
        return
    root = logging.getLogger()
    # Quiet console: only errors; the full INFO log goes to ``log_file``.
    for h in root.handlers:
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
            h.setLevel(logging.ERROR)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s"))
        root.addHandler(fh)
        if root.level > logging.INFO or root.level == logging.NOTSET:
            root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "openai", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _manifest_phases(phase: str) -> tuple:
    if phase == "exec":
        return ("exec",)
    if phase == "simple":
        return ("simple",)
    return ("exec", "simple")


def _models_requirements(config: dict, phase: str):
    from photoagent.sub_agents.model_manifest import build_manifest

    return build_manifest(config, phases=_manifest_phases(phase))


def _print_models_table(statuses) -> None:
    from photoagent.env_loader import huggingface_token_set

    if not statuses:
        print("No local editor or perceiver weights required.")
        return
    hf_home = os.environ.get("HF_HOME", "(unset)")
    hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE", "(unset)")
    print(f"HF_HOME={hf_home}")
    print(f"HUGGINGFACE_HUB_CACHE={hub_cache}")
    print(
        "HF_TOKEN="
        f"{'set' if huggingface_token_set() else 'NOT SET (gated models will fail with 401)'}"
    )
    print(f"{'STATUS':8s} {'ID':22s} {'KIND':10s} {'REPO':42s} {'SIZE':10s} SOURCE")
    print("-" * 110)
    for st in statuses:
        r = st.requirement
        mark = "OK" if st.status == "ready" else "MISSING"
        repo = r.repo_id[:42]
        print(
            f"{mark:8s} {r.id:22s} {r.kind:10s} {repo:42s} "
            f"{(r.size_hint or ''):10s} {r.source}"
        )
        if st.cache_path:
            print(f"         -> {st.cache_path[:95]}")


def _cmd_models_plan(args) -> int:
    cfg = _load_config_dict(args.config, light=True)
    reqs = _models_requirements(cfg, args.phase)
    from photoagent.sub_agents.model_download import summarize_cache_status

    statuses = summarize_cache_status(reqs)
    print("Required local weights (from config enabled_editors + perceiver):\n")
    _print_models_table(statuses)
    return 0


def _cmd_models_status(args) -> int:
    cfg = _load_config_dict(args.config, light=True)
    reqs = _models_requirements(cfg, args.phase)
    from photoagent.sub_agents.model_download import summarize_cache_status

    statuses = summarize_cache_status(reqs)
    _print_models_table(statuses)
    missing = [s for s in statuses if s.status != "ready"]
    if missing:
        print(f"\n{len(missing)} model(s) not ready.", file=sys.stderr)
        return 1
    print(f"\nAll {len(statuses)} model(s) ready.")
    return 0


def _cmd_models_download(args) -> int:
    cfg = _load_config_dict(args.config, light=True)
    reqs = _models_requirements(cfg, args.phase)
    from photoagent.sub_agents.model_download import (
        ensure_requirements_downloaded,
        summarize_cache_status,
    )

    if args.dry_run:
        statuses = summarize_cache_status(reqs)
        for st in statuses:
            if st.status != "ready":
                print(f"would download: {st.requirement.repo_id}")
        return 0

    ensure_requirements_downloaded(
        reqs,
        hub=args.hub,
        force=bool(args.force),
        dry_run=False,
    )
    return _cmd_models_status(args)


def _agent_overrides(args) -> dict:
    overrides = {}
    if getattr(args, "max_rounds", None) is not None:
        overrides["max_edit_rounds"] = int(args.max_rounds)
    wb = _wandb_overrides(args)
    if wb:
        overrides.update(wb)
    if getattr(args, "skip_weights_check", False):
        overrides["_skip_weights_check"] = True
    preset = getattr(args, "memory_preset", None)
    if preset:
        overrides["memory"] = {"preset": preset}
    return overrides


def _config_path_or_default(config_path: Optional[str]) -> str:
    from photoagent.config_loader import resolve_config_path

    return resolve_config_path(config_path)


def _cmd_memory_status(args) -> int:
    from photoagent.config_loader import _resolve_state_path, path_has_symlink_component, state_dir
    from photoagent.sub_agents.memory_config import DEFAULT_MEMORY_FILENAME, memory_status_lines
    from photoagent.sub_agents.user_preference_memory import UserPreferenceMemory

    path = _config_path_or_default(args.config)
    cfg = _load_config_dict(path, light=True)
    state_root = state_dir()
    for line in memory_status_lines(cfg, base_dir=state_root):
        print(line)
    pref_cfg = (cfg.get("memory") or {}).get("user_preferences") or {}
    raw_pref = (
        pref_cfg.get("path")
        if isinstance(pref_cfg, dict) and pref_cfg.get("path")
        else DEFAULT_MEMORY_FILENAME["user_preferences"]
    )
    pref_path = _resolve_state_path(
        raw_pref, state_root, field_name="memory.user_preferences.path"
    )
    if (
        pref_path
        and not path_has_symlink_component(pref_path, under_root=state_root)
        and os.path.isfile(pref_path)
    ):
        upm = UserPreferenceMemory(pref_path)
        snap = upm.snapshot()
        print(
            f"  user_preferences summary: enabled={snap['enabled']}, "
            f"feedback={snap['total_feedback']}, rules={len(snap['notes'])}"
        )
    return 0


def _cmd_memory_prefer(args) -> int:
    from photoagent.config_loader import _resolve_state_path, path_has_symlink_component, state_dir
    from photoagent.sub_agents.memory_config import DEFAULT_MEMORY_FILENAME
    from photoagent.sub_agents.user_preference_memory import UserPreferenceMemory

    path = _config_path_or_default(args.config)
    cfg = _load_config_dict(path, light=True)
    state_root = state_dir()
    pref_cfg = (cfg.get("memory") or {}).get("user_preferences") or {}
    raw_pref = (
        pref_cfg.get("path")
        if isinstance(pref_cfg, dict) and pref_cfg.get("path")
        else DEFAULT_MEMORY_FILENAME["user_preferences"]
    )
    pref_path = _resolve_state_path(
        raw_pref, state_root, field_name="memory.user_preferences.path"
    )
    if path_has_symlink_component(pref_path, under_root=state_root):
        print(f"ERROR: refusing to open symlink path: {pref_path}", file=sys.stderr)
        return 2
    upm = UserPreferenceMemory(pref_path)

    if args.reset:
        upm.reset(keep_notes=False)
        print(f"Reset user preferences at {pref_path}")
        return 0
    if args.enable and not args.disable:
        upm.set_enabled(True)
        print("User preference learning enabled.")
        return 0
    if args.disable and not args.enable:
        upm.set_enabled(False)
        print("User preference learning paused.")
        return 0
    if args.delete_id:
        ok = upm.remove_note(args.delete_id)
        if not ok:
            print(f"Rule not found: {args.delete_id}", file=sys.stderr)
            return 1
        print(f"Removed rule {args.delete_id}")
        return 0
    if args.rule:
        note = upm.add_note(args.rule, scene=args.scene)
        if note is None:
            print("Empty rule ignored.", file=sys.stderr)
            return 1
        print(f"Added preference rule [{note['id']}] ({note['scene']}): {note['text']}")
        return 0

    # Default / --list: print current preferences snapshot
    snap = upm.snapshot()
    print(f"Preference store: {pref_path}")
    print(f"Enabled: {snap['enabled']} | Total feedback signals: {snap['total_feedback']}")
    notes = snap.get("notes") or []
    if notes:
        print("Explicit rules:")
        for n in notes:
            print(f"  [{n['id']}] ({n['scene']}) {n['text']}")
    else:
        print("Explicit rules: (none)")
    guidance = upm.format_for_planner(scene=args.scene if args.scene != "global" else "general")
    if guidance:
        print("\nActive planner guidance:")
        print(guidance)
    return 0


def _cmd_memory_clear(args) -> int:
    from photoagent.config_loader import path_has_symlink_component, state_dir
    from photoagent.sub_agents.memory_config import memory_store_paths

    path = _config_path_or_default(args.config)
    cfg = _load_config_dict(path, light=True)
    state_root = state_dir()
    targets = memory_store_paths(cfg, base_dir=state_root)
    if not targets:
        print("No persistent memory paths enabled in config.")
        return 0
    if not args.yes:
        print("Will delete:")
        for p in targets:
            print(f"  {p}")
        try:
            ans = input("Continue? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in {"y", "yes"}:
            print("Cancelled.")
            return 1
    removed = 0
    for p in targets:
        if path_has_symlink_component(p, under_root=state_root):
            print(f"skipped symlink {p}")
            continue
        if os.path.isfile(p):
            os.remove(p)
            removed += 1
            print(f"removed {p}")
    print(f"Done ({removed} file(s) removed).")
    return 0


def _wandb_overrides(args) -> dict:
    if not getattr(args, "wandb_project", None):
        return {}
    return {
        "observability": {
            "tracker": "wandb",
            "wandb_project": args.wandb_project,
        }
    }


def _cmd_edit(args) -> int:
    from photoagent.service import PhotoAgentService
    from photoagent.types import EditRequest

    overrides = _agent_overrides(args)
    service = PhotoAgentService(
        config_path=args.config, config_overrides=overrides or None
    )
    result = service.edit(
        EditRequest(
            input_path=args.input,
            output_path=args.output,
            prompt=args.instruction,
            gear=args.gear,
            config_path=args.config,
            config_overrides=overrides or None,
            interactive_clarify=getattr(args, "ask_clarify", False),
            max_steps=getattr(args, "max_rounds", None),
            quality=getattr(args, "quality", None),
            style=getattr(args, "style", None),
        )
    )
    if result.needs_clarification:
        q = result.clarifying_question or "Please describe the edit you want:"
        try:
            extra = input(f"{q}\n> ").strip()
        except EOFError:
            extra = ""
        if extra:
            merged = f"{args.instruction.strip()}. {extra}" if args.instruction else extra
            result = service.edit(
                EditRequest(
                    input_path=args.input,
                    output_path=args.output,
                    prompt=merged,
                    gear=args.gear,
                    config_path=args.config,
                    config_overrides=overrides or None,
                    interactive_clarify=False,
                    max_steps=getattr(args, "max_rounds", None),
                    quality=getattr(args, "quality", None),
                    style=getattr(args, "style", None),
                )
            )
        else:
            print("No answer given; cancelled.", file=sys.stderr)
            return 2
    return _report_edit(result, getattr(args, "_log_file", None))


def _report_edit(result, log_file: Optional[str]) -> int:
    raw = result.raw_result or {}
    init, final = result.initial_score, result.final_score
    editors = [step["tool"] for step in result.trajectory
               if step["status"] in ("kept", "holistic")]
    if not result.success:
        print(
            f"ERROR: editing failed: {result.error or raw.get('error') or 'see log'}",
            file=sys.stderr,
        )
        return 1
    parts = [f"Saved {result.output_path}"]
    if init is not None and final is not None:
        parts.append(f"score {init:.3f} -> {final:.3f} ({final - init:+.3f})")
    parts.append(
        f"{result.edits_applied} edit(s) applied"
        + (f" via {', '.join(editors)}" if editors else "")
    )
    if getattr(result, "scene", None):
        parts.append(f"scene {result.scene}")
    if getattr(result, "style", None):
        parts.append(f"style {result.style}")
    if getattr(result, "holistic", None):
        parts.append(f"final = {result.holistic['final']}")
    if getattr(result, "fallback_gear", None):
        parts.append(f"fell back to gear '{result.fallback_gear}'")
    print(" | ".join(parts))
    from photoagent.result_serialization import format_trajectory

    print(format_trajectory(result.trajectory))
    u = result.usage or {}
    if u:
        n_vlm = sum(r["calls"] for r in u.get("vlm", {}).values())
        hosted = [
            r for k, r in u.get("image_edits", {}).items() if k not in ("cv2", "geom_crop")
        ]
        n_img = sum(r["calls"] for r in hosted)
        failed = sum(r.get("failed", 0) for r in hosted)
        attempts = f"{n_img} generative attempts" + (f" ({failed} failed)" if failed else "")
        cost = f"~${u['estimated_usd']:.3f}" + (" (+unpriced)" if u.get("unpriced_models") else "")
        print(
            f"Time {u['wall_seconds']:.0f}s | {n_vlm} VLM calls, {attempts} | est. "
            f"cost {cost}"
        )
    if result.sidecar_path:
        print(f"Edit history: {result.sidecar_path}")
    if log_file:
        print(f"Full log:     {log_file}")
    if result.edits_applied == 0:
        print(
            "WARNING: no edit was kept. The output uses the original image (possibly "
            "re-encoded). Check the log for editor errors or evaluator rejections.",
            file=sys.stderr,
        )
        return 3
    return 0


def _cmd_batch(args) -> int:
    from photoagent.service import PhotoAgentService
    from photoagent.types import BatchRequest

    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        print(f"input_dir not found: {in_dir}", file=sys.stderr)
        return 2
    overrides = _agent_overrides(args)
    service = PhotoAgentService(
        config_path=args.config,
        config_overrides=overrides or None,
    )
    try:
        result = service.batch(
            BatchRequest(
                input_dir=args.input_dir,
                output_dir=args.output_dir,
                instruction=args.instruction,
                gear=args.gear,
                config_path=args.config,
                config_overrides=overrides or None,
            ),
            progress=lambda i, n, src: print(
                f"[{i}/{n}] {src.name}", file=sys.stderr, flush=True
            ),
        )
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    for item in result.items:
        if item.success:
            print(item.output_path)
        else:
            print(f"FAIL {Path(item.input_path).name}: {item.error}", file=sys.stderr)
    unchanged = sum(
        1 for item in result.items if item.success and item.edit and not item.edit.edits_applied
    )
    print(
        f"Batch complete | {result.ok_count - unchanged} edited | {unchanged} unchanged | "
        f"{result.fail_count} failed"
    )
    return 0 if result.fail_count == 0 else 1


def _cmd_install(args) -> int:
    from photoagent.sub_agents.model_hub import ModelHub

    hub = ModelHub()
    path = hub.install(
        args.model_key,
        interactive=args.interactive,
        force=args.force,
        hub=args.hub,
    )
    print(str(path))
    return 0


def _cmd_list_models(_args) -> int:
    from photoagent.sub_agents.model_hub import ModelHub

    hub = ModelHub()
    for k, info in hub.list_models().items():
        mark = "+" if info["downloaded"] else "-"
        print(f"  {mark} {k:18s} {info['name']:30s} {info['size']}")
    return 0


def _cmd_debug_pipeline(args) -> int:
    """单轮 Plan→Edit→Critic（调试 multi_agent 管线，非主 edit 路径）。"""
    from PIL import Image

    from photoagent.agent import SimpleImageEditingAgent
    from photoagent.sub_agents.orchestration import run_single_round_pipeline

    agent = SimpleImageEditingAgent(config_path=args.config)
    with Image.open(args.input) as input_image:
        image = input_image.convert("RGB")
    state = run_single_round_pipeline(
        image,
        args.instruction,
        getattr(agent, "edit_planner", None),
        agent.planner,
        agent.editor,
        agent.evaluator,
        max_rounds=max(1, int(args.max_rounds)),
    )
    if args.output and state.edited is not None:
        Path(os.path.dirname(args.output) or ".").mkdir(parents=True, exist_ok=True)
        state.edited.save(args.output)
        print(args.output)
    print(f"score={state.score}")
    if state.critique:
        print(f"critique={state.critique[:500]}")
    print(f"rounds={state.rounds} n_actions={len(state.actions)}")
    return 0


def _cmd_benchmark(args) -> int:
    name = args.name
    try:
        if name == "magicbrush":
            from benchmarks.run_magicbrush import main as runner  # type: ignore
        elif name == "editbench":
            from benchmarks.run_editbench import main as runner  # type: ignore
        elif name == "gedit":
            from benchmarks.run_gedit_bench import main as runner  # type: ignore
        elif name == "emuedit":
            from benchmarks.run_emuedit import main as runner  # type: ignore
        else:
            print(f"unknown benchmark: {name}", file=sys.stderr)
            return 2
    except ImportError as e:
        print(f"benchmark module unavailable: {e}", file=sys.stderr)
        return 3
    return int(runner(args=args) or 0)


def main(argv: Optional[List[str]] = None) -> int:
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)  # noisy third-party deprecations
    from photoagent.env_loader import load_project_env

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "edit":
        from photoagent.validation import validate_options

        try:
            validate_options(args.max_rounds, args.quality, args.style)
        except ValueError as exc:
            parser.error(str(exc))
    load_project_env()
    if args.cmd == "doctor":
        from photoagent.doctor import run_doctor

        return run_doctor()
    _light_cfg = args.cmd in {"models", "memory"}
    log_file = None
    if args.cmd == "edit":
        log_file = os.path.splitext(args.output)[0] + ".photoagent.log"
    elif args.cmd == "batch":
        log_file = os.path.join(args.output_dir, "photoagent.log")
    args._log_file = None if args.verbose else log_file
    try:
        _setup_logging(
            args.verbose,
            config_path=getattr(args, "config", None),
            light_config=_light_cfg,
            log_file=args._log_file,
        )
        return _dispatch(args, parser)
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # turn setup problems into one readable line
        from photoagent.errors import describe_user_error

        msg = describe_user_error(e)
        if msg is None or args.verbose:
            raise
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2


def _dispatch(args, parser) -> int:
    if args.cmd == "edit":
        return _cmd_edit(args)
    if args.cmd == "batch":
        return _cmd_batch(args)
    if args.cmd == "install":
        return _cmd_install(args)
    if args.cmd == "list-models":
        return _cmd_list_models(args)
    if args.cmd == "benchmark":
        return _cmd_benchmark(args)
    if args.cmd == "debug-pipeline":
        return _cmd_debug_pipeline(args)
    if args.cmd == "memory":
        if args.memory_cmd == "status":
            return _cmd_memory_status(args)
        if args.memory_cmd == "clear":
            return _cmd_memory_clear(args)
        if args.memory_cmd == "prefer":
            return _cmd_memory_prefer(args)
    if args.cmd == "models":
        if args.models_cmd == "plan":
            return _cmd_models_plan(args)
        if args.models_cmd == "status":
            return _cmd_models_status(args)
        if args.models_cmd == "download":
            return _cmd_models_download(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
