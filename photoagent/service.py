"""Thin service layer shared by CLI and HTTP API."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from .result_serialization import build_trajectory, decision_step
from .types import BatchItemResult, BatchRequest, BatchResult, EditRequest, EditResult
from .validation import validate_max_steps, validate_options, validate_style


class PhotoAgentService:
    def __init__(
        self,
        *,
        config_path: Optional[str] = None,
        config_overrides: Optional[dict[str, Any]] = None,
        agent: Any = None,
        _inherited_vlm_bindings: Optional[dict] = None,
        _inherited_editor_origins: Optional[dict] = None,
    ) -> None:
        if config_overrides is not None and not isinstance(config_overrides, dict):
            raise TypeError("config_overrides must be a dict or None")
        self.config_path = config_path
        self.config_overrides = deepcopy(config_overrides) if config_overrides else None
        self._init_config_overrides = deepcopy(self.config_overrides)
        self._agent = agent
        self._owns_agent = agent is None
        self._agent_init_key: Optional[tuple] = None
        self._established_vlm_bindings: dict = (
            _inherited_vlm_bindings if _inherited_vlm_bindings is not None else {}
        )
        self._established_editor_origins: dict = (
            _inherited_editor_origins if _inherited_editor_origins is not None else {}
        )

    @staticmethod
    def _canonical_config_path(path: Optional[str]) -> Optional[str]:
        from photoagent.config_loader import resolve_config_path

        cleaned = path.strip() if isinstance(path, str) else path
        try:
            return os.path.realpath(resolve_config_path(cleaned or None))
        except FileNotFoundError:
            if not cleaned:
                return None
            return os.path.realpath(os.path.abspath(str(cleaned)))

    def _record_established_bindings(self, agent: Any) -> None:
        """Record established VLM and hosted-editor origin bindings without overwriting."""
        from photoagent.providers import (
            CredentialBinding,
            VLMClient,
            capture_credential_binding,
            vlm_credential_signature,
        )

        cfg = getattr(agent, "config", None) or {}
        if isinstance(cfg, dict):
            perceiver_cfg = dict(cfg.get("perceiver") or {})
            sig = vlm_credential_signature(perceiver_cfg)
            if sig[1] and sig not in self._established_vlm_bindings:
                perceiver_vlm = (
                    getattr(getattr(agent, "planner", None), "api_client", None)
                    or getattr(getattr(agent, "perceiver", None), "api_client", None)
                )
                if isinstance(perceiver_vlm, VLMClient) and getattr(
                    perceiver_vlm, "_has_explicit_cred", False
                ):
                    self._established_vlm_bindings[sig] = CredentialBinding(
                        provider=perceiver_vlm._cred_bound_provider,
                        origin=perceiver_vlm._cred_bound_origin,
                        strict_origin=bool(perceiver_vlm._cred_bound_origin_strict),
                        unresolved=False,
                    )
                else:
                    binding = getattr(self, "_scene_vlm_binding", None)
                    if binding is None:
                        binding = capture_credential_binding(perceiver_cfg)
                    if binding is not None:
                        self._established_vlm_bindings[sig] = binding

        # Also record any VLMClient / lazy credential bindings on sub-agents & evaluators.
        eval_objs = [
            getattr(agent, "evaluator", None),
            getattr(agent, "simple_evaluator", None),
        ]
        vlm_holders = [getattr(agent, "edit_planner", None)]
        for ev_obj in eval_objs:
            if ev_obj is None:
                continue
            local_ev = getattr(ev_obj, "local_evaluator", None)
            vlm_holders.extend(
                [
                    getattr(ev_obj, "_pair_judge", None),
                    getattr(ev_obj, "_pair_instr", None),
                    getattr(local_ev, "_vlm_aesthetic", None) if local_ev is not None else None,
                ]
            )
        for holder in vlm_holders:
            if holder is None:
                continue
            h_cfg = getattr(holder, "cfg", None) or getattr(holder, "config", None)
            if not isinstance(h_cfg, dict):
                continue
            sig = vlm_credential_signature(h_cfg)
            if not sig[1] or sig in self._established_vlm_bindings:
                continue
            client = getattr(holder, "client", None) or getattr(holder, "_client", None)
            if isinstance(client, VLMClient) and getattr(client, "_has_explicit_cred", False):
                self._established_vlm_bindings[sig] = CredentialBinding(
                    provider=client._cred_bound_provider,
                    origin=client._cred_bound_origin,
                    strict_origin=bool(client._cred_bound_origin_strict),
                    unresolved=False,
                )
            else:
                b = getattr(holder, "_credential_binding", None)
                if isinstance(b, CredentialBinding):
                    self._established_vlm_bindings[sig] = b

        for ed_attr in ("editor", "simple_editor"):
            ed = getattr(agent, ed_attr, None)
            reg = getattr(ed, "registry", None)
            if reg is not None and hasattr(reg, "export_bound_origins"):
                exported = reg.export_bound_origins()
                if isinstance(exported, dict):
                    for sig, origin in exported.items():
                        self._established_editor_origins.setdefault(sig, origin)

    def _get_agent(self):
        from photoagent.providers import capture_credential_binding, inherited_vlm_bindings
        from photoagent.sub_agents.editor_registry import inherited_editor_origins

        if self._agent is None:
            from photoagent.agent import SimpleImageEditingAgent

            init_ov = deepcopy(self._init_config_overrides)
            init_key = (self._canonical_config_path(self.config_path), deepcopy(init_ov))
            with (
                inherited_vlm_bindings(self._established_vlm_bindings),
                inherited_editor_origins(self._established_editor_origins),
            ):
                self._agent = SimpleImageEditingAgent(
                    config_path=self.config_path,
                    config_overrides=init_ov,
                )
            self._agent_init_key = init_key
        if getattr(self, "_scene_vlm_agent_id", None) != id(self._agent):
            cfg = getattr(self._agent, "config", None) or {}
            perceiver_cfg = dict(cfg.get("perceiver") or {}) if isinstance(cfg, dict) else {}
            self._scene_vlm_agent_id = id(self._agent)
            with inherited_vlm_bindings(self._established_vlm_bindings):
                self._scene_vlm_binding = capture_credential_binding(perceiver_cfg)
            self._record_established_bindings(self._agent)
        return self._agent

    # Speed/quality tiers (second axis next to the gear): fast = 1 round, 1 candidate;
    # balanced = preset defaults; best = one extra round and 2 candidates edited in parallel.
    QUALITY_TIERS = {
        "fast": {"rounds": 1, "candidates": 1, "parallel": 1},
        "balanced": {},
        "best": {"extra_rounds": 1, "candidates": 2, "parallel": 2},
    }

    def _resolve_request_service(
        self,
        req_config_path: Optional[str],
        req_config_overrides: Optional[dict[str, Any]],
    ) -> "PhotoAgentService":
        """Enforce request-level ``config_path`` / ``config_overrides`` in an isolated service."""
        if req_config_overrides is not None and not isinstance(req_config_overrides, dict):
            raise TypeError("request.config_overrides must be a dict or None")
        req_ov = deepcopy(req_config_overrides) if req_config_overrides else None
        if req_config_path is None and req_ov is None:
            return self
        if not self._owns_agent:
            raise ValueError(
                "Cannot apply request-level config_path or config_overrides when "
                "PhotoAgentService uses an externally supplied agent."
            )
        if self._agent is not None:
            self._record_established_bindings(self._agent)
        base_norm_path = (
            self._agent_init_key[0]
            if self._agent_init_key is not None
            else self._canonical_config_path(self.config_path)
        )
        base_ov = (
            self._agent_init_key[1]
            if self._agent_init_key is not None
            else self._init_config_overrides
        )
        req_norm_path = (
            self._canonical_config_path(req_config_path)
            if req_config_path is not None
            else base_norm_path
        )
        same_path = req_norm_path == base_norm_path
        same_ov = req_ov is None or req_ov == base_ov
        if same_path and same_ov:
            return self
        if req_config_path is not None:
            eff_path = (
                req_config_path.strip() if isinstance(req_config_path, str) else req_config_path
            )
        elif self._agent_init_key is not None and self._agent_init_key[0] is not None:
            eff_path = self._agent_init_key[0]
        else:
            eff_path = self.config_path
        if same_path and base_ov and req_ov:
            from photoagent.config_loader import deep_merge

            eff_ov = deep_merge(base_ov, req_ov)
        elif same_path and base_ov and req_ov is None:
            eff_ov = deepcopy(base_ov)
        else:
            eff_ov = deepcopy(req_ov)
        return PhotoAgentService(
            config_path=eff_path,
            config_overrides=eff_ov,
            _inherited_vlm_bindings=self._established_vlm_bindings,
            _inherited_editor_origins=self._established_editor_origins,
        )

    def edit(self, request: EditRequest) -> EditResult:
        validate_options(request.max_steps, request.quality, request.style)
        target_svc = self._resolve_request_service(request.config_path, request.config_overrides)
        if target_svc is not self:
            delegated = replace(request, config_path=None, config_overrides=None)
            return target_svc.edit(delegated)
        from photoagent.providers import inherited_vlm_bindings
        from photoagent.sub_agents.editor_registry import inherited_editor_origins

        try:
            with (
                inherited_vlm_bindings(self._established_vlm_bindings),
                inherited_editor_origins(self._established_editor_origins),
            ):
                return self._edit(request)
        finally:
            if self._owns_agent and self._agent is not None:
                self._agent.clear_session()

    def _edit(self, request: EditRequest) -> EditResult:
        from photoagent import usage

        previous = None
        with usage.scope() as bucket:
            result = self._edit_once(request, request.gear)
            # Nothing improved (e.g. every bold edit changed people)? Try the next gentler gear
            # once instead of handing back the unchanged photo.
            if result.exit_kind == "unchanged_vetoed" and not result.needs_clarification:
                gear, spec, _ = self._gear_spec(request.gear)
                fb = (spec or {}).get("fallback_gear")
                if fb:
                    import logging

                    logging.getLogger(__name__).warning(
                        "No accepted edit with gear %s; retrying with gear %s", gear, fb
                    )
                    # The retry writes the same sidecar. Preserve the rejected pass separately.
                    previous = {"gear": gear, "holistic": result.holistic}
                    if result.sidecar_path:
                        try:
                            with open(result.sidecar_path, encoding="utf-8") as f:
                                previous["edit_summary"] = json.load(f).get("edit_summary")
                        except (OSError, ValueError):
                            pass
                    first_steps = result.trajectory or build_trajectory(
                        previous.get("edit_summary")
                    )
                    result = self._edit_once(request, fb)
                    result.fallback_gear = fb
                    for step in result.trajectory:
                        step["fallback_gear"] = fb
                    result.trajectory = first_steps + result.trajectory
            result.usage = bucket.summary()
        if result.raw_result is not None:
            result.raw_result["trajectory"] = result.trajectory
        if result.sidecar_path:  # keep cost / time next to the edit history
            from photoagent.result_serialization import atomic_write_json_safely

            try:
                if os.path.islink(result.sidecar_path):
                    raise ValueError("Refusing to follow symlink sidecar")
                with open(result.sidecar_path, encoding="utf-8") as f:
                    side = json.load(f)
                side["usage"] = result.usage
                side["trajectory"] = result.trajectory
                if result.fallback_gear:
                    side["fallback_gear"] = result.fallback_gear
                    side["previous_attempt"] = previous
                if result.style:
                    side["style"] = result.style
                if result.scene:
                    side["scene"] = result.scene
                side["exit_kind"] = result.exit_kind
                side["edits_applied"] = result.edits_applied
                if result.holistic:
                    side["holistic"] = result.holistic
                    h_final = result.holistic.get("final")
                    if h_final == "one-shot":
                        for row in side.get("edit_summary", {}).get("rounds", []):
                            if row.get("accepted"):
                                row.update(accepted=False, reverted=True)
                        side["n_rounds"] = 0
                        side["models_used"] = []
                    chosen = [r["editor"] for r in result.holistic["candidates"] if r.get("chosen")]
                    side["models_used"] = list(dict.fromkeys(chosen + side.get("models_used", [])))
                    if h_final in ("one-shot", "refined"):
                        if side.get("raw_initial_score") is not None:
                            side["refinement_raw_initial_score"] = side["raw_initial_score"]
                        if side.get("raw_final_score") is not None:
                            side["refinement_raw_final_score"] = side["raw_final_score"]
                        side["initial_score"] = result.initial_score
                        side["final_score"] = result.final_score
                        side["total_improvement"] = result.improvement
                        side["raw_initial_score"] = result.initial_score
                        side["raw_final_score"] = result.final_score
                atomic_write_json_safely(
                    result.sidecar_path, side, forbid_same_as=request.input_path
                )
            except (OSError, ValueError):
                pass
        return result

    def _gear_spec(self, gear_req):
        from photoagent.sub_agents.edit_gears import get_gear

        agent = self._get_agent()
        cfg = getattr(agent, "config", None) or {}
        gear = gear_req or str(cfg.get("default_gear") or "standard")
        gears_file = cfg.get("gears_file")
        if gears_file and not Path(gears_file).is_absolute():
            from photoagent.config_loader import REPO_ROOT

            gears_file = str(Path(REPO_ROOT) / gears_file)
        spec = get_gear(gear, path=gears_file or None)
        return spec["id"] if spec else "none", spec, gears_file or None

    def _edit_once(self, request: EditRequest, gear_req) -> EditResult:
        from photoagent.sub_agents.edit_gears import compose_profile_prompt

        agent = self._get_agent()
        # gear=None -> the preset's default (api: standard; paper: none =
        # autonomous, as in the paper)
        gear, spec, _ = self._gear_spec(gear_req)
        prompt, gear_hint, gear_over = compose_profile_prompt(request.prompt, spec)
        spec = spec or {}
        agent._session_gear = gear
        agent._session_forbid_ops = tuple(spec.get("forbid_ops") or ())
        blocked = tuple(spec.get("blocked_editors") or ())
        agent._session_blocked_editors = blocked
        judge = getattr(getattr(agent, "evaluator", None), "_pair_judge", None)
        if judge is not None:
            judge.allow_pose = bool(spec.get("allow_pose", False))
        tone_only = bool(spec.get("tone_only", False))
        for ed in (getattr(agent, "editor", None), getattr(agent, "simple_editor", None)):
            if ed is not None:
                ed.session_blocked_editors = blocked
                ed.session_tone_only = tone_only
        hint = request.perceiver_hint or gear_hint
        if request.perceiver_hint and gear_hint:
            hint = f"{gear_hint} {request.perceiver_hint}".strip()
        max_steps = request.max_steps
        if max_steps is None and gear_over.get("max_edit_rounds") is not None:
            max_steps = int(gear_over["max_edit_rounds"])

        from photoagent.sub_agents.execution_common import parse_strict_bool

        # --- social-media retouch: color style + one-shot holistic candidates -------
        cfg = getattr(agent, "config", None) or {}
        retouch = (cfg.get("retouch") or {}) if isinstance(cfg, dict) else {}
        retouch_enabled = parse_strict_bool(retouch.get("enable"), default=False)
        use_scene_recipes = parse_strict_bool(retouch.get("use_scene_recipes"), default=True)
        holistic_img, holistic_report, style_name, orig_img = None, [], None, None
        agent_input = request.input_path
        scene_name = None
        if retouch_enabled and (gear != "none" or request.style):
            style_name = (request.style or retouch.get("style") or "auto").strip()
        if not request.style:
            validate_style(style_name)
        tier = self.QUALITY_TIERS[request.quality or "balanced"]
        if request.max_steps is None:
            if "rounds" in tier:
                max_steps = tier["rounds"]
            elif "extra_rounds" in tier:
                base = max_steps if max_steps is not None else cfg.get("max_edit_rounds")
                if base is not None:
                    validate_max_steps(base)
                    max_steps = min(20, base + tier["extra_rounds"])
        validate_max_steps(max_steps if max_steps is not None else cfg.get("max_edit_rounds"))
        from photoagent.result_serialization import sidecar_path_for
        from photoagent.validation import save_image_safely, validate_safe_output_path

        validate_safe_output_path(request.input_path, request.output_path)
        validate_safe_output_path(request.input_path, sidecar_path_for(request.output_path))
        Path(request.output_path).parent.mkdir(parents=True, exist_ok=True)
        recipes = gear != "none" and use_scene_recipes
        holistic = retouch_enabled and (gear in (retouch.get("holistic_gears") or []))
        if style_name and (recipes or holistic or style_name != "none"):
            from PIL import Image as _Image
            from PIL import ImageOps

            from photoagent import retouch as rt

            allow_api = self._effective_allow_api(agent, cfg, parse_strict_bool)
            with _Image.open(request.input_path) as _im:
                orig_img = ImageOps.exif_transpose(_im).convert("RGB")
            styles = rt.load_styles()
            if recipes or style_name == "auto":
                scenes = rt.load_scenes()
                from photoagent.providers import VLMClient

                perceiver_cfg = dict(cfg.get("perceiver") or {})
                perceiver_vlm = (
                    getattr(getattr(agent, "planner", None), "api_client", None)
                    or getattr(getattr(agent, "perceiver", None), "api_client", None)
                )
                scene_kwargs = {"allow_api": allow_api}
                if isinstance(perceiver_vlm, VLMClient):
                    scene_kwargs["vlm_client"] = perceiver_vlm
                elif getattr(self, "_scene_vlm_binding", None) is not None:
                    scene_kwargs["credential_binding"] = self._scene_vlm_binding
                scene_name, auto_style = rt.choose_scene_and_style(
                    orig_img,
                    perceiver_cfg,
                    styles,
                    scenes,
                    **scene_kwargs,
                )
                if style_name == "auto":
                    style_name = auto_style
            if recipes and scene_name in scenes:
                prompt = f"{prompt} {scenes[scene_name]['prompt']}".strip()
            if style_name not in ("none", "") and style_name in styles:
                prompt = f"{prompt or ''} {styles[style_name]['prompt']}".strip()
            elif style_name not in ("none", ""):
                raise ValueError(
                    f"unknown style {style_name!r}; choose from: auto, none, {', '.join(styles)}"
                )
            if holistic:
                holistic_img, holistic_report = rt.holistic_pass(
                    orig_img, prompt, list((cfg.get("editor") or {}).get("exec_editors") or []),
                    agent.evaluator,
                    list(retouch.get("holistic_editors") or []),
                    allow_api=allow_api,
                    editor=getattr(agent, "editor", None),
                    blocked_editors=blocked,
                    root_config=cfg if isinstance(cfg, dict) else None,
                )
                if holistic_img is not None:
                    agent_input = self._safe_holistic_path(
                        request.input_path, request.output_path
                    )
                    save_image_safely(holistic_img, agent_input, input_path=request.input_path)

        saved = {}
        if tier and isinstance(cfg, dict):
            for key, val in (("topk_simulation", tier.get("candidates")),
                             ("topk_mcts", tier.get("candidates")),
                             ("max_parallel_edits", tier.get("parallel"))):
                if val is not None:
                    saved[key] = cfg.get(key)
                    cfg[key] = val
        # Keep the unexpanded request separate from planning guidance. A holistic
        # winner is a starting point for refinement, never the original for drift.
        agent._session_raw_prompt = request.prompt or ""
        agent._session_style = style_name
        agent._session_holistic_original = orig_img if holistic_img is not None else None
        agent._session_original_input_path = request.input_path
        try:
            raw = agent.edit_image_with_instructions(
                input_path=agent_input,
                output_path=request.output_path,
                max_steps=max_steps,
                user_prompt=prompt,
                perceiver_hint=hint,
                interactive_clarify=request.interactive_clarify,
            )
        finally:
            agent._session_raw_prompt = None
            agent._session_style = None
            agent._session_holistic_original = None
            agent._session_original_input_path = None
            for key, val in saved.items():
                if val is None:
                    cfg.pop(key, None)
                else:
                    cfg[key] = val
        result = EditResult.from_agent_result(request, raw)
        if not result.trajectory and result.sidecar_path and "edit_summary" not in (raw or {}):
            try:
                with open(result.sidecar_path, encoding="utf-8") as f:
                    result.trajectory = build_trajectory(json.load(f).get("edit_summary"))
            except (OSError, ValueError):
                pass
        result.style = style_name
        result.scene = scene_name
        if orig_img is not None and holistic_img is not None:
            result = self._pick_final(agent, request, result, orig_img, holistic_img,
                                      holistic_report, prompt)
        elif holistic_report:
            result.holistic = {"candidates": holistic_report, "final": "agent"}
        return result

    @staticmethod
    def _pick_final(agent, request, result, orig_img, holistic_img, report, prompt):
        """Agent refined the one-shot result; compare both against the ORIGINAL photo and
        keep the better faithful one (scores are reported relative to the original)."""
        from PIL import Image as _Image

        from photoagent.sub_agents.image_edit_utils import restore_resolution

        ev = agent.evaluator
        base = float(ev.score(orig_img)["overall_score"])
        h_score = max((r.get("score") or 0.0) for r in report if r.get("chosen"))

        refined = None
        winner, score, use_refined = holistic_img, h_score, False
        if result.edits_applied:
            with _Image.open(request.output_path) as _im:
                refined = _im.convert("RGB")
            # The built-in agent already compared the retained prefix to orig_img.
            checked = (result.raw_result or {}).get("original_pairwise")
            if checked:
                refined_score = result.final_score
                faithful = checked["faithful"]
            else:
                detail = ev.score(refined, before_image=orig_img, instruction=prompt)
                refined_score = float(detail["overall_score"])
                faithful = (getattr(ev, "last_pairwise_verdict", {}) or {}).get("faithful", False)
            if faithful and refined_score >= h_score:
                winner, score, use_refined = refined, refined_score, True
        target_aspect = use_refined and (result.raw_result or {}).get("preserve_aspect")
        if not target_aspect and agent.config.get("restore_resolution", True):
            winner = restore_resolution(winner, orig_img)
        if not use_refined or winner is not refined:
            from photoagent.validation import save_image_safely

            save_image_safely(winner, request.output_path, input_path=request.input_path)
        result.success = True
        result.error = None
        result.initial_score = base
        result.final_score = score
        result.improvement = score - base
        result.edits_applied = 1 + (result.edits_applied if use_refined else 0)
        if result.raw_result is not None:
            if result.raw_result.get("raw_initial_score") is not None:
                result.raw_result["refinement_raw_initial_score"] = result.raw_result[
                    "raw_initial_score"
                ]
            if result.raw_result.get("raw_final_score") is not None:
                result.raw_result["refinement_raw_final_score"] = result.raw_result[
                    "raw_final_score"
                ]
            result.raw_result.update(
                success=True, error=None, exit_kind="edited",
                initial_score=base, final_score=score, improvement=result.improvement,
                raw_initial_score=base, raw_final_score=score,
                edits_applied=result.edits_applied, final_image=winner,
            )
        if not use_refined:
            for step in result.trajectory:
                if step["status"] == "kept":
                    step["status"] = "reverted"
        chosen = next(r["editor"] for r in report if r.get("chosen"))
        result.trajectory.insert(0, decision_step(0, "retouch", chosen, "holistic", h_score - base))
        result.holistic = {"candidates": report, "final": "refined" if use_refined else "one-shot"}
        return result

    @staticmethod
    def _effective_allow_api(agent: Any, cfg: Any, parse_strict_bool: Callable[..., bool]) -> bool:
        if parse_strict_bool(os.getenv("PHOTOAGENT_API_OFFLINE"), default=False):
            return False
        if isinstance(cfg, dict):
            root_routing = cfg.get("routing")
            if isinstance(root_routing, dict) and "allow_api" in root_routing:
                if not parse_strict_bool(root_routing.get("allow_api"), default=True):
                    return False
            ed_cfg = cfg.get("editor")
            ed_routing = ed_cfg.get("routing") if isinstance(ed_cfg, dict) else None
            if isinstance(ed_routing, dict) and "allow_api" in ed_routing:
                if not parse_strict_bool(ed_routing.get("allow_api"), default=True):
                    return False
        editor_obj = getattr(agent, "editor", None)
        if editor_obj is not None and hasattr(editor_obj, "_is_api_allowed"):
            return bool(editor_obj._is_api_allowed())
        return True

    @staticmethod
    def _safe_holistic_path(input_path: str, output_path: str) -> str:
        """Pick a sibling holistic intermediate path that cannot collide with input/output."""
        import uuid

        from photoagent.validation import validate_safe_output_path

        stem = os.path.splitext(output_path)[0]
        candidate = f"{stem}.holistic.png"
        try:
            validate_safe_output_path(input_path, candidate)
            if os.path.realpath(candidate) != os.path.realpath(output_path):
                return candidate
        except ValueError:
            pass
        for _ in range(16):
            alt = f"{stem}.holistic.{uuid.uuid4().hex[:8]}.png"
            try:
                validate_safe_output_path(input_path, alt)
                if not os.path.exists(alt) and not os.path.islink(alt):
                    return alt
            except ValueError:
                continue
        raise ValueError("Unable to allocate a safe holistic intermediate path")

    @staticmethod
    def _save_image_safely(image: Any, dest_path: str) -> None:
        """Delegate to the single consolidated atomic image writer in validation."""
        from photoagent.validation import save_image_safely

        save_image_safely(image, dest_path)

    def batch(
        self, request: BatchRequest, *,
        progress: Optional[Callable[[int, int, Path], None]] = None,
    ) -> BatchResult:
        target_svc = self._resolve_request_service(request.config_path, request.config_overrides)
        if target_svc is not self:
            delegated = replace(request, config_path=None, config_overrides=None)
            return target_svc.batch(delegated, progress=progress)
        in_dir = Path(request.input_dir)
        out_dir = Path(request.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not in_dir.is_dir():
            raise FileNotFoundError(f"input_dir not found: {in_dir}")

        result = BatchResult(input_dir=str(in_dir), output_dir=str(out_dir))
        files = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in set(request.extensions)])
        if not files:
            raise FileNotFoundError("no images found")

        for index, src in enumerate(files, 1):
            if progress:
                progress(index, len(files), src)
            dst = out_dir / src.name
            edit_req = EditRequest(
                input_path=str(src),
                output_path=str(dst),
                prompt=request.instruction,
                gear=request.gear,
                config_path=request.config_path,
                config_overrides=request.config_overrides,
            )
            try:
                edit_res = self.edit(edit_req)
                result.items.append(
                    BatchItemResult(
                        input_path=str(src),
                        output_path=str(dst),
                        success=edit_res.success,
                        error=edit_res.error,
                        edit=edit_res,
                    )
                )
            except Exception as e:
                from photoagent.errors import describe_user_error

                result.items.append(
                    BatchItemResult(
                        input_path=str(src),
                        output_path=str(dst),
                        success=False,
                        error=describe_user_error(e) or str(e),
                    )
                )
        return result
