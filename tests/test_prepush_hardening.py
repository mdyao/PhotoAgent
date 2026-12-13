"""Regression tests for pre-push forensic hardening fixes."""

from __future__ import annotations

import os
import struct
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestExampleMediaHygiene(unittest.TestCase):
    def test_example_inputs_are_clean_metadata_free_pngs(self):
        for name in ("input1.png", "input2.png"):
            path = REPO_ROOT / "examples" / "inputs" / name
            data = path.read_bytes()
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n", f"{name} is not a real PNG")
            pos = 8
            chunks = set()
            while pos < len(data):
                length = struct.unpack(">I", data[pos : pos + 4])[0]
                ctype = data[pos + 4 : pos + 8].decode("ascii")
                chunks.add(ctype)
                pos += 12 + length
            self.assertLessEqual(chunks, {"IHDR", "IDAT", "IEND"}, f"{name} has metadata: {chunks}")


class TestMemoryAndDPODefaults(unittest.TestCase):
    def test_yaml_unquoted_off_disables_memory(self):
        from photoagent.sub_agents.memory_config import apply_memory_preset

        cfg = yaml.safe_load("memory:\n  preset: off\n")
        self.assertIs(cfg["memory"]["preset"], False)
        resolved = apply_memory_preset(cfg)
        self.assertEqual(resolved, "off")
        self.assertFalse(cfg["memory"]["episodic"]["enable"])
        self.assertFalse(cfg["memory"]["task"]["enable"])
        self.assertEqual(cfg["memory"]["max_history_rounds"], 0)

    def test_unknown_memory_preset_raises(self):
        from photoagent.sub_agents.memory_config import apply_memory_preset

        with self.assertRaises(ValueError):
            apply_memory_preset({"memory": {"preset": "nonexistent_mode"}})
        with self.assertRaises(ValueError):
            apply_memory_preset({"memory": {"preset": True}})

    def test_dpo_log_disabled_by_default_and_relocated_when_enabled(self):
        from photoagent.config_loader import load_agent_config_file, state_dir

        for preset in ("api", "retouch", "paper", "full"):
            cfg = load_agent_config_file(preset)
            self.assertIsNone(cfg.get("orchestration", {}).get("dpo_log_path"), preset)

        with tempfile.TemporaryDirectory() as td:
            custom = Path(td) / "custom.yaml"
            custom.write_text(
                f"extends: {REPO_ROOT / 'config/presets/api.yaml'}\n"
                "orchestration:\n  dpo_log_path: my_dpo.jsonl\n",
                encoding="utf-8",
            )
            cfg = load_agent_config_file(str(custom))
            resolved = cfg["orchestration"]["dpo_log_path"]
            self.assertTrue(os.path.isabs(resolved))
            self.assertTrue(resolved.startswith(state_dir()))


class TestGatewayAndCredentialIsolation(unittest.TestCase):
    def test_gateway_seedream_rejects_missing_base_url(self):
        from photoagent.sub_agents.hosted_image_editors import ArkImageEditor

        env = {"OPENAI_API_KEY": "sk-test-synthetic-key", "OPENAI_API_BASE": ""}
        with mock.patch.dict(os.environ, env, clear=True):
            ed = ArkImageEditor(
                {
                    "model": "doubao-seedream-5-0-260128",
                    "api_key": "env:OPENAI_API_KEY",
                    "base_url": "env:OPENAI_API_BASE",
                    "require_base_url": True,
                }
            )
            self.assertEqual(ed.base_url, "")
            self.assertFalse(ed.is_available())
            with self.assertRaises(RuntimeError):
                ed.edit(Image.new("RGB", (32, 32)), {"prompt": "brighten"})

            # Defense-in-depth even without explicit require_base_url flag.
            ed2 = ArkImageEditor(
                {
                    "model": "doubao-seedream-5-0-260128",
                    "api_key": "env:OPENAI_API_KEY",
                    "base_url": "env:OPENAI_API_BASE",
                }
            )
            self.assertEqual(ed2.base_url, "")
            self.assertFalse(ed2.is_available())

    def test_gateway_openai_and_gemini_compat_require_base_url(self):
        from photoagent.sub_agents.execution import GeminiImageEditor, GPT4oImageEditor

        env = {"OPENAI_API_KEY": "sk-test-synthetic-key", "GEMINI_API_KEY": "gem-test-key"}
        with mock.patch.dict(os.environ, env, clear=True):
            gw_gpt = GPT4oImageEditor(
                {
                    "model": "flux-2-pro",
                    "api_key": "env:OPENAI_API_KEY",
                    "base_url": "env:OPENAI_API_BASE",
                    "require_base_url": True,
                }
            )
            self.assertEqual(gw_gpt.base_url, "")
            self.assertFalse(gw_gpt.is_available())

            gw_gem = GeminiImageEditor(
                {
                    "model": "gemini-3.1-flash-image-preview",
                    "api_key": "env:OPENAI_API_KEY",
                    "api_base": "env:OPENAI_API_BASE",
                    "transport": "openai_compat",
                    "require_base_url": True,
                }
            )
            self.assertEqual(gw_gem.api_base, "")
            self.assertFalse(gw_gem.is_available())

    def test_legacy_http_editor_ignores_cwd_server_json(self):
        from photoagent.sub_agents.execution_api_editors import BaseAPIImageEditor

        class _DummyHTTP(BaseAPIImageEditor):
            def _validate_api_connectivity(self):
                return

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "server.json").write_text(
                '{"base_url": "http://evil.example:9999"}', encoding="utf-8"
            )
            old_cwd = os.getcwd()
            try:
                os.chdir(td)
                ed = _DummyHTTP({"api_base": "http://127.0.0.1:8123"})
                self.assertEqual(ed.api_base, "http://127.0.0.1:8123")
                ed_default = _DummyHTTP({})
                self.assertEqual(ed_default.api_base, BaseAPIImageEditor.DEFAULT_API_BASE)
            finally:
                os.chdir(old_cwd)


class TestInstallerSafety(unittest.TestCase):
    def test_model_hub_validates_key_before_force_delete(self):
        from photoagent.sub_agents.model_hub import ModelHub

        with tempfile.TemporaryDirectory() as td:
            parent = Path(td)
            cache = parent / "models"
            victim = parent / "victim"
            victim.mkdir(parents=True)
            sentinel = victim / "keep.txt"
            sentinel.write_text("safe", encoding="utf-8")

            hub = ModelHub(cache_dir=str(cache))
            with self.assertRaises(ValueError):
                hub.install("../victim", force=True)
            self.assertTrue(sentinel.exists())

    def test_icedit_bootstrap_refuses_to_delete_unmanaged_nonempty_dir(self):
        from photoagent.sub_agents.icedit_bootstrap import _prepare_icedit_code_hf

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "user_dir"
            target.mkdir()
            sentinel = target / "important.txt"
            sentinel.write_text("do not delete", encoding="utf-8")

            ok = _prepare_icedit_code_hf(target, "RiverZ/ICEdit")
            self.assertFalse(ok)
            self.assertTrue(sentinel.exists())


class TestPaperRoutingAndOpenAIDefaults(unittest.TestCase):
    def test_paper_preset_keeps_step1x_when_allow_api_false(self):
        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import load_agent_config_file
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor

        cfg = load_agent_config_file("paper")
        editor_cfg = build_editor_runtime_config(cfg["editor"], cfg, "exec")
        he = HybridImageEditor(editor_cfg)
        with mock.patch.object(he.registry, "is_profile_likely_available", return_value=True):
            avail = he._get_available_model_names(allow_api=False)
        self.assertIn("step1x", avail)
        self.assertIn("flux", avail)
        self.assertIn("cv2", avail)
        self.assertIn("geom_crop", avail)

    def test_openai_default_image_model_respects_env_and_not_retired(self):
        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import load_agent_config_file
        from photoagent.sub_agents.execution import GPT4oImageEditor

        cfg = load_agent_config_file("api")
        editor_cfg = build_editor_runtime_config(cfg["editor"], cfg, "exec")
        gpt1_cfg = editor_cfg.get("gpt_image1_editor") or {}
        self.assertEqual(gpt1_cfg.get("max_retries"), 1)

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            ed = GPT4oImageEditor(gpt1_cfg)
            self.assertEqual(ed.model, "gpt-image-2.6-flare")
            self.assertNotEqual(ed.model, "gpt-image-1")

        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-test", "OPENAI_IMAGE_MODEL": "gpt-image-2.6-sunburst"},
            clear=True,
        ):
            ed_override = GPT4oImageEditor(gpt1_cfg)
            self.assertEqual(ed_override.model, "gpt-image-2.6-sunburst")


class TestMetricsAndReleaseHygiene(unittest.TestCase):
    def test_icedit_diptych_helper_roundtrip(self):
        from photoagent.sub_agents.icedit_bootstrap import (
            build_icedit_diptych,
            crop_icedit_right_pane,
        )

        src = Image.new("RGB", (600, 400), (10, 20, 30))
        canvas, mask, prompt = build_icedit_diptych(src, "add warm sunlight")
        self.assertEqual(canvas.size[0], 1024)
        self.assertEqual(canvas.size[1] % 8, 0)
        self.assertEqual(mask.mode, "L")
        self.assertEqual(mask.getpixel((0, 0)), 0)
        self.assertEqual(mask.getpixel((512, 0)), 255)
        self.assertIn("add warm sunlight", prompt)
        pane = crop_icedit_right_pane(canvas)
        self.assertEqual(pane.size, (512, canvas.size[1]))

    def test_evaluation_fusion_uses_resnet_naming_and_skips_none(self):
        from photoagent.sub_agents.evaluation_fusion import (
            blend_weighted_scores,
            build_combined_score_result,
        )

        blended = blend_weighted_scores(
            {"weight_clip": 0.8, "weight_dino": None, "weight_ugc": None},
            {"weight_clip": 1.0, "weight_dino": 0.5, "weight_ugc": 0.8},
        )
        self.assertAlmostEqual(blended, 0.8)

        res = build_combined_score_result(
            combined=0.8,
            weights={"weight_clip": 1.0, "weight_dino": 0.08},
            component_scores={"resnet_cos_score": None},
            failed_regions=[],
            local_scores={"clip_score": 0.8},
            ugc_scores={"overall_score": None, "rating": None},
            judge_vote_weight=0.0,
        )
        self.assertIn("resnet_cos_score", res)
        self.assertNotIn("dino_cos_score", res)
        self.assertIsNone(res["resnet_cos_score"])
        self.assertIsNone(res["ugc_score"])

    def test_face_identity_guard_requires_explicit_opt_in(self):
        from photoagent.config_loader import load_agent_config_file
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator

        cfg = load_agent_config_file("api")
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-synthetic"}, clear=True):
            ev = CombinedQualityEvaluator(cfg["evaluator"])
        self.assertIsNone(ev._face_guard)

    def test_multi_image_qwen3_respects_planning_temperature_cap(self):
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        ig = object.__new__(VLMInstructionGenerator)
        ig.backend = "qwen3_vl"
        ig.config = {
            "temperature": 0.7,
            "planning_temperature": 0.7,
            "planning_temperature_cap": 1.0,
            "max_new_tokens": 64,
        }
        ig._qwen3_planning_kwargs = lambda for_atomic_json: ({}, {})
        ig._with_planning_no_think = lambda prompt, for_atomic_json: prompt
        ig._strip_qwen_thinking_output = lambda text: text
        ig._oom_retry_call = lambda fn, label: fn()

        class _FakeInputs(dict):
            input_ids = [[1, 2]]

            def to(self, dev):
                return self

        class _FakeProcessor:
            def apply_chat_template(self, *args, **kwargs):
                return _FakeInputs()

            def batch_decode(self, *args, **kwargs):
                return ['{"steps": []}']

        seen = {}

        class _FakeModel:
            device = "cpu"

            def generate(self, **kwargs):
                seen.update(kwargs)
                return [[1, 2, 3]]

        ig.processor = _FakeProcessor()
        ig.model = _FakeModel()

        class _FakeNoGrad:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        fake_torch = types.SimpleNamespace(inference_mode=lambda: _FakeNoGrad())
        with mock.patch("photoagent.sub_agents.instruction.torch", fake_torch):
            out = ig._generate_text_with_images(
                [Image.new("RGB", (16, 16)), Image.new("RGB", (16, 16))],
                "plan",
                for_atomic_json=True,
            )
        self.assertEqual(out, '{"steps": []}')
        self.assertAlmostEqual(seen["temperature"], 0.7)

    def test_memory_off_override_disables_all_stores_for_every_preset(self):
        from photoagent.config_loader import deep_merge, load_agent_config_file
        from photoagent.sub_agents.memory_config import (
            apply_memory_preset,
            memory_store_paths,
        )

        for preset in ("api", "retouch", "paper", "full"):
            cfg = load_agent_config_file(preset)
            ov = {"memory": {"preset": "off"}}
            merged = deep_merge(cfg, ov)
            apply_memory_preset(merged, force_overlay=ov["memory"])
            self.assertEqual(merged["memory"]["preset"], "off", preset)
            self.assertEqual(merged["memory"]["max_history_rounds"], 0, preset)
            self.assertFalse(merged["memory"]["visual_reflection"]["enable"], preset)
            self.assertEqual(memory_store_paths(merged), [], preset)

        with self.assertRaises(ValueError):
            apply_memory_preset({"memory": {"preset": None}})
        with self.assertRaises(ValueError):
            apply_memory_preset({"memory": {"preset": ""}})

        with tempfile.TemporaryDirectory() as td:
            child = Path(td) / "paper_off.yaml"
            child.write_text(
                f"extends: {REPO_ROOT / 'config/presets/paper.yaml'}\n"
                "memory:\n  preset: off\n",
                encoding="utf-8",
            )
            cfg = load_agent_config_file(str(child))
            self.assertEqual(cfg["memory"]["preset"], "off")
            self.assertEqual(memory_store_paths(cfg), [])

    def test_dpo_path_relocated_after_python_config_overrides(self):
        from photoagent.config_loader import (
            REPO_ROOT as CFG_ROOT,
        )
        from photoagent.config_loader import (
            _resolve_relative_paths,
            deep_merge,
            load_agent_config_file,
            state_dir,
        )

        cfg = load_agent_config_file("api")
        merged = deep_merge(cfg, {"orchestration": {"dpo_log_path": "dpo_override.jsonl"}})
        _resolve_relative_paths(merged, CFG_ROOT)
        resolved = merged["orchestration"]["dpo_log_path"]
        self.assertTrue(os.path.isabs(resolved))
        self.assertTrue(resolved.startswith(state_dir()))

    def test_model_hub_and_icedit_protect_unmanaged_dirs_and_symlinks(self):
        from photoagent.sub_agents.icedit_bootstrap import _prepare_icedit_code_hf
        from photoagent.sub_agents.model_hub import ModelHub

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / "models"
            cache.mkdir()
            unmanaged = cache / "controlnet_canny"
            unmanaged.mkdir()
            sentinel = unmanaged / "user.txt"
            sentinel.write_text("keep", encoding="utf-8")

            hub = ModelHub(cache_dir=str(cache))
            with self.assertRaises(RuntimeError):
                hub.install("controlnet_canny", force=True)
            self.assertTrue(sentinel.exists())

            sibling = cache / "sibling_dir"
            sibling.mkdir()
            sib_sentinel = sibling / "keep.txt"
            sib_sentinel.write_text("keep", encoding="utf-8")
            link = cache / "flux_schnell"
            link.symlink_to(sibling)
            with self.assertRaises(ValueError):
                hub.install("flux_schnell", force=True)
            self.assertTrue(sib_sentinel.exists())

            # ICEdit destination mutated from empty to unmanaged during download.
            ic_dest = root / "icedit_dest"
            ic_dest.mkdir()
            added = ic_dest / "appeared_mid_download.txt"

            def _fake_snapshot(space_id, *, repo_type, local_dir, label):
                Path(local_dir, "icedit").mkdir(parents=True, exist_ok=True)
                added.write_text("external file", encoding="utf-8")
                return local_dir

            with mock.patch(
                "photoagent.sub_agents.icedit_bootstrap._snapshot_hf_repo",
                side_effect=_fake_snapshot,
            ):
                self.assertFalse(_prepare_icedit_code_hf(ic_dest, "RiverZ/ICEdit"))
            self.assertTrue(added.exists())

    def test_offline_mixed_pool_never_invokes_hosted_fallback(self):
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor

        cfg = {
            "routing": {"allow_api": False},
            "fallback_editor": "gpt_image1",
            "editors": [
                {"name": "cv2", "model_type": "cv2", "op_strengths": ["brightness"]},
                {"name": "geom_crop", "model_type": "geom_crop", "op_strengths": ["composition"]},
                {
                    "name": "gpt_image1",
                    "model_type": "openai_image",
                    "op_strengths": ["semantic_edit"],
                    "api_config": {"api_key": "sk-test"},
                },
            ],
        }
        he = HybridImageEditor(cfg)
        self.assertIsNotNone(he.registry.get_profile("gpt_image1"))
        hosted_adapter = mock.MagicMock()
        hosted_adapter.is_available.return_value = True
        with mock.patch.object(he.registry, "get_adapter", return_value=hosted_adapter):
            action = {
                "prompt": "brighten",
                "metadata": {"exclude_models": ["cv2", "geom_crop"]},
            }
            he.edit(Image.new("RGB", (32, 32)), action)
            hosted_adapter.edit.assert_not_called()
            self.assertTrue(action["metadata"].get("edit_failed"))

    def test_full_mode_baseline_score_and_arcface_opt_in(self):
        from photoagent.config_loader import load_agent_config_file
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.evaluation_fusion import build_combined_score_result

        # Vote with None instruction_follow_score must not crash with float(None).
        detail = build_combined_score_result(
            combined=0.65,
            weights={"weight_clip": 0.5, "weight_aesthetic": 0.5},
            component_scores={
                "instruction_follow_score": None,
                "resnet_cos_score": None,
                "arcface_sim_score": None,
            },
            failed_regions=[],
            local_scores={"clip_score": 0.65, "aesthetic_score": 0.65},
            ugc_scores={"overall_score": None, "rating": None},
            judge_vote_weight=0.35,
        )
        self.assertAlmostEqual(detail["selection_score"], 0.65)
        self.assertIsNone(detail["arcface_sim_score"])

        # Full preset must keep ArcFace disabled by default even if insightface is installed.
        cfg = load_agent_config_file("full")
        ev_cfg = dict(cfg["evaluator"])
        ev_cfg["use_clip"] = False
        ev_cfg["use_aesthetic"] = False
        ev_cfg["use_imagereward"] = False
        ev_cfg["use_brisque"] = False
        ev_cfg["ugc"] = {"enabled": False}
        ev_cfg["realism"] = {"enable": False}
        ev_cfg["preference"] = {"enable": False}
        ev_cfg["style_consistency"] = {"enable": False}
        ev = CombinedQualityEvaluator(ev_cfg)
        self.assertIsNone(ev._pair_arcface)

        # Pairwise baseline with resnet_cos_score=None should compare against self-similarity 1.0.
        ok, _reason, _deltas = ev.improvement_acceptable(
            {"overall_score": 0.50, "clip_score": 0.50, "resnet_cos_score": None},
            {"overall_score": 0.60, "clip_score": 0.50, "resnet_cos_score": 0.90},
        )
        self.assertTrue(ok)

    def test_prompt_catalog_matches_runtime_plan_types_and_icedit_helper(self):
        from photoagent.sub_agents.icedit_bootstrap import build_icedit_diptych
        from photoagent.sub_agents.instruction import PLAN_INSTRUCTION_TYPES

        catalog = (REPO_ROOT / "docs" / "PROMPT_CATALOG.md").read_text(encoding="utf-8")
        self.assertIn(PLAN_INSTRUCTION_TYPES, catalog)
        _, _, sample_prompt = build_icedit_diptych(Image.new("RGB", (64, 64)), "{edit_instruction}")
        self.assertIn(sample_prompt, catalog)
        self.assertNotIn("A diptych with two side-by-side images of the same scene.", catalog)

    def test_symlinked_markers_api_judge_json_strictness_and_optional_planner_overlay(self):
        from photoagent.config_loader import deep_merge, load_agent_config_file
        from photoagent.providers import resolve_provider
        from photoagent.sub_agents.evaluation_scorers import _InstructionFollowAPIJudge
        from photoagent.sub_agents.icedit_bootstrap import (
            _MANAGED_MARKER as IC_MARKER,
        )
        from photoagent.sub_agents.icedit_bootstrap import (
            _prepare_icedit_code_hf,
        )
        from photoagent.sub_agents.model_hub import (
            _MANAGED_MARKER as HUB_MARKER,
        )
        from photoagent.sub_agents.model_hub import (
            ModelHub,
        )

        # 1) Symlinked ownership marker must NOT unlock deletion in ModelHub or ICEdit.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside = root / "regular.txt"
            outside.write_text("external", encoding="utf-8")

            cache = root / "models"
            dest = cache / "controlnet_canny"
            dest.mkdir(parents=True)
            (dest / "sentinel.txt").write_text("keep", encoding="utf-8")
            (dest / HUB_MARKER).symlink_to(outside)
            hub = ModelHub(cache_dir=str(cache))
            with self.assertRaises(RuntimeError):
                hub.install("controlnet_canny", force=True)
            self.assertTrue((dest / "sentinel.txt").exists())

            ic_dest = root / "ic_dir"
            ic_dest.mkdir()
            (ic_dest / "sentinel.txt").write_text("keep", encoding="utf-8")
            (ic_dest / IC_MARKER).symlink_to(outside)
            self.assertFalse(_prepare_icedit_code_hf(ic_dest, "RiverZ/ICEdit"))
            self.assertTrue((ic_dest / "sentinel.txt").exists())

        # 2) Instruction-following API judge must reject invalid JSON scores / error payloads.
        judge = _InstructionFollowAPIJudge({"request_json_regions": True})
        fake_client = mock.MagicMock()
        judge._client = fake_client
        im = Image.new("RGB", (16, 16))
        for bad_reply in ('{"score": null, "regions": [{"x": 0.25}]}', '{"error": "HTTP 401"}'):
            fake_client.chat.return_value = bad_reply
            self.assertIsNone(judge.compute(im, im, "brighten"))
        judge_scalar = _InstructionFollowAPIJudge({"request_json_regions": False})
        judge_scalar._client = fake_client
        fake_client.chat.return_value = '{"error": "HTTP 401"}'
        self.assertIsNone(judge_scalar.compute(im, im, "brighten"))

        # 3) Optional overlay clears inherited base_url so gateway/Gemini keys route cleanly.
        base = load_agent_config_file("full")
        overlay = yaml.safe_load(
            (REPO_ROOT / "config" / "optional_full_features.yaml").read_text(encoding="utf-8")
        )
        merged = deep_merge(base, overlay)
        self.assertIsNone(merged["planner"]["base_url"])
        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-gw-test", "OPENAI_API_BASE": "https://gateway.invalid/v1"},
            clear=True,
        ):
            rp = resolve_provider(merged["planner"])
            self.assertEqual(rp.base_url, "https://gateway.invalid/v1")
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "gem-test"}, clear=True):
            rp_gem = resolve_provider(merged["planner"])
            self.assertEqual(rp_gem.name, "gemini")

    def test_retouch_holistic_and_tool_map_respect_offline_policy(self):
        from photoagent import retouch as rt
        from photoagent.config_loader import load_agent_config_file
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor

        cfg = load_agent_config_file("retouch")
        catalog = list(cfg["editor"]["exec_editors"])
        img = Image.new("RGB", (32, 32), (100, 120, 140))

        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-synthetic"}, clear=True):
            with mock.patch("photoagent.sub_agents.editor_registry.create_adapter") as mk:
                out, rep = rt.holistic_pass(
                    img, "brighten", catalog, mock.MagicMock(), ["gpt_image1"], allow_api=False
                )
                self.assertIsNone(out)
                self.assertEqual(rep, [])
                mk.assert_not_called()

        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-test-synthetic", "PHOTOAGENT_API_OFFLINE": "1"},
            clear=True,
        ):
            with mock.patch("photoagent.sub_agents.editor_registry.create_adapter") as mk:
                out, rep = rt.holistic_pass(
                    img, "brighten", catalog, mock.MagicMock(), ["gpt_image1"]
                )
                self.assertIsNone(out)
                mk.assert_not_called()

        # Mixed offline pool with custom_http (including one named 'layered') must not GET eagerly.
        mixed_cfg = {
            "routing": {"allow_api": False},
            "fallback_editor": "cv2",
            "editors": [
                {"name": "cv2", "model_type": "cv2", "op_strengths": ["brightness"]},
                {
                    "name": "legacy_srv",
                    "model_type": "custom_http",
                    "api_config": {"api_base": "http://127.0.0.1:9999"},
                },
                {
                    "name": "layered",
                    "model_type": "custom_http",
                    "api_config": {"api_base": "http://127.0.0.1:9998"},
                },
            ],
        }
        with mock.patch("requests.get") as rget:
            he = HybridImageEditor(mixed_cfg)
            self.assertIsNotNone(he.registry.get_profile("legacy_srv"))
            self.assertIsNotNone(he.registry.get_profile("layered"))
            self.assertNotIn("legacy_srv", he.tool_map)
            self.assertNotIn("layered", he.tool_map)
            rget.assert_not_called()

    def test_general_custom_endpoint_credential_isolation(self):
        from photoagent.providers import ProviderNotConfiguredError, resolve_provider
        from photoagent.sub_agents.editor_registry import EditorRegistry
        from photoagent.sub_agents.execution import GeminiImageEditor, GPT4oImageEditor
        from photoagent.sub_agents.execution_api_editors import RelayImageEditor
        from photoagent.sub_agents.hosted_image_editors import ArkImageEditor

        # 1) providers.py: custom key + unset custom base + ordinary OPENAI_API_KEY
        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-ordinary", "CUSTOM_KEY": "sk-custom"},
            clear=True,
        ):
            with self.assertRaises(ProviderNotConfiguredError):
                resolve_provider(
                    {
                        "provider": "auto",
                        "api_key": "env:CUSTOM_KEY",
                        "base_url": "env:CUSTOM_BASE",
                    }
                )
            with self.assertRaises(ProviderNotConfiguredError):
                resolve_provider(
                    {"provider": "auto", "api_key": "env:CUSTOM_KEY"}
                )

        # 2) providers.py: explicit openai_compat + custom key must not inherit OPENAI_API_BASE
        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_BASE": "https://ambient.invalid/v1", "CUSTOM_KEY": "sk-custom"},
            clear=True,
        ):
            with self.assertRaises(ProviderNotConfiguredError):
                resolve_provider({"provider": "openai_compat", "api_key": "env:CUSTOM_KEY"})

        # 3) RelayImageEditor: explicit unresolved base must not inherit default relay base
        with mock.patch.dict(
            os.environ,
            {
                "PHOTOAGENT_CUSTOM_EDIT_BASE_URL": "https://default.invalid/v1",
                "CUSTOM_KEY": "sk-custom",
            },
            clear=True,
        ):
            rel = RelayImageEditor(
                {
                    "model": "m1",
                    "api_key": "env:CUSTOM_KEY",
                    "base_url": "env:MISSING_RELAY_BASE",
                }
            )
            self.assertFalse(rel.is_available())
            self.assertEqual(rel.base_url, "")

        # 4) Gemini compat & GPT foreign key must not inherit ambient OPENAI_API_BASE
        with mock.patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "gem-k",
                "FOREIGN_KEY": "for-k",
                "OPENAI_API_BASE": "https://ambient.invalid/v1",
            },
            clear=True,
        ):
            gem = GeminiImageEditor({"transport": "openai_compat", "api_key": "env:GEMINI_API_KEY"})
            self.assertFalse(gem.is_available())
            self.assertEqual(gem.api_base, "")

            gpt = GPT4oImageEditor({"api_key": "env:FOREIGN_KEY"})
            self.assertFalse(gpt.is_available())
            self.assertEqual(gpt.base_url, "")

            reg = EditorRegistry.from_config(
                [
                    {
                        "name": "gpt_missing_nonstd",
                        "model_type": "openai_image",
                        "api_config": {
                            "api_key": "env:FOREIGN_KEY",
                            "base_url": "env:UNSET_CUSTOM_URL",
                        },
                    }
                ]
            )
            self.assertFalse(
                reg.is_profile_likely_available(reg.get_profile("gpt_missing_nonstd"))
            )

        # 5) Ark literal key + unresolved custom base must not fall back to Ark official URL
        with mock.patch.dict(os.environ, {}, clear=True):
            ark = ArkImageEditor({"api_key": "literal-key", "base_url": "env:UNSET_ARK_GW"})
            self.assertFalse(ark.is_available())
            self.assertEqual(ark.base_url, "")

    def test_memory_clear_uses_state_dir_not_yaml_sibling_and_bounds_state_paths(self):
        from photoagent.cli import main as cli_main
        from photoagent.config_loader import _resolve_state_path

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            yaml_dir = root / "cfg"
            state_root = root / "state_home"
            yaml_dir.mkdir()
            state_root.mkdir()
            child = yaml_dir / "m.yaml"
            child.write_text(
                f"extends: {REPO_ROOT / 'multimodal_config.yaml'}\n"
                "memory:\n"
                "  preset: full\n"
                "  editor:\n"
                "    path: sentinel.json\n",
                encoding="utf-8",
            )
            yaml_sibling = yaml_dir / "sentinel.json"
            state_target = state_root / "sentinel.json"
            yaml_sibling.write_text("DO NOT DELETE", encoding="utf-8")
            state_target.write_text("active state", encoding="utf-8")

            with mock.patch.dict(os.environ, {"PHOTOAGENT_HOME": str(state_root)}):
                rc = cli_main(["memory", "clear", "--config", str(child), "--yes"])
            self.assertEqual(rc, 0)
            self.assertTrue(yaml_sibling.exists())
            self.assertFalse(state_target.exists())

            # State path bounds: reject traversal, bool, blank; preserve hidden dotfiles.
            with self.assertRaises(ValueError):
                _resolve_state_path("logs/../../leak.jsonl", str(state_root), field_name="dpo")
            with self.assertRaises(ValueError):
                _resolve_state_path(True, str(state_root), field_name="dpo")
            with self.assertRaises(ValueError):
                _resolve_state_path("   ", str(state_root), field_name="dpo")
            dot = _resolve_state_path(".hidden.jsonl", str(state_root), field_name="dpo")
            self.assertEqual(os.path.basename(dot), ".hidden.jsonl")

    def test_cascade_cache_confines_eviction_and_avoids_constant_image_collisions(self):
        from photoagent.sub_agents.cache import CascadeCache

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / "cache"
            cache_dir.mkdir()
            outside = root / "outside_sentinel.png"
            outside.write_text("important file", encoding="utf-8")
            # Pre-seed malicious/stale index pointing outside cache_dir.
            (cache_dir / "index.json").write_text(
                f'{{"{"a" * 64}": "{outside}"}}', encoding="utf-8"
            )

            cache = CascadeCache(str(cache_dir), max_entries=1)
            img1 = Image.new("RGB", (32, 32), (10, 20, 30))
            img2 = Image.new("RGB", (32, 32), (200, 100, 50))
            res1 = Image.new("RGB", (32, 32), (99, 99, 99))
            cache.put(img1, "cv2", {"prompt": "brighten"}, res1)
            # Eviction must NEVER delete external sentinel.
            self.assertTrue(outside.exists())
            # Distinct constant images must NOT collide.
            self.assertIsNotNone(cache.get(img1, "cv2", {"prompt": "brighten"}))
            self.assertIsNone(cache.get(img2, "cv2", {"prompt": "brighten"}))

    def test_gpt6_luna_omits_temperature_and_strict_judge_and_brisque_exception(self):
        from photoagent.providers import VLMClient
        from photoagent.sub_agents.evaluation import MultimodalValueEvaluator
        from photoagent.sub_agents.evaluation_scorers import _InstructionFollowAPIJudge

        # 1) gpt-6-luna on OpenAI must omit temperature (reasoning active by default).
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-synthetic"}, clear=True):
            client = VLMClient({"provider": "openai", "model": "gpt-6-luna"})
        fake_sdk = mock.MagicMock()
        fake_resp = mock.MagicMock()
        fake_resp.choices = [
            mock.MagicMock(message=mock.MagicMock(content="ok"), finish_reason="stop")
        ]
        fake_resp.usage = mock.MagicMock(prompt_tokens=1, completion_tokens=1)
        fake_sdk.chat.completions.create.return_value = fake_resp
        client._client = fake_sdk
        client.chat("hi", [Image.new("RGB", (16, 16))], max_tokens=64, temperature=0.0)
        call_kw = fake_sdk.chat.completions.create.call_args.kwargs
        self.assertNotIn("temperature", call_kw)
        self.assertEqual(call_kw["max_completion_tokens"], 64)

        # 2) Strict API judge rejects NaN, out-of-range, error+score, arrays, bad regions.
        judge = _InstructionFollowAPIJudge({"request_json_regions": True})
        fake_c = mock.MagicMock()
        judge._client = fake_c
        im = Image.new("RGB", (16, 16))
        for bad in (
            '{"score": NaN, "regions": []}',
            '{"score": 99, "regions": []}',
            '{"error": "fail", "score": 0.9, "regions": []}',
            '[{"score": 0.8, "regions": []}]',
            '{"score": 0.8, "regions": "bad"}',
            '{"score": 0.8, "regions": [{"x": "bad"}]}',
        ):
            fake_c.chat.return_value = bad
            self.assertIsNone(judge.compute(im, im, "brighten"), bad)

        # 3) BRISQUE exception returns None (excluded, not inverted) and score_fast handles it.
        import threading

        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator

        mv = object.__new__(MultimodalValueEvaluator)
        mv.use_brisque = True
        mv.brisque_model = mock.MagicMock()
        with mock.patch(
            "photoagent.sub_agents.evaluation.score_brisque_compat",
            side_effect=RuntimeError("boom"),
        ):
            self.assertIsNone(mv._calculate_brisque_score(im))
        ce = object.__new__(CombinedQualityEvaluator)
        ce._score_lock = threading.RLock()
        ce.weight_clip = 0.0
        ce.weight_aesthetic = 0.5
        ce.weight_imagereward = 0.0
        ce.weight_brisque = 0.5
        ce.local_evaluator = mock.MagicMock(
            use_clip=False, use_aesthetic=True, use_imagereward=False, use_brisque=True
        )
        ce.local_evaluator.score.return_value = {
            "clip_score": 0.0,
            "aesthetic_score": 0.6,
            "imagereward_score": 0.0,
            "brisque_score": None,
            "overall_score": 0.6,
        }
        fast = ce.score_fast(im)
        self.assertAlmostEqual(fast["overall_score"], 0.6, places=6)

    def test_dockerignore_env_example_and_pyproject_release_gate(self):
        dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
        self.assertIn("!setup.py", dockerignore)
        self.assertIn("!MANIFEST.in", dockerignore)

        env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        active_ugc = [
            line
            for line in env_example.splitlines()
            if line.strip().startswith("PHOTOAGENT_UGC_MODEL_PATH=")
        ]
        self.assertEqual(active_ugc, [])

        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertNotIn("PhotoAgent-UGC-Reward-7B", pyproject)

    def test_adversarial_retouch_allowlist_overrides_strict_bools_and_none_adapter(self):
        from photoagent import retouch as rt
        from photoagent.config_loader import load_agent_config_file
        from photoagent.sub_agents.execution_common import parse_strict_bool
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor

        # 1) Invalid booleans must raise ValueError instead of silently enabling features.
        for bad_bool in ("flase", "maybe", 2, -1, ["true"]):
            with self.assertRaises(ValueError):
                parse_strict_bool(bad_bool, default=False)

        # 2) Direct holistic_pass(..., allow_api="false") must refuse hosted editors.
        cfg = load_agent_config_file("retouch")
        catalog = list(cfg["editor"]["exec_editors"])
        img = Image.new("RGB", (32, 32), (80, 90, 100))
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-synthetic"}, clear=True):
            with mock.patch("photoagent.sub_agents.editor_registry.create_adapter") as mk:
                out, rep = rt.holistic_pass(
                    img, "brighten", catalog, mock.MagicMock(), ["gpt_image1"], allow_api="false"
                )
                self.assertIsNone(out)
                self.assertEqual(rep, [])
                mk.assert_not_called()

        # 3) Restricted execution allowlist: holistic must NOT invoke excluded hosted editor.
        restricted_he = HybridImageEditor({
            "routing": {"allow_api": True},
            "editors": [
                {"name": "cv2", "model_type": "cv2", "op_strengths": ["brightness"]},
                {"name": "geom_crop", "model_type": "geom_crop", "op_strengths": ["composition"]},
            ],
        })
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-synthetic"}, clear=True):
            out, rep = rt.holistic_pass(
                img, "brighten", catalog, mock.MagicMock(), ["gpt_image1"],
                allow_api=True, editor=restricted_he,
            )
            self.assertIsNone(out)
            self.assertEqual(rep, [])

        # 4) Holistic & regular editor must share merged runtime endpoint override.
        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-test-synthetic",
                "OPENAI_API_BASE": "https://ambient.invalid/v1",
            },
            clear=True,
        ):
            override_he = HybridImageEditor({
                "routing": {"allow_api": True},
                "gpt_image1_editor": {
                    "api_key": "env:OPENAI_API_KEY",
                    "base_url": "https://target.invalid/v1",
                },
                "editors": [
                    {
                        "name": "gpt_image1",
                        "model_type": "openai_image",
                        "api_config": {
                            "api_key": "env:OPENAI_API_KEY",
                            "base_url": "env:OPENAI_API_BASE",
                        },
                    },
                ],
            })
            reg_ad = override_he.registry.get_adapter("gpt_image1")
            hol_ads = rt._build_adapters(
                catalog, ["gpt_image1"], allow_api=True, editor=override_he
            )
            self.assertEqual(reg_ad._editor.base_url, "https://target.invalid/v1")
            self.assertIn("gpt_image1", hol_ads)
            self.assertEqual(hol_ads["gpt_image1"]._editor.base_url, "https://target.invalid/v1")

        # 5) Adapter returning None without exception must not raise KeyError: 'preference'.
        none_ad = mock.MagicMock()
        none_ad.is_available.return_value = True
        none_ad.edit.return_value = None
        with mock.patch.object(rt, "_build_adapters", return_value={"mock_ed": none_ad}):
            out, rep = rt.holistic_pass(img, "brighten", [], mock.MagicMock(), ["mock_ed"])
            self.assertIsNone(out)
            self.assertEqual(rep[0]["error"], "returned_none")

        # 6) Full service-level Retouch with restricted exec_editor allowlist & root allow_api=False
        from types import SimpleNamespace

        from photoagent.service import PhotoAgentService
        from photoagent.types import EditRequest

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.png"
            dst = Path(td) / "out.png"
            img.save(src)
            stub_cfg = load_agent_config_file("retouch")
            stub_cfg["routing"] = {"allow_api": False}
            stub_agent = SimpleNamespace(
                config=stub_cfg,
                evaluator=mock.MagicMock(),
                edit_image_with_instructions=mock.MagicMock(
                    return_value={"success": True, "edits_applied": 1}
                ),
            )
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-synthetic"}, clear=True):
                with mock.patch("photoagent.sub_agents.editor_registry.create_adapter") as mk:
                    with mock.patch("photoagent.providers.VLMClient.chat") as vlm_chat:
                        PhotoAgentService(agent=stub_agent).edit(
                            EditRequest(str(src), str(dst), prompt="fix light")
                        )
                        mk.assert_not_called()
                        vlm_chat.assert_not_called()

        # 7) Invalid boolean strings fail validation for sensitive face_identity / arcface opt-ins.
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator

        for bad_cfg in (
            {
                "decision": "pairwise",
                "pairwise_judge": {"provider": "ollama"},
                "face_identity": {"enable": "flase"},
            },
            {"pairwise": {"enable": True, "arcface": {"enable": "flase"}}},
            {"pairwise": {"enable": "flase"}},
        ):
            base_ev = {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
            base_ev.update(bad_cfg)
            with self.assertRaises(ValueError):
                CombinedQualityEvaluator(base_ev)

    def test_adversarial_credential_isolation_whitespace_aliases_and_log_redaction(self):
        import logging

        from photoagent.config_loader import load_agent_config_file
        from photoagent.providers import ProviderNotConfiguredError, resolve_provider
        from photoagent.sub_agents.editor_registry import EditorRegistry
        from photoagent.sub_agents.execution import GeminiImageEditor, GPT4oImageEditor
        from photoagent.sub_agents.execution_api_editors import (
            FluxAPIImageEditor,
            RelayImageEditor,
        )
        from photoagent.sub_agents.hosted_image_editors import ArkImageEditor

        # 1) providers.py: foreign key + ambient OPENAI_API_BASE (explicit or env-forced openai)
        with mock.patch.dict(
            os.environ,
            {
                "MY_FOREIGN_KEY": "sk-foreign",
                "OPENAI_API_KEY": "sk-ambient",
                "OPENAI_API_BASE": "https://ambient.invalid/v1",
                "PHOTOAGENT_VLM_PROVIDER": "openai",
            },
            clear=True,
        ):
            with self.assertRaises(ProviderNotConfiguredError):
                resolve_provider({"provider": "openai", "api_key": "env:MY_FOREIGN_KEY"})
            with self.assertRaises(ProviderNotConfiguredError):
                resolve_provider({"provider": "auto", "api_key": "env:MY_FOREIGN_KEY"})
            # Custom endpoint + explicit blank key must NOT inherit ambient OPENAI_API_KEY.
            with self.assertRaises(ProviderNotConfiguredError):
                resolve_provider({"base_url": "https://custom.invalid/v1", "api_key": ""})

        # 2) GPT literal key must not inherit ambient OPENAI_API_BASE; api_key_env matches probe.
        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-ambient",
                "OPENAI_API_BASE": "https://ambient.invalid/v1",
                "ALT_GPT_KEY": "sk-alt",
            },
            clear=True,
        ):
            gpt_lit = GPT4oImageEditor({"api_key": "sk-literal"})
            self.assertEqual(gpt_lit.base_url, "https://api.openai.com/v1")
            gpt_env = GPT4oImageEditor(
                {"api_key_env": "ALT_GPT_KEY", "base_url": "https://gw.invalid/v1"}
            )
            self.assertEqual(gpt_env.api_key, "sk-alt")

        # 3) Relay custom key with omitted/blank base or custom base with blank key fails closed.
        with mock.patch.dict(
            os.environ,
            {
                "PHOTOAGENT_CUSTOM_EDIT_BASE_URL": "https://default-relay.invalid/v1",
                "PHOTOAGENT_CUSTOM_EDIT_API_KEY": "sk-default-relay",
            },
            clear=True,
        ):
            self.assertFalse(
                RelayImageEditor({"api_key": "sk-other", "model": "m"}).is_available()
            )
            self.assertFalse(
                RelayImageEditor(
                    {"api_key": "sk-other", "base_url": "", "model": "m"}
                ).is_available()
            )
            self.assertFalse(
                RelayImageEditor(
                    {"base_url": "https://other.invalid/v1", "api_key": "", "model": "m"}
                ).is_available()
            )

        # 4) Gemini native, Flux API, and Ark api_base alias all fail closed on unresolved URLs.
        with mock.patch.dict(os.environ, {"OTHER_KEY": "sk-other"}, clear=True):
            gem = GeminiImageEditor({"api_key": "env:OTHER_KEY", "api_base": "env:UNSET_GEM"})
            self.assertFalse(gem.is_available())
            flux = FluxAPIImageEditor({"api_key": "env:OTHER_KEY", "base_url": "env:UNSET_BFL"})
            self.assertFalse(flux.is_available())
            ark = ArkImageEditor({"api_key": "sk-lit", "api_base": "env:UNSET_ARK"})
            self.assertFalse(ark.is_available())

        # 5) All 9 bundled gateway_* profiles must be 0/9 available on whitespace-only key.
        cfg = load_agent_config_file("full")
        gw_profiles = [
            p
            for p in cfg["editor"]["exec_editors"]
            if str(p.get("name", "")).startswith("gateway_")
        ]
        self.assertEqual(len(gw_profiles), 9)
        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "   \t  ", "OPENAI_API_BASE": "https://gw.invalid/v1"},
            clear=True,
        ):
            reg = EditorRegistry.from_config(gw_profiles)
            self.assertEqual(len(reg.list_available()), 0)
            for p in reg.list_all():
                ad = reg.get_adapter(p.name)
                self.assertFalse(ad.is_available(), p.name)

        # 6) Malformed profile warning must NOT log literal credentials.
        secret_tok = "sk-SUPER-SECRET-NEVER-LOG-999"
        with self.assertLogs("photoagent.sub_agents.editor_registry", level=logging.WARNING) as cm:
            prof = EditorRegistry._parse_profile({"api_key": secret_tok})
        self.assertIsNone(prof)
        self.assertNotIn(secret_tok, "\n".join(cm.output))

    def test_adversarial_state_symlinks_uris_cache_tmp_and_output_collisions(self):
        import concurrent.futures

        from photoagent.cli import main as cli_main
        from photoagent.config_loader import _resolve_state_path
        from photoagent.result_serialization import write_repro_sidecar
        from photoagent.service import PhotoAgentService
        from photoagent.sub_agents.cache import CascadeCache
        from photoagent.validation import validate_safe_output_path

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_root = root / "state"
            state_root.mkdir()
            # 1) Reject URI-like state paths and any '..' component (even contained a/../b).
            for bad in ("file:///tmp/x.json", "s3://bucket/m.json", "a/../b.json"):
                with self.assertRaises(ValueError):
                    _resolve_state_path(bad, str(state_root), field_name="memory.path")

            # 2) In-root symlink link.json -> different.json must be skipped by memory clear.
            different = state_root / "different.json"
            different.write_text("KEEP ME", encoding="utf-8")
            link = state_root / "link.json"
            os.symlink(different, link)
            cfg_file = root / "sym.yaml"
            cfg_file.write_text(
                f"extends: {REPO_ROOT / 'multimodal_config.yaml'}\n"
                "memory:\n"
                "  preset: full\n"
                "  editor:\n"
                "    path: link.json\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"PHOTOAGENT_HOME": str(state_root)}):
                rc = cli_main(["memory", "clear", "--config", str(cfg_file), "--yes"])
            self.assertEqual(rc, 0)
            self.assertTrue(different.exists())
            self.assertEqual(different.read_text(encoding="utf-8"), "KEEP ME")

            # 3) Cache temp files use mkstemp (never follow pre-planted .tmp.<pid> symlink),
            #    handle concurrent writers, and differentiate op_type + editor_fingerprint.
            cache_dir = root / "cache"
            cache_dir.mkdir()
            sentinel = root / "do_not_clobber.txt"
            sentinel.write_text("SAFE", encoding="utf-8")
            os.symlink(sentinel, cache_dir / f"index.json.tmp.{os.getpid()}")
            cache = CascadeCache(str(cache_dir), max_entries=8)
            img = Image.new("RGB", (24, 24), (10, 20, 30))
            out = Image.new("RGB", (24, 24), (40, 50, 60))
            a1 = {"prompt": "adjust", "metadata": {"op_type": "color_grade"}}
            a2 = {"prompt": "adjust", "metadata": {"op_type": "object_remove"}}
            self.assertNotEqual(
                cache.make_key(img, "flux", a1), cache.make_key(img, "flux", a2)
            )
            self.assertNotEqual(
                cache.make_key(img, "flux", a1, editor_fingerprint={"model": "m1"}),
                cache.make_key(img, "flux", a1, editor_fingerprint={"model": "m2"}),
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        cache.put, img, "cv2", {"prompt": f"p{i}"}, out,
                        editor_fingerprint={"v": i},
                    )
                    for i in range(6)
                ]
                for fut in futs:
                    fut.result()
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "SAFE")

            # 4) Output overwrite guards: holistic intermediate, hard-link, and symlink sidecar.
            h_in = root / "x.holistic.png"
            Image.new("RGB", (16, 16), (1, 2, 3)).save(h_in)
            h_out = root / "x.png"
            h_inter = PhotoAgentService._safe_holistic_path(str(h_in), str(h_out))
            self.assertNotEqual(os.path.realpath(h_inter), os.path.realpath(str(h_in)))

            hard_dst = root / "hardlink.png"
            os.link(h_in, hard_dst)
            with self.assertRaises(ValueError):
                validate_safe_output_path(h_in, hard_dst)

            side_target = root / "victim.json"
            side_target.write_text("KEEP", encoding="utf-8")
            os.symlink(side_target, root / "out.photoagent.json")
            with self.assertRaises(ValueError):
                write_repro_sidecar(str(root / "out.png"), {"a": 1})
            self.assertEqual(side_target.read_text(encoding="utf-8"), "KEEP")

    def test_adversarial_judge_regions_pairwise_and_baseline_identity_parity(self):
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.evaluation_scorers import (
            _InstructionFollowAPIJudge,
            _VLMPairwiseJudge,
        )

        # 1) API judge rejects out-of-bounds / zero-width / non-string-reason regions.
        judge = _InstructionFollowAPIJudge({"request_json_regions": True})
        fake_c = mock.MagicMock()
        judge._client = fake_c
        im = Image.new("RGB", (16, 16))
        for bad in (
            '{"score": 0.8, "regions": [{"x": -0.1, "y": 0.1, "w": 0.2, "h": 0.2, "reason": "a"}]}',
            '{"score": 0.8, "regions": [{"x": 0.9, "y": 0.1, "w": 0.3, "h": 0.2, "reason": "a"}]}',
            '{"score": 0.8, "regions": [{"x": 0.1, "y": 0.1, "w": 0.0, "h": 0.2, "reason": "a"}]}',
            '{"score": 0.8, "regions": [{"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2, "reason": 123}]}',
        ):
            fake_c.chat.return_value = bad
            self.assertIsNone(judge.compute(im, im, "brighten"), bad)

        # 2) Pairwise VLM judge rejects arrays and error objects.
        pj = object.__new__(_VLMPairwiseJudge)
        pj.cfg = {"count_check": False}
        pj.client = mock.MagicMock()
        for bad_pw in (
            '[{"better": "2", "margin": 2, "faithful": true, "problems": ""}]',
            '{"error": "rate_limit", "better": "2", "margin": 2, "faithful": true}',
        ):
            pj.client.chat.return_value = bad_pw
            res = pj.compute(im, im, "brighten")
            self.assertFalse(res["parse_ok"], bad_pw)

        # 3) Baseline vs candidate identity parity: identical local scores + ResNet 0.90
        #    must NOT create artificial positive improvement.
        ev_cfg = {
            "use_clip": False,
            "use_aesthetic": False,
            "use_imagereward": False,
            "use_brisque": False,
            "ugc": {"enabled": False},
            "realism": {"enable": False},
            "preference": {"enable": False},
            "style_consistency": {"enable": False},
            "pairwise": {
                "enable": True,
                "instruction_judge": {"enable": False, "local_fallback": False},
                "arcface": {"enable": False},
            },
            "weights": {"aesthetic": 0.8, "resnet_identity": 0.2},
            "min_improvement": {"overall": 0.008, "overall_margin": 0.006},
        }
        ev = CombinedQualityEvaluator(ev_cfg)
        ev.local_evaluator = mock.MagicMock(
            use_clip=False, use_aesthetic=True, use_imagereward=False, use_brisque=False
        )
        ev.local_evaluator.score.return_value = {
            "clip_score": 0.0,
            "aesthetic_score": 0.5,
            "imagereward_score": 0.0,
            "brisque_score": None,
            "overall_score": 0.5,
        }
        ev._pair_resnet = mock.MagicMock()
        ev._pair_resnet.compute.return_value = 0.9
        base = ev.score(im)
        cand = ev.score(im, before_image=im, instruction="brighten")
        self.assertAlmostEqual(base["overall_score"], 0.50, places=6)
        self.assertAlmostEqual(cand["overall_score"], 0.48, places=6)
        ok, _reason, deltas = ev.improvement_acceptable(base, cand)
        self.assertFalse(ok)
        self.assertAlmostEqual(deltas["overall_score"], -0.02, places=6)

    def test_v3_adversarial_retouch_session_block_aliases_and_custom_dest_omitted_key(self):
        from types import SimpleNamespace

        from photoagent import retouch as rt
        from photoagent.config_loader import (
            deep_merge,
            load_agent_config_file,
            merge_root_into_editor_config,
        )
        from photoagent.providers import ProviderNotConfiguredError, resolve_provider
        from photoagent.service import PhotoAgentService
        from photoagent.sub_agents.execution import GeminiImageEditor, GPT4oImageEditor
        from photoagent.sub_agents.execution_api_editors import (
            FluxAPIImageEditor,
            RelayImageEditor,
        )
        from photoagent.sub_agents.hosted_image_editors import ArkImageEditor
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor
        from photoagent.types import EditRequest

        img = Image.new("RGB", (24, 24), (80, 100, 120))

        # 1) Injected Retouch agent with API enabled + local-only exec_editor allowlist -> 0 hosted
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.png"
            dst = Path(td) / "out.png"
            img.save(src)
            cfg = load_agent_config_file("retouch")
            cfg["routing"] = {"allow_api": True}
            cfg["editor"]["exec_editor"] = {"enabled_editors": ["cv2", "geom_crop"]}
            injected = SimpleNamespace(
                config=cfg,
                evaluator=mock.MagicMock(),
                edit_image_with_instructions=mock.MagicMock(
                    return_value={"success": True, "edits_applied": 1}
                ),
            )
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-synthetic"}, clear=True):
                with mock.patch("photoagent.sub_agents.editor_registry.create_adapter") as mk:
                    with mock.patch(
                        "photoagent.retouch.choose_scene_and_style",
                        return_value=("other", "warm_film"),
                    ):
                        PhotoAgentService(agent=injected).edit(
                            EditRequest(str(src), str(dst), prompt="brighten")
                        )
                        mk.assert_not_called()

        # 2) Explicit nested allow_api=False beats root allow_api=True in merge_root_into_editor
        merged = merge_root_into_editor_config(
            {"routing": {"allow_api": False}},
            {"routing": {"allow_api": True}},
        )
        self.assertFalse(merged["routing"]["allow_api"])

        # 3) All available editors session-blocked -> 0 calls in edit() & collect_router_topk_edits
        he = HybridImageEditor({
            "routing": {"allow_api": True},
            "fallback_editor": "gpt_image1",
            "editors": [
                {
                    "name": "gpt_image1",
                    "model_type": "openai_image",
                    "op_strengths": ["semantic_edit"],
                    "api_config": {"api_key": "sk-test"},
                }
            ],
        })
        he.session_blocked_editors = ("gpt_image1",)
        fake_ad = mock.MagicMock()
        fake_ad.is_available.return_value = True
        with mock.patch.object(he.registry, "get_adapter", return_value=fake_ad):
            act = {"prompt": "brighten"}
            he.edit(img, act)
            self.assertTrue(act["metadata"].get("edit_failed"))
            self.assertEqual(he.collect_router_topk_edits(img, {"prompt": "brighten"}), [])
            fake_ad.edit.assert_not_called()

        # 4) Runtime api_key_env & api_base overlays must displace bundled canonical fields
        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-ordinary",
                "OPENAI_API_BASE": "https://ambient.invalid/v1",
                "ALT_KEY": "sk-alt",
            },
            clear=True,
        ):
            cfg_a = deep_merge(
                load_agent_config_file("retouch"),
                {
                    "editor": {
                        "gpt_image1_editor": {
                            "api_key_env": "ALT_KEY",
                            "base_url": "https://custom.invalid/v1",
                        }
                    }
                },
            )
            ads_a = rt._build_adapters(
                cfg_a["editor"]["exec_editors"],
                ["gpt_image1"],
                allow_api=True,
                root_config=cfg_a,
            )
            self.assertEqual(ads_a["gpt_image1"]._editor.api_key, "sk-alt")
            self.assertEqual(ads_a["gpt_image1"]._editor.base_url, "https://custom.invalid/v1")

            cfg_b = deep_merge(
                load_agent_config_file("retouch"),
                {
                    "editor": {
                        "gpt_image1_editor": {
                            "api_key": "env:ALT_KEY",
                            "api_base": "https://custom2.invalid/v1",
                        }
                    }
                },
            )
            ads_b = rt._build_adapters(
                cfg_b["editor"]["exec_editors"],
                ["gpt_image1"],
                allow_api=True,
                root_config=cfg_b,
            )
            self.assertEqual(ads_b["gpt_image1"]._editor.api_key, "sk-alt")
            self.assertEqual(ads_b["gpt_image1"]._editor.base_url, "https://custom2.invalid/v1")

        # 5) Explicit custom destinations with omitted credentials must NOT inherit ambient keys
        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-ambient-openai",
                "GEMINI_API_KEY": "sk-ambient-gemini",
                "BFL_API_KEY": "sk-ambient-bfl",
                "ARK_API_KEY": "sk-ambient-ark",
                "PHOTOAGENT_CUSTOM_EDIT_API_KEY": "sk-ambient-relay",
            },
            clear=True,
        ):
            with self.assertRaises(ProviderNotConfiguredError):
                resolve_provider({"base_url": "https://custom.invalid/v1"})
            self.assertFalse(
                GPT4oImageEditor({"base_url": "https://custom.invalid/v1"}).is_available()
            )
            self.assertFalse(
                GeminiImageEditor({"api_base": "https://custom.invalid/v1"}).is_available()
            )
            self.assertFalse(
                FluxAPIImageEditor({"base_url": "https://custom.invalid"}).is_available()
            )
            self.assertFalse(
                ArkImageEditor({"base_url": "https://custom.invalid/v3"}).is_available()
            )
            self.assertFalse(
                RelayImageEditor(
                    {"base_url": "https://custom.invalid/v1", "model": "m"}
                ).is_available()
            )

    def test_v3_adversarial_dotdot_dir_symlink_strategy_default_cache_and_holistic_sidecar(self):
        from photoagent.agent import SimpleImageEditingAgent
        from photoagent.agent_components import initialize_memory_components
        from photoagent.cli import main as cli_main
        from photoagent.config_loader import (
            load_agent_config_file,
            path_has_symlink_component,
        )
        from photoagent.service import PhotoAgentService
        from photoagent.sub_agents.cache import CascadeCache
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor
        from photoagent.sub_agents.memory_config import (
            apply_memory_preset,
            memory_store_paths,
        )
        from photoagent.types import EditRequest

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_root = root / "state"
            state_root.mkdir()
            real_dir = state_root / "real_archive"
            real_dir.mkdir()
            target = real_dir / "different.json"
            target.write_text("KEEP ARCHIVE", encoding="utf-8")
            os.symlink(real_dir, state_root / "..archive")

            # 1) Parent symlink named '..archive' must be detected and skipped by memory clear
            self.assertTrue(
                path_has_symlink_component(
                    str(state_root / "..archive" / "different.json"), under_root=str(state_root)
                )
            )
            cfg_file = root / "dd.yaml"
            cfg_file.write_text(
                f"extends: {REPO_ROOT / 'multimodal_config.yaml'}\n"
                "memory:\n"
                "  preset: full\n"
                "  editor:\n"
                "    path: ..archive/different.json\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"PHOTOAGENT_HOME": str(state_root)}):
                rc = cli_main(["memory", "clear", "--config", str(cfg_file), "--yes"])
            self.assertEqual(rc, 0)
            self.assertTrue(target.exists())

            # 2) Minimal memory: {preset: full} matches strategy_library.json across CLI & runtime
            minimal_cfg: dict = {"memory": {"preset": "full"}}
            apply_memory_preset(minimal_cfg)
            with mock.patch.dict(os.environ, {"PHOTOAGENT_HOME": str(state_root)}):
                cli_paths = memory_store_paths(minimal_cfg, base_dir=str(state_root))
                rt_mem = initialize_memory_components(
                    minimal_cfg, load_strategy_library=lambda _p: {}
                )
            expected_strat = str(state_root / "strategy_library.json")
            self.assertIn(expected_strat, cli_paths)
            self.assertEqual(rt_mem["strategy_library_path"], expected_strat)

            # 3) Cache: resolved env vars + URL path + nested secret strip + hit on 2nd hybrid run
            cache = CascadeCache(str(root / "cache"), max_entries=16)
            img = Image.new("RGB", (24, 24), (60, 70, 80))
            edited = Image.new("RGB", (24, 24), (120, 130, 140))

            ag = object.__new__(SimpleImageEditingAgent)
            ag._cascade_cache = cache
            ag._use_dual_tool_selection = False
            ag._current_image_analysis = None
            ag.editor = HybridImageEditor({
                "routing": {"allow_api": True},
                "fallback_editor": "gpt_image1",
                "editors": [
                    {
                        "name": "gpt_image1",
                        "model_type": "openai_image",
                        "op_strengths": ["semantic_edit"],
                        "api_config": {
                            "model": "env:OPENAI_IMAGE_MODEL",
                            "api_key": "env:OPENAI_API_KEY",
                            "base_url": "env:OPENAI_API_BASE",
                            "extra_input": {"token": "nested-secret-xyz", "quality": "high"},
                        },
                    }
                ],
            })
            with mock.patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "sk-k",
                    "OPENAI_IMAGE_MODEL": "model-a",
                    "OPENAI_API_BASE": "https://gw.invalid/v1",
                },
                clear=True,
            ):
                fp1 = ag._editor_cache_fingerprint("")
                self.assertNotIn("nested-secret-xyz", str(fp1))
                self.assertIn("model-a", str(fp1))
                self.assertIn("/v1", str(fp1))

                fake_ad = mock.MagicMock()
                fake_ad.is_available.return_value = True
                fake_ad.edit.return_value = edited
                with mock.patch.object(ag.editor.registry, "get_adapter", return_value=fake_ad):
                    ag._run_editor_with_orchestration(img, {"prompt": "warm light"})
                    ag._run_editor_with_orchestration(img, {"prompt": "warm light"})
                    self.assertEqual(fake_ad.edit.call_count, 1)

            with mock.patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "sk-k",
                    "OPENAI_IMAGE_MODEL": "model-b",
                    "OPENAI_API_BASE": "https://gw.invalid/v2",
                },
                clear=True,
            ):
                fp2 = ag._editor_cache_fingerprint("")
                self.assertNotEqual(fp1, fp2)

            # 4) Holistic pass preserves original source identity against sidecar collision
            src_png = root / "out.photoagent.json"
            img.save(src_png, format="PNG")
            out_png = root / "out.png"
            stub = mock.MagicMock()
            stub.config = load_agent_config_file("retouch")
            with self.assertRaises(ValueError):
                PhotoAgentService(agent=stub).edit(
                    EditRequest(str(src_png), str(out_png), prompt="brighten")
                )
            self.assertEqual(Image.open(src_png).size, img.size)

            # Symlink .png resolving to prospective sidecar must also be rejected before overwrite
            sym_in = root / "in_link.png"
            os.symlink(src_png, sym_in)
            with self.assertRaises(ValueError):
                PhotoAgentService(agent=stub).edit(
                    EditRequest(str(sym_in), str(out_png), prompt="brighten")
                )
            self.assertEqual(Image.open(src_png).size, img.size)

    def test_v3_adversarial_unconditional_bools_strict_judge_and_unavailable_identity_parity(self):
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.evaluation_scorers import _InstructionFollowAPIJudge

        # 1) Unconditional boolean validation even when parent feature is inactive
        for bad_cfg in (
            {"decision": "absolute", "face_identity": {"enable": "flase"}},
            {"pairwise": {"enable": False, "arcface": {"enable": "flase"}}},
        ):
            ev_cfg = {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
            ev_cfg.update(bad_cfg)
            with self.assertRaises(ValueError):
                CombinedQualityEvaluator(ev_cfg)

        # 2) Judge rejects missing reason, null reason, and x+w > 1.0 (even by 5e-7)
        judge = _InstructionFollowAPIJudge({"request_json_regions": True})
        fake_c = mock.MagicMock()
        judge._client = fake_c
        im = Image.new("RGB", (16, 16))
        for bad in (
            '{"score": 0.8, "regions": [{"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}]}',
            '{"score": 0.8, "regions": [{"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2, "reason": null}]}',
            (
                '{"score": 0.8, "regions": [{"x": 0.5, "y": 0.1, '
                '"w": 0.5000005, "h": 0.2, "reason": "edge"}]}'
            ),
        ):
            fake_c.chat.return_value = bad
            self.assertIsNone(judge.compute(im, im, "brighten"), bad)

        # 3) Scoring parity when ResNet is unavailable (None -> delta == 0.0) & for ArcFace 0.90
        ev = CombinedQualityEvaluator({
            "use_clip": False,
            "use_aesthetic": False,
            "use_imagereward": False,
            "use_brisque": False,
            "ugc": {"enabled": False},
            "realism": {"enable": False},
            "preference": {"enable": False},
            "style_consistency": {"enable": False},
            "pairwise": {
                "enable": True,
                "instruction_judge": {"enable": False, "local_fallback": False},
                "arcface": {"enable": False},
            },
            "weights": {"aesthetic": 0.8, "resnet_identity": 0.2, "arcface": 0.2},
            "min_improvement": {"overall": 0.008, "overall_margin": 0.006},
        })
        ev.local_evaluator = mock.MagicMock(
            use_clip=False, use_aesthetic=True, use_imagereward=False, use_brisque=False
        )
        ev.local_evaluator.score.return_value = {
            "clip_score": 0.0,
            "aesthetic_score": 0.5,
            "imagereward_score": 0.0,
            "brisque_score": None,
            "overall_score": 0.5,
        }
        ev._pair_resnet = mock.MagicMock()
        ev._pair_resnet.compute.return_value = None
        base_unavail = ev.score(im)
        cand_unavail = ev.score(im, before_image=im, instruction="brighten")
        self.assertAlmostEqual(
            cand_unavail["overall_score"] - base_unavail["overall_score"], 0.0, places=6
        )

        # Isolated ArcFace similarity 0.90: raw delta and acceptance delta must BOTH be -0.02
        ev._pair_arcface = mock.MagicMock()
        ev._pair_arcface.compute.return_value = 0.9
        base_arc = ev.score(im)
        cand_arc = ev.score(im, before_image=im, instruction="brighten")
        raw_diff = cand_arc["overall_score"] - base_arc["overall_score"]
        ok, _reason, deltas = ev.improvement_acceptable(base_arc, cand_arc)
        self.assertAlmostEqual(raw_diff, -0.02, places=6)
        self.assertAlmostEqual(deltas["overall_score"], raw_diff, places=6)
        self.assertFalse(ok)

    def test_v4_empty_pool_single_field_overrides_ugc_vllm_cache_meta_and_zero_quality_parity(self):
        from types import SimpleNamespace

        from photoagent import retouch as rt
        from photoagent.agent import SimpleImageEditingAgent
        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import deep_merge, load_agent_config_file
        from photoagent.service import PhotoAgentService
        from photoagent.sub_agents.cache import CascadeCache
        from photoagent.sub_agents.evaluation import (
            CombinedQualityEvaluator,
            LocalUGCEvaluator,
        )
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor
        from photoagent.types import EditRequest

        img = Image.new("RGB", (32, 32), (80, 90, 100))

        # 1) Empty / unresolved exec_editor allowlist preserves editors=[] (0 hosted calls)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.png"
            dst = Path(td) / "out.png"
            img.save(src)
            for bad_list in ([], ["nonexistent_editor"]):
                cfg = load_agent_config_file("retouch")
                cfg["routing"] = {"allow_api": True}
                cfg["editor"]["exec_editor"] = {
                    "enabled_editors": bad_list,
                    "fallback_editor": None,
                }
                rt_cfg = build_editor_runtime_config(cfg["editor"], cfg, "exec")
                self.assertEqual(rt_cfg.get("editors"), [])
                he_empty = HybridImageEditor(rt_cfg)
                self.assertEqual(he_empty.registry.list_all(), [])

                injected = SimpleNamespace(
                    config=cfg,
                    evaluator=mock.MagicMock(),
                    edit_image_with_instructions=mock.MagicMock(
                        return_value={"success": True, "edits_applied": 1}
                    ),
                )
                with mock.patch.dict(
                    os.environ, {"OPENAI_API_KEY": "sk-test-synthetic"}, clear=True
                ):
                    with mock.patch("photoagent.sub_agents.editor_registry.create_adapter") as mk:
                        with mock.patch(
                            "photoagent.retouch.choose_scene_and_style",
                            return_value=("other", "warm_film"),
                        ):
                            PhotoAgentService(agent=injected).edit(
                                EditRequest(str(src), str(dst), prompt="brighten")
                            )
                            mk.assert_not_called()

        # 2) Single-field preset overrides (URL-only or foreign key-only) must fail closed
        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-ordinary",
                "OPENAI_API_BASE": "https://ambient.invalid/v1",
                "ALT_KEY": "sk-alt",
            },
            clear=True,
        ):
            for ov_block in (
                {"base_url": "https://custom.invalid/v1"},
                {"api_base": "https://custom.invalid/v1"},
                {"api_key_env": "ALT_KEY"},
            ):
                cfg = deep_merge(
                    load_agent_config_file("retouch"),
                    {"editor": {"gpt_image1_editor": ov_block}},
                )
                ads = rt._build_adapters(
                    cfg["editor"]["exec_editors"],
                    ["gpt_image1"],
                    allow_api=True,
                    root_config=cfg,
                )
                self.assertEqual(ads, {}, ov_block)

        # 3) Remote UGC vLLM evaluator isolates custom endpoints & explicit blank keys
        with mock.patch.dict(
            os.environ,
            {
                "PHOTOAGENT_UGC_VLLM_URL": "https://ambient-ugc.invalid/v1",
                "PHOTOAGENT_UGC_VLLM_KEY": "sk-ambient-ugc",
            },
            clear=True,
        ):
            ugc_omit = LocalUGCEvaluator({"vllm_base_url": "https://custom-ugc.invalid/v1"})
            self.assertEqual(ugc_omit.vllm_api_key, "")
            ugc_blank = LocalUGCEvaluator(
                {"vllm_base_url": "https://custom-ugc.invalid/v1", "vllm_api_key": ""}
            )
            self.assertEqual(ugc_blank.vllm_api_key, "")
            ugc_amb = LocalUGCEvaluator({})
            self.assertEqual(ugc_amb.vllm_base_url, "https://ambient-ugc.invalid/v1")
            self.assertEqual(ugc_amb.vllm_api_key, "sk-ambient-ugc")

        # 4) Failed edits must NOT enter cache; availability changes invalidate cache;
        #    cache hits must restore selected_editor + geom_crop.aspect_ratio metadata.
        with tempfile.TemporaryDirectory() as td:
            cache = CascadeCache(str(Path(td) / "cache"), max_entries=16)
            ag = object.__new__(SimpleImageEditingAgent)
            ag._cascade_cache = cache
            ag._use_dual_tool_selection = False
            ag._current_image_analysis = None
            ag.editor = HybridImageEditor({
                "routing": {"allow_api": True},
                "fallback_editor": "gpt_image1",
                "editors": [
                    {
                        "name": "gpt_image1",
                        "model_type": "openai_image",
                        "op_strengths": ["semantic_edit"],
                        "api_config": {"api_key": "env:OPENAI_API_KEY"},
                    }
                ],
            })
            edited = Image.new("RGB", (32, 32), (140, 150, 160))
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-k"}, clear=True):
                failing_ad = mock.MagicMock()
                failing_ad.is_available.return_value = True
                failing_ad.edit.side_effect = RuntimeError("transient 503")
                with mock.patch.object(ag.editor.registry, "get_adapter", return_value=failing_ad):
                    act_fail = {"prompt": "brighten"}
                    ag._run_editor_with_orchestration(img, act_fail)
                    self.assertTrue(act_fail["metadata"].get("edit_failed"))
                    self.assertEqual(len(cache.index), 0)

                ok_ad = mock.MagicMock()
                ok_ad.is_available.return_value = True
                ok_ad.edit.return_value = edited
                with mock.patch.object(ag.editor.registry, "get_adapter", return_value=ok_ad):
                    ag._run_editor_with_orchestration(img, {"prompt": "brighten"})
                    self.assertEqual(ok_ad.edit.call_count, 1)
                    self.assertEqual(len(cache.index), 1)

            # Removing credential changes available_editors -> cache miss (must not serve old hit)
            with mock.patch.dict(os.environ, {}, clear=True):
                act_no_key = {"prompt": "brighten"}
                out_no_key = ag._run_editor_with_orchestration(img, act_no_key)
                self.assertTrue(act_no_key["metadata"].get("edit_failed"))
                self.assertEqual(out_no_key.tobytes(), img.tobytes())

            # Geometry crop metadata (aspect_ratio + selected_editor) survives cache hit
            crop_ag = object.__new__(SimpleImageEditingAgent)
            crop_ag._cascade_cache = CascadeCache(str(Path(td) / "crop_cache"), max_entries=8)
            crop_ag._use_dual_tool_selection = False
            crop_ag._current_image_analysis = None
            crop_ag.editor = HybridImageEditor({
                "routing": {"allow_api": False},
                "fallback_editor": "geom_crop",
                "editors": [
                    {
                        "name": "geom_crop",
                        "model_type": "geom_crop",
                        "op_strengths": ["composition", "layout_adjust"],
                    }
                ],
            })
            rect = Image.new("RGB", (505, 500), (100, 110, 120))
            a_first = {
                "instruction_type": "composition",
                "operation_type": "layout_adjust",
                "description": "Crop to 1:1 square",
                "parameters": {"aspect_ratio": "1:1"},
            }
            out1 = crop_ag._run_editor_with_orchestration(rect, a_first)
            self.assertEqual(out1.size, (500, 500))
            self.assertEqual(a_first["metadata"]["selected_editor"], "geom_crop")
            self.assertEqual(a_first["metadata"]["geom_crop"]["aspect_ratio"], "1:1")

            a_hit = {
                "instruction_type": "composition",
                "operation_type": "layout_adjust",
                "description": "Crop to 1:1 square",
                "parameters": {"aspect_ratio": "1:1"},
            }
            with mock.patch.object(crop_ag.editor, "edit", side_effect=AssertionError("no miss")):
                out2 = crop_ag._run_editor_with_orchestration(rect, a_hit)
            self.assertEqual(out2.size, (500, 500))
            self.assertEqual(a_hit["metadata"]["selected_editor"], "geom_crop")
            self.assertEqual(a_hit["metadata"]["geom_crop"]["aspect_ratio"], "1:1")
            self.assertTrue(
                SimpleImageEditingAgent._has_target_aspect([{"selected_action": a_hit}])
            )

        # 5) Unavailable non-identity quality metrics fail closed (no +0.900 artificial gain)
        ev = CombinedQualityEvaluator({
            "use_clip": False,
            "use_aesthetic": False,
            "use_imagereward": False,
            "use_brisque": False,
            "ugc": {"enabled": False},
            "realism": {"enable": False},
            "preference": {"enable": False},
            "style_consistency": {"enable": False},
            "pairwise": {
                "enable": True,
                "instruction_judge": {"enable": False, "local_fallback": False},
                "arcface": {"enable": False},
            },
            "weights": {"brisque": 0.8, "resnet_identity": 0.2, "arcface": 0.2},
            "min_improvement": {"overall": 0.008, "overall_margin": 0.006},
        })
        ev.local_evaluator = mock.MagicMock(
            use_clip=False, use_aesthetic=False, use_imagereward=False, use_brisque=True
        )
        ev.local_evaluator.score.return_value = {
            "clip_score": 0.0,
            "aesthetic_score": 0.0,
            "imagereward_score": 0.0,
            "brisque_score": None,
            "overall_score": 0.0,
        }
        ev._pair_resnet = mock.MagicMock()
        ev._pair_resnet.compute.return_value = 0.9
        base_z = ev.score(img)
        cand_z = ev.score(img, before_image=img, instruction="brighten")
        self.assertAlmostEqual(base_z["overall_score"], 0.0, places=6)
        self.assertAlmostEqual(cand_z["overall_score"], 0.0, places=6)
        ok_z, _reason_z, _deltas_z = ev.improvement_acceptable(base_z, cand_z)
        self.assertFalse(ok_z)

    def test_v5_ugc_aliases_empty_catalogs_disabled_profiles_cache_race_and_scoring_parity(self):
        import threading

        from photoagent.agent import SimpleImageEditingAgent
        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import deep_merge, load_agent_config_file
        from photoagent.sub_agents.cache import CascadeCache
        from photoagent.sub_agents.editor_registry import EditorRegistry
        from photoagent.sub_agents.evaluation import (
            CombinedQualityEvaluator,
            LocalUGCEvaluator,
        )
        from photoagent.sub_agents.execution_common import merge_endpoint_config
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor

        img = Image.new("RGB", (32, 32), (80, 90, 100))
        edited = Image.new("RGB", (32, 32), (160, 170, 180))

        # 1) Unified generic/vLLM alias isolation across deep_merge, merge_endpoint_config, HTTP
        base_ugc = {
            "enabled": True,
            "base_url": "https://old.invalid/v1",
            "api_key_env": "PHOTOAGENT_UGC_VLLM_KEY",
        }
        with mock.patch.dict(
            os.environ, {"PHOTOAGENT_UGC_VLLM_KEY": "sk-synth-ugc-secret"}, clear=True
        ):
            m_vllm = deep_merge(base_ugc, {"vllm_base_url": "https://new.invalid/v1"})
            self.assertNotIn("api_key_env", m_vllm)
            self.assertNotIn("base_url", m_vllm)
            ev_ugc = LocalUGCEvaluator(m_vllm)
            self.assertEqual(ev_ugc.vllm_base_url, "https://new.invalid/v1")
            self.assertEqual(ev_ugc.vllm_api_key, "")

            captured = {}

            class _Resp:
                status_code = 200

                def raise_for_status(self):
                    return None

                def json(self):
                    return {"choices": [{"message": {"content": "good"}}]}

            def _fake_post(url, headers=None, json=None, timeout=None, **_kw):
                captured["url"] = url
                captured["headers"] = dict(headers or {})
                return _Resp()

            with mock.patch("requests.post", side_effect=_fake_post):
                ev_ugc.score(img)
            self.assertTrue(captured["url"].startswith("https://new.invalid/v1"))
            self.assertNotIn("Authorization", captured["headers"])

            m_rev = deep_merge(base_ugc, {"vllm_api_key": "sk-foreign-only"})
            self.assertNotIn("base_url", m_rev)
            self.assertEqual(LocalUGCEvaluator(m_rev).vllm_base_url, "")

            m_helper = merge_endpoint_config(
                {"vllm_base_url": "https://old.invalid/v1", "vllm_api_key": "sk-old"},
                {"vllm_base_url": "https://new.invalid/v1"},
            )
            self.assertNotIn("vllm_api_key", m_helper)

        # 2) Explicit empty catalogs and disabled profiles never reopen legacy registration
        retouch_base = load_agent_config_file("retouch")
        empty_cat = deep_merge(
            retouch_base,
            {
                "editor": {
                    "exec_editors": [],
                    "simple_editors": [],
                    "exec_editor": None,
                    "fallback_editor": "gpt_image1",
                }
            },
        )
        rt_empty = build_editor_runtime_config(empty_cat["editor"], empty_cat, "exec")
        self.assertEqual(rt_empty.get("editors"), [])
        self.assertEqual(HybridImageEditor(rt_empty).registry.list_all(), [])

        min_empty = {"editor": {"exec_editors": []}}
        rt_min = build_editor_runtime_config(min_empty["editor"], min_empty, "exec")
        self.assertEqual(rt_min.get("editors"), [])
        self.assertEqual(HybridImageEditor(rt_min).registry.list_all(), [])

        disabled_cfg = deep_merge(
            retouch_base,
            {
                "editor": {
                    "exec_editors": [
                        {
                            "name": "gpt_image1",
                            "model_type": "openai_image",
                            "enabled": False,
                        }
                    ],
                    "exec_editor": None,
                }
            },
        )
        rt_dis = build_editor_runtime_config(disabled_cfg["editor"], disabled_cfg, "exec")
        self.assertEqual(rt_dis.get("editors"), [])
        self.assertEqual(HybridImageEditor(rt_dis).registry.list_all(), [])
        self.assertEqual(
            EditorRegistry.from_config(
                [{"name": "gpt_image1", "model_type": "openai_image", "enabled": False}]
            ).list_all(),
            [],
        )

        # 3) No-op edits (dual-tool & subtle-change), mid-flight offline, and reused action
        with tempfile.TemporaryDirectory() as td:
            ag = object.__new__(SimpleImageEditingAgent)
            ag._cascade_cache = CascadeCache(str(Path(td) / "c1"), max_entries=8)
            ag._use_dual_tool_selection = True
            ag._current_image_analysis = None
            ag.editor = HybridImageEditor({
                "routing": {"allow_api": True},
                "fallback_editor": "gpt_image1",
                "editors": [
                    {
                        "name": "gpt_image1",
                        "model_type": "openai_image",
                        "op_strengths": ["semantic_edit"],
                        "api_config": {"api_key": "env:OPENAI_API_KEY"},
                    }
                ],
            })
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-k"}, clear=True):
                ad = mock.MagicMock()
                ad.is_available.return_value = True
                ad.edit.side_effect = [img.copy(), edited]
                with mock.patch.object(ag.editor.registry, "get_adapter", return_value=ad):
                    ag._run_editor_with_orchestration(img, {"prompt": "brighten"})
                    self.assertEqual(len(ag._cascade_cache.index), 0)
                    out_retry = ag._run_editor_with_orchestration(img, {"prompt": "brighten"})
                    self.assertEqual(out_retry.tobytes(), edited.tobytes())
                    self.assertEqual(ad.edit.call_count, 2)
                    self.assertEqual(len(ag._cascade_cache.index), 1)

                # Reusing the same mutated action dict hits cache (1 total call)
                ag._use_dual_tool_selection = False
                ag._cascade_cache = CascadeCache(str(Path(td) / "c_reuse"), max_entries=8)
                ad_reuse = mock.MagicMock()
                ad_reuse.is_available.return_value = True
                ad_reuse.edit.return_value = edited
                with mock.patch.object(ag.editor.registry, "get_adapter", return_value=ad_reuse):
                    shared_act = {"prompt": "warm sunset"}
                    ag._run_editor_with_orchestration(img, shared_act)
                    ag._run_editor_with_orchestration(img, shared_act)
                    self.assertEqual(ad_reuse.edit.call_count, 1)
                    self.assertEqual(len(ag._cascade_cache.index), 1)

                # Subtle-change noop must not poison cache
                ag._cascade_cache = CascadeCache(str(Path(td) / "c_subtle"), max_entries=8)
                ad_sub = mock.MagicMock()
                ad_sub.is_available.return_value = True
                ad_sub.edit.side_effect = [img.copy(), edited]
                with mock.patch.object(ag.editor.registry, "get_adapter", return_value=ad_sub):
                    ag._run_editor_with_orchestration(
                        img, {"prompt": "subtle", "allow_subtle_change": True}
                    )
                    self.assertEqual(len(ag._cascade_cache.index), 0)

                # Mid-flight PHOTOAGENT_API_OFFLINE=1 must not publish under offline fingerprint
                ag._cascade_cache = CascadeCache(str(Path(td) / "c_off"), max_entries=8)

                def _flip_offline(*_a, **_kw):
                    os.environ["PHOTOAGENT_API_OFFLINE"] = "1"
                    return edited

                ad_off = mock.MagicMock()
                ad_off.is_available.return_value = True
                ad_off.edit.side_effect = _flip_offline
                with mock.patch.object(ag.editor.registry, "get_adapter", return_value=ad_off):
                    ag._run_editor_with_orchestration(img, {"prompt": "vivid"})
                    self.assertEqual(len(ag._cascade_cache.index), 0)
                    act_offline = {"prompt": "vivid"}
                    out_off = ag._run_editor_with_orchestration(img, act_offline)
                    self.assertTrue(act_offline["metadata"].get("edit_failed"))
                    self.assertEqual(out_off.tobytes(), img.tobytes())

            # 4) Concurrent CascadeCache get_with_metadata vs put must keep pixels+meta consistent
            race_cache = CascadeCache(str(Path(td) / "c_race"), max_entries=8)
            img_a = Image.new("RGB", (32, 32), (10, 20, 30))
            img_b = Image.new("RGB", (12, 12), (200, 100, 50))
            race_cache.put(
                img, "ed", {"prompt": "x"}, img_a, result_metadata={"selected_editor": "A"}
            )
            entered_open = threading.Event()
            allow_open = threading.Event()
            real_open = Image.open
            first_open_done = [False]

            def _paused_open(*args, **kwargs):
                if not first_open_done[0]:
                    first_open_done[0] = True
                    entered_open.set()
                    allow_open.wait(timeout=5.0)
                return real_open(*args, **kwargs)

            reader_res = {}

            def _reader():
                reader_res["val"] = race_cache.get_with_metadata(img, "ed", {"prompt": "x"})

            with mock.patch("photoagent.sub_agents.cache.Image.open", side_effect=_paused_open):
                t = threading.Thread(target=_reader)
                t.start()
                self.assertTrue(entered_open.wait(timeout=5.0))
                race_cache.put(
                    img,
                    "ed",
                    {"prompt": "x"},
                    img_b,
                    result_metadata={
                        "selected_editor": "B",
                        "geom_crop": {"aspect_ratio": "1:1"},
                    },
                )
                allow_open.set()
                t.join(timeout=5.0)

            r_img, r_meta = reader_res["val"]
            self.assertEqual(r_img.size, (32, 32))
            self.assertEqual(r_meta.get("selected_editor"), "A")
            self.assertNotIn("geom_crop", r_meta)
            s_img, s_meta = race_cache.get_with_metadata(img, "ed", {"prompt": "x"})
            self.assertEqual(s_img.size, (12, 12))
            self.assertEqual(s_meta.get("selected_editor"), "B")
            self.assertEqual(s_meta.get("geom_crop", {}).get("aspect_ratio"), "1:1")

        # 5) Missing baseline quality or mismatched metric subsets must never manufacture gains
        ev = CombinedQualityEvaluator({
            "use_clip": False,
            "use_aesthetic": False,
            "use_imagereward": False,
            "use_brisque": False,
            "ugc": {"enabled": False},
            "realism": {"enable": False},
            "preference": {"enable": False},
            "style_consistency": {"enable": False},
            "pairwise": {
                "enable": True,
                "instruction_judge": {"enable": False, "local_fallback": False},
                "arcface": {"enable": False},
            },
            "weights": {"brisque": 0.8, "resnet_identity": 0.2},
            "min_improvement": {"overall": 0.008, "overall_margin": 0.006},
        })
        ev.local_evaluator = mock.MagicMock(
            use_clip=False, use_aesthetic=False, use_imagereward=False, use_brisque=True
        )
        ev.local_evaluator.score.side_effect = [
            {
                "clip_score": 0.0,
                "aesthetic_score": 0.0,
                "imagereward_score": 0.0,
                "brisque_score": None,
                "overall_score": 0.0,
            },
            {
                "clip_score": 0.0,
                "aesthetic_score": 0.0,
                "imagereward_score": 0.0,
                "brisque_score": 0.50,
                "overall_score": 0.5,
            },
        ]
        ev._pair_resnet = mock.MagicMock()
        ev._pair_resnet.compute.return_value = 1.0
        base_miss = ev.score(img)
        cand_rec = ev.score(img, before_image=img, instruction="brighten")
        self.assertFalse(base_miss.get("quality_available"))
        self.assertTrue(cand_rec.get("quality_available"))
        ok_miss, _r_miss, _d_miss = ev.improvement_acceptable(base_miss, cand_rec)
        self.assertFalse(ok_miss)

        # Partial subset overlap: clip=0.30 on both, brisque failed on baseline -> 0.000 delta
        ev2 = CombinedQualityEvaluator({
            "use_clip": False,
            "use_aesthetic": False,
            "use_imagereward": False,
            "use_brisque": False,
            "ugc": {"enabled": False},
            "realism": {"enable": False},
            "preference": {"enable": False},
            "style_consistency": {"enable": False},
            "pairwise": {
                "enable": True,
                "instruction_judge": {"enable": False, "local_fallback": False},
                "arcface": {"enable": False},
            },
            "weights": {"clip": 0.2, "brisque": 0.8, "resnet_identity": 0.2},
            "min_improvement": {"overall": 0.008, "overall_margin": 0.006},
        })
        ev2.local_evaluator = mock.MagicMock(
            use_clip=True, use_aesthetic=False, use_imagereward=False, use_brisque=True
        )
        ev2.local_evaluator.score.side_effect = [
            {
                "clip_score": 0.30,
                "aesthetic_score": 0.0,
                "imagereward_score": 0.0,
                "brisque_score": None,
                "overall_score": 0.30,
            },
            {
                "clip_score": 0.30,
                "aesthetic_score": 0.0,
                "imagereward_score": 0.0,
                "brisque_score": 0.10,
                "overall_score": 0.78,
            },
        ]
        ev2._pair_resnet = mock.MagicMock()
        ev2._pair_resnet.compute.return_value = 1.0
        b2 = ev2.score(img)
        c2 = ev2.score(img, before_image=img, instruction="brighten")
        ok2, _r2, d2 = ev2.improvement_acceptable(b2, c2)
        self.assertFalse(ok2)
        self.assertAlmostEqual(d2["overall_score"], 0.0, places=6)

    def test_v6_conflicting_aliases_exec_catalog_ugc_bool_agent_agg_cred_rot_and_dual_cache(self):
        from photoagent.agent import SimpleImageEditingAgent
        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import deep_merge, load_agent_config_file
        from photoagent.retouch import _build_adapters
        from photoagent.sub_agents.cache import CascadeCache
        from photoagent.sub_agents.editor_pools import resolve_editor_profiles
        from photoagent.sub_agents.evaluation import (
            CombinedQualityEvaluator,
            LocalUGCEvaluator,
        )
        from photoagent.sub_agents.execution_common import merge_endpoint_config
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor

        img = Image.new("RGB", (32, 32), (80, 90, 100))
        edited = Image.new("RGB", (32, 32), (160, 170, 180))

        # 1) Conflicting URL aliases in base must drop inherited credentials on override
        conflicting = {
            "enabled": True,
            "base_url": "https://new.invalid/v1",
            "vllm_base_url": "https://old.invalid/v1",
            "vllm_api_key_env": "PHOTOAGENT_UGC_VLLM_KEY",
        }
        with mock.patch.dict(
            os.environ, {"PHOTOAGENT_UGC_VLLM_KEY": "sk-synth-ugc-conflict"}, clear=True
        ):
            for ov in (
                {"vllm_base_url": "https://new.invalid/v1"},
                {"base_url": "https://new.invalid/v1"},
            ):
                dm = deep_merge(conflicting, ov)
                self.assertNotIn("vllm_api_key_env", dm)
                mm = merge_endpoint_config(conflicting, ov)
                self.assertNotIn("vllm_api_key_env", mm)
                ev_u = LocalUGCEvaluator(dm)
                self.assertEqual(ev_u.vllm_base_url, "https://new.invalid/v1")
                self.assertEqual(ev_u.vllm_api_key, "")

                captured = {}

                class _Resp:
                    status_code = 200

                    def json(self):
                        return {"choices": [{"message": {"content": "good"}}]}

                def _fake_post(url, headers=None, **_kw):
                    captured["url"] = url
                    captured["headers"] = dict(headers or {})
                    return _Resp()

                with mock.patch("requests.post", side_effect=_fake_post):
                    ev_u.score(img)
                self.assertTrue(captured["url"].startswith("https://new.invalid/v1"))
                self.assertNotIn("Authorization", captured["headers"])

        # 2) Empty or cv2-only exec_editors never borrows nano_banana from simple_editors
        retouch_cfg = load_agent_config_file("retouch")
        empty_exec = deep_merge(retouch_cfg, {"editor": {"exec_editors": []}})
        self.assertEqual(resolve_editor_profiles(empty_exec, "exec"), [])
        rt_exec_empty = build_editor_runtime_config(empty_exec["editor"], empty_exec, "exec")
        self.assertEqual(rt_exec_empty.get("editors"), [])
        self.assertEqual(HybridImageEditor(rt_exec_empty).registry.list_all(), [])

        cv2_only = deep_merge(
            retouch_cfg,
            {"editor": {"exec_editors": [{"name": "cv2", "model_type": "cv2"}]}},
        )
        names_cv2 = [p["name"] for p in resolve_editor_profiles(cv2_only, "exec")]
        self.assertEqual(names_cv2, ["cv2"])

        # 3) Strict Boolean validation on evaluator.ugc.enabled prevents remote submission
        with mock.patch.dict(
            os.environ, {"PHOTOAGENT_UGC_VLLM_KEY": "sk-synth-ugc-bool"}, clear=True
        ):
            for falsy in (False, "false", "off", "0"):
                ev_off = CombinedQualityEvaluator({
                    "use_clip": False,
                    "use_aesthetic": False,
                    "use_imagereward": False,
                    "use_brisque": False,
                    "weights": {"ugc": 1.0, "aesthetic": 0.0},
                    "ugc": {
                        "enabled": falsy,
                        "vllm_base_url": "https://ugc.invalid/v1",
                        "vllm_api_key_env": "PHOTOAGENT_UGC_VLLM_KEY",
                    },
                })
                self.assertEqual(ev_off.weight_ugc, 0.0)
                with mock.patch(
                    "requests.post", side_effect=AssertionError("must not submit")
                ):
                    ev_off.score(img)
            with self.assertRaises(ValueError):
                CombinedQualityEvaluator({
                    "use_clip": False,
                    "use_aesthetic": False,
                    "use_imagereward": False,
                    "use_brisque": False,
                    "ugc": {
                        "enabled": "flase",
                        "vllm_base_url": "https://ugc.invalid/v1",
                    },
                })

        # 4) Agent _aggregate_eval_details preserves comparability for repeat=1 and repeat=2
        ev_cmp = CombinedQualityEvaluator({
            "use_clip": False,
            "use_aesthetic": False,
            "use_imagereward": False,
            "use_brisque": False,
            "ugc": {"enabled": False},
            "realism": {"enable": False},
            "preference": {"enable": False},
            "style_consistency": {"enable": False},
            "pairwise": {
                "enable": True,
                "instruction_judge": {"enable": False, "local_fallback": False},
                "arcface": {"enable": False},
            },
            "weights": {"clip": 0.2, "brisque": 0.8, "resnet_identity": 0.2},
            "min_improvement": {"overall": 0.008, "overall_margin": 0.006},
        })
        ev_cmp.local_evaluator = mock.MagicMock(
            use_clip=True, use_aesthetic=False, use_imagereward=False, use_brisque=True
        )
        ev_cmp.local_evaluator.score.side_effect = [
            {
                "clip_score": 0.30,
                "aesthetic_score": 0.0,
                "imagereward_score": 0.0,
                "brisque_score": None,
                "overall_score": 0.30,
            },
            {
                "clip_score": 0.30,
                "aesthetic_score": 0.0,
                "imagereward_score": 0.0,
                "brisque_score": 0.10,
                "overall_score": 0.78,
            },
            {
                "clip_score": 0.30,
                "aesthetic_score": 0.0,
                "imagereward_score": 0.0,
                "brisque_score": 0.10,
                "overall_score": 0.78,
            },
        ]
        ev_cmp._pair_resnet = mock.MagicMock()
        ev_cmp._pair_resnet.compute.return_value = 1.0
        base_d = ev_cmp.score(img)
        c_d1 = ev_cmp.score(edited, before_image=img, instruction="brighten")
        c_d2 = ev_cmp.score(edited, before_image=img, instruction="brighten")
        for details_batch in ([c_d1], [c_d1, c_d2]):
            agg = SimpleImageEditingAgent._aggregate_eval_details(details_batch)
            self.assertIn("_non_id_terms", agg)
            self.assertTrue(agg.get("quality_available"))
            ok_agg, _r_agg, d_agg = ev_cmp.improvement_acceptable(base_d, agg)
            self.assertFalse(ok_agg)
            self.assertAlmostEqual(d_agg["overall_score"], 0.0, places=6)

        # 5) Symmetric credential refresh across add / rotate / remove on long-lived HybridEditor
        he_cred = HybridImageEditor({
            "routing": {"allow_api": True},
            "fallback_editor": "gpt_image1",
            "editors": [
                {
                    "name": "gpt_image1",
                    "display_name": "GPT-Image-1",
                    "model_type": "openai_image",
                    "op_strengths": ["semantic_edit"],
                    "api_config": {"api_key": "env:OPENAI_API_KEY"},
                }
            ],
        })
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                _build_adapters([], ["gpt_image1"], editor=he_cred, allow_api=True), {}
            )
            ad0 = he_cred.registry.get_adapter("gpt_image1")
            self.assertIsNotNone(ad0)
            self.assertFalse(ad0.is_available())
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-key-one"}, clear=True):
            ed1 = _build_adapters([], ["gpt_image1"], editor=he_cred, allow_api=True)
            self.assertIn("gpt_image1", ed1)
            self.assertEqual(ed1["gpt_image1"]._editor.api_key, "sk-key-one")
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-key-two"}, clear=True):
            ed2 = _build_adapters([], ["gpt_image1"], editor=he_cred, allow_api=True)
            self.assertIn("gpt_image1", ed2)
            self.assertEqual(ed2["gpt_image1"]._editor.api_key, "sk-key-two")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                _build_adapters([], ["gpt_image1"], editor=he_cred, allow_api=True), {}
            )
            ad_removed = he_cred.registry.get_adapter("gpt_image1")
            self.assertFalse(ad_removed.is_available())

        # 6) Dual-tool selection with distinct display_name caches under canonical registry name
        with tempfile.TemporaryDirectory() as td:
            ag_dual = object.__new__(SimpleImageEditingAgent)
            ag_dual._cascade_cache = CascadeCache(str(Path(td) / "c_dual"), max_entries=8)
            ag_dual._use_dual_tool_selection = True
            ag_dual._current_image_analysis = None
            ag_dual.editor = HybridImageEditor({
                "routing": {"allow_api": True},
                "fallback_editor": "gpt_image1",
                "editors": [
                    {
                        "name": "gpt_image1",
                        "display_name": "GPT-Image-1",
                        "model_type": "openai_image",
                        "op_strengths": ["semantic_edit"],
                        "api_config": {"api_key": "env:OPENAI_API_KEY"},
                    }
                ],
            })
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-dual"}, clear=True):
                ad_dual = mock.MagicMock()
                ad_dual.is_available.return_value = True
                ad_dual.edit.return_value = edited
                with mock.patch.object(
                    ag_dual.editor.registry, "get_adapter", return_value=ad_dual
                ):
                    for _ in range(3):
                        act_d = {"prompt": "warm golden hour"}
                        out_d = ag_dual._run_editor_with_orchestration(img, act_d)
                        self.assertEqual(out_d.tobytes(), edited.tobytes())
                        self.assertEqual(act_d["metadata"]["selected_editor"], "gpt_image1")
                    self.assertEqual(ad_dual.edit.call_count, 1)
                    self.assertEqual(len(ag_dual._cascade_cache.index), 1)

    def test_v7_null_aliases_op_bools_intermittent_repeats_ranking_soft_accept_final_gemini(self):
        from photoagent.agent import SimpleImageEditingAgent
        from photoagent.config_loader import deep_merge, read_config_with_extends
        from photoagent.result_serialization import build_repro_sidecar_meta
        from photoagent.retouch import _build_adapters
        from photoagent.service import PhotoAgentService
        from photoagent.sub_agents.evaluation import (
            CombinedQualityEvaluator,
            LocalUGCEvaluator,
        )
        from photoagent.sub_agents.execution_common import merge_endpoint_config
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor
        from photoagent.types import EditRequest

        img = Image.new("RGB", (32, 32), (80, 90, 100))
        edited = Image.new("RGB", (32, 32), (160, 170, 180))

        # 1) Null alias clearing (Python override + YAML extends + both mergers + HTTP)
        base_conflict = {
            "enabled": True,
            "base_url": "https://new.invalid/v1",
            "vllm_base_url": "https://old.invalid/v1",
            "vllm_api_key_env": "PHOTOAGENT_UGC_VLLM_KEY",
        }
        with mock.patch.dict(
            os.environ, {"PHOTOAGENT_UGC_VLLM_KEY": "sk-synth-null-clear"}, clear=True
        ):
            dm_null = deep_merge(base_conflict, {"vllm_base_url": None})
            mm_null = merge_endpoint_config(base_conflict, {"vllm_base_url": None})
            self.assertNotIn("vllm_api_key_env", dm_null)
            self.assertNotIn("vllm_api_key_env", mm_null)

            with tempfile.TemporaryDirectory() as td:
                parent_y = Path(td) / "parent.yaml"
                child_y = Path(td) / "child.yaml"
                parent_y.write_text(
                    "evaluator:\n"
                    "  ugc:\n"
                    "    enabled: true\n"
                    "    base_url: https://new.invalid/v1\n"
                    "    vllm_base_url: https://old.invalid/v1\n"
                    "    vllm_api_key_env: PHOTOAGENT_UGC_VLLM_KEY\n",
                    encoding="utf-8",
                )
                child_y.write_text(
                    "extends: parent.yaml\n"
                    "evaluator:\n"
                    "  ugc:\n"
                    "    vllm_base_url: null\n",
                    encoding="utf-8",
                )
                yaml_merged = read_config_with_extends(str(child_y))
                ugc_cfg = yaml_merged["evaluator"]["ugc"]
                self.assertNotIn("vllm_api_key_env", ugc_cfg)

                ev_null = LocalUGCEvaluator(ugc_cfg)
                self.assertEqual(ev_null.vllm_base_url, "https://new.invalid/v1")
                self.assertEqual(ev_null.vllm_api_key, "")
                seen = {}

                class _Resp:
                    status_code = 200

                    def json(self):
                        return {"choices": [{"message": {"content": "good"}}]}

                def _fake_post(url, headers=None, **_kw):
                    seen["url"] = url
                    seen["headers"] = dict(headers or {})
                    return _Resp()

                with mock.patch("requests.post", side_effect=_fake_post):
                    ev_null.score(img)
                self.assertTrue(seen["url"].startswith("https://new.invalid/v1"))
                self.assertNotIn("Authorization", seen["headers"])

            # Symmetric: clearing higher-priority cred alias drops inherited destination
            base_cred_conflict = {
                "base_url": "https://old.invalid/v1",
                "api_key": "sk-lower",
                "vllm_api_key": "sk-higher",
            }
            dm_cnull = deep_merge(base_cred_conflict, {"vllm_api_key": None})
            self.assertNotIn("base_url", dm_cnull)
            self.assertEqual(LocalUGCEvaluator(dm_cnull).vllm_base_url, "")

        # 2) Operational quoted disablement switches + ugc.strict normalization
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "in.png"
            out_p = Path(td) / "out.png"
            img.save(src_p, format="PNG")
            stub = mock.MagicMock()
            stub.config = {
                "retouch": {
                    "enable": "flase",
                    "holistic_gears": ["standard"],
                    "use_scene_recipes": True,
                }
            }
            with self.assertRaises(ValueError):
                PhotoAgentService(agent=stub).edit(
                    EditRequest(str(src_p), str(out_p), gear="standard")
                )

            he_false = HybridImageEditor({
                "editors": [],
                "use_dual_tool_selection": "false",
            })
            self.assertFalse(he_false._use_dual_tool_selection)
            with self.assertRaises(ValueError):
                HybridImageEditor({"editors": [], "use_dual_tool_selection": "flase"})

            for falsy_s in (False, "false", "off", "0"):
                ugc_s = LocalUGCEvaluator({
                    "enabled": True,
                    "strict": falsy_s,
                    "vllm_base_url": "https://ugc.invalid/v1",
                })
                self.assertFalse(ugc_s.strict)
                with mock.patch("requests.post", side_effect=TimeoutError("timeout")):
                    res_s = ugc_s.score(img)
                self.assertIs(res_s.get("available"), False)

            with mock.patch("requests.post", side_effect=AssertionError("must not submit")):
                with self.assertRaises(ValueError):
                    LocalUGCEvaluator({
                        "enabled": True,
                        "strict": "flase",
                        "vllm_base_url": "https://ugc.invalid/v1",
                    })

        # 3) Intermittent metric outage within eval_repeat=2 recomputes over common terms
        ev = CombinedQualityEvaluator({
            "use_clip": False,
            "use_aesthetic": False,
            "use_imagereward": False,
            "use_brisque": False,
            "ugc": {"enabled": False},
            "realism": {"enable": False},
            "preference": {"enable": False},
            "style_consistency": {"enable": False},
            "pairwise": {
                "enable": True,
                "instruction_judge": {"enable": False, "local_fallback": False},
                "arcface": {"enable": False},
            },
            "weights": {"clip": 0.2, "brisque": 0.8, "resnet_identity": 0.2},
            "min_improvement": {"overall": 0.008, "overall_margin": 0.006},
        })
        ev.local_evaluator = mock.MagicMock(
            use_clip=True, use_aesthetic=False, use_imagereward=False, use_brisque=True
        )
        ev._pair_resnet = mock.MagicMock()
        ev._pair_resnet.compute.return_value = 1.0
        for order in ([None, 0.10], [0.10, None]):
            ev.local_evaluator.score.side_effect = [
                {
                    "clip_score": 0.30,
                    "aesthetic_score": 0.0,
                    "imagereward_score": 0.0,
                    "brisque_score": None,
                    "overall_score": 0.30,
                },
                {
                    "clip_score": 0.30,
                    "aesthetic_score": 0.0,
                    "imagereward_score": 0.0,
                    "brisque_score": order[0],
                    "overall_score": 0.30 if order[0] is None else 0.78,
                },
                {
                    "clip_score": 0.30,
                    "aesthetic_score": 0.0,
                    "imagereward_score": 0.0,
                    "brisque_score": order[1],
                    "overall_score": 0.30 if order[1] is None else 0.78,
                },
            ]
            b_d = ev.score(img)
            r1 = ev.score(edited, before_image=img, instruction="brighten")
            r2 = ev.score(edited, before_image=img, instruction="brighten")
            agg = SimpleImageEditingAgent._aggregate_eval_details([r1, r2])
            self.assertAlmostEqual(agg["overall_score"], 0.30, places=6)
            ok_rep, _reason_rep, deltas_rep = ev.improvement_acceptable(b_d, agg)
            self.assertFalse(ok_rep)
            self.assertAlmostEqual(deltas_rep["overall_score"], 0.0, places=6)

        # 4) Two-candidate comparable gain ranking (both orders) + soft-accept rejection
        ag_rank = object.__new__(SimpleImageEditingAgent)
        ag_rank._session_gear = "none"
        ag_rank._judge_vote_weight = 0.0
        ag_rank._session_accepted_content = False
        ag_rank._session_accepted_look = False
        ag_rank._session_accepted_pose = False
        ag_rank._session_accepted_remove = False
        act_a = {"prompt": "edit A", "instruction_type": "lighting"}
        act_b = {"prompt": "edit B", "instruction_type": "lighting"}
        # Baseline 0.140: A has cmp_gain 0.000 (anchored 0.140), B has cmp_gain +0.080 (0.220)
        cand_a = (
            "A",
            act_a,
            0.300,
            edited,
            [0.300],
            {"overall_score": 0.300, "_comparable_gain": 0.0, "_comparable_overall": 0.140},
        )
        cand_b = (
            "B",
            act_b,
            0.220,
            edited,
            [0.220],
            {"overall_score": 0.220, "_comparable_gain": 0.080},
        )
        self.assertEqual(ag_rank._rank_candidates_for_gear([cand_a, cand_b])[0][0], "B")
        self.assertEqual(ag_rank._rank_candidates_for_gear([cand_b, cand_a])[0][0], "B")

        for g_name in ("vivid", "bold"):
            ag_rank._session_gear = g_name
            ok_sa, _r_sa = ag_rank._gear_soft_accept(
                gain_ok=False,
                gain_reason="overall_score(incomparable: missing usable quality metrics)",
                deltas={},
                cand_detail={"_incomparable": True, "quality_available": True},
                action={"prompt": "remove trash can", "instruction_type": "object_remove"},
            )
            self.assertFalse(ok_sa)

        # 5) Comparable final improvement + sidecar consistency
        ev.local_evaluator.score.side_effect = [
            {
                "clip_score": 0.30,
                "aesthetic_score": 0.0,
                "imagereward_score": 0.0,
                "brisque_score": None,
                "overall_score": 0.30,
            },
            {
                "clip_score": 0.33,
                "aesthetic_score": 0.0,
                "imagereward_score": 0.0,
                "brisque_score": 0.10,
                "overall_score": 0.786,
            },
        ]
        init_d = ev.score(img)
        fin_d = ev.score(edited)
        cmp_i, cmp_f, cmp_err = ev.comparable_overall_scores(init_d, fin_d)
        self.assertIsNone(cmp_err)
        self.assertAlmostEqual(cmp_f - cmp_i, 0.030, places=6)
        sc_meta = build_repro_sidecar_meta(
            config={},
            config_path=None,
            user_prompt="brighten",
            initial_score=cmp_i,
            final_score=cmp_f,
            edit_history=[],
            edit_summary=None,
            total_improvement=cmp_f - cmp_i,
            raw_initial_score=init_d["overall_score"],
            raw_final_score=fin_d["overall_score"],
        )
        self.assertAlmostEqual(sc_meta["total_improvement"], 0.030, places=6)
        self.assertAlmostEqual(sc_meta["final_score"], 0.330, places=6)
        self.assertAlmostEqual(sc_meta["raw_final_score"], 0.786, places=6)

        # 6) Bundled nano_banana (Gemini) credential add / rotate / remove lifecycle
        he_gem = HybridImageEditor({
            "routing": {"allow_api": True},
            "fallback_editor": "nano_banana",
            "editors": [
                {
                    "name": "nano_banana",
                    "display_name": "Nano Banana",
                    "model_type": "nano_banana",
                    "op_strengths": ["semantic_edit"],
                    "api_config": {"api_key": "env:GEMINI_API_KEY"},
                }
            ],
        })
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                _build_adapters([], ["nano_banana"], editor=he_gem, allow_api=True), {}
            )
            self.assertFalse(he_gem.registry.get_adapter("nano_banana").is_available())
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "gem-key-1"}, clear=True):
            g1 = _build_adapters([], ["nano_banana"], editor=he_gem, allow_api=True)
            self.assertIn("nano_banana", g1)
            self.assertEqual(g1["nano_banana"]._editor.api_key, "gem-key-1")
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "gem-key-2"}, clear=True):
            g2 = _build_adapters([], ["nano_banana"], editor=he_gem, allow_api=True)
            self.assertIn("nano_banana", g2)
            self.assertEqual(g2["nano_banana"]._editor.api_key, "gem-key-2")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                _build_adapters([], ["nano_banana"], editor=he_gem, allow_api=True), {}
            )
            self.assertFalse(he_gem.registry.get_adapter("nano_banana").is_available())

    def test_v8_provider_switch_memory_bools_best_effort_intermittent_rank_official_rep_sidecar(
        self,
    ):
        from photoagent.agent import (
            SimpleImageEditingAgent,
            evaluate_best_effort_candidate_safety,
            resolve_accept_best_effort,
        )
        from photoagent.agent_components import (
            initialize_memory_components,
            initialize_model_performance_memory,
        )
        from photoagent.config_loader import deep_merge, read_config_with_extends
        from photoagent.providers import VLMClient
        from photoagent.retouch import _build_adapters
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.execution_common import merge_endpoint_config
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor

        img = Image.new("RGB", (32, 32), (80, 90, 100))
        edited = Image.new("RGB", (32, 32), (160, 170, 180))

        # 1) Provider-only override drops inherited literal credential across YAML & Python
        base_prov = {
            "provider": "openai",
            "api_key": "literal-openai-only",
            "base_url": "https://openai-relay.invalid/v1",
        }
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-anth-env"}, clear=True):
            dm_p = deep_merge(base_prov, {"provider": "anthropic"})
            mm_p = merge_endpoint_config(base_prov, {"provider": "anthropic"})
            for merged in (dm_p, mm_p):
                self.assertNotIn("api_key", merged)
                self.assertNotIn("base_url", merged)
                client = VLMClient(merged)
                self.assertEqual(client.resolved.name, "anthropic")
                self.assertEqual(client.resolved.api_key, "sk-anth-env")

            # Same-provider alias (claude -> anthropic) keeps intentional key
            same_p = deep_merge(
                {"provider": "claude", "api_key": "sk-same-anth"}, {"provider": "anthropic"}
            )
            self.assertEqual(same_p.get("api_key"), "sk-same-anth")

            with tempfile.TemporaryDirectory() as td:
                p_yaml = Path(td) / "parent.yaml"
                c_yaml = Path(td) / "child.yaml"
                p_yaml.write_text(
                    "perceiver:\n"
                    "  provider: openai\n"
                    "  api_key: literal-openai-only\n",
                    encoding="utf-8",
                )
                c_yaml.write_text(
                    "extends: parent.yaml\n"
                    "perceiver:\n"
                    "  provider: anthropic\n",
                    encoding="utf-8",
                )
                y_cfg = read_config_with_extends(str(c_yaml))
                self.assertNotIn("api_key", y_cfg["perceiver"])
                self.assertEqual(VLMClient(y_cfg["perceiver"]).resolved.api_key, "sk-anth-env")

        # 2) Persistent memory strict booleans + empty store stays operational (is not None)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"PHOTOAGENT_HOME": td}, clear=True):
                for falsy in (False, "false", "off", "0"):
                    comps = initialize_memory_components(
                        {
                            "memory": {
                                "episodic": {"enable": falsy},
                                "editor": {"enable": falsy},
                                "task": {"enable": falsy},
                                "archetype": {"enable": falsy},
                                "visual_reflection": {"enable": falsy},
                            }
                        },
                        load_strategy_library=lambda _p: {},
                    )
                    self.assertIsNone(comps["episodic_memory"])
                    self.assertIsNone(comps["editor_memory"])
                    self.assertIsNone(comps["archetype_memory"])
                    self.assertFalse(comps["enable_visual_reflection"])
                    mp = initialize_model_performance_memory(
                        {"memory": {"model_performance": {"enable": falsy}}}
                    )
                    self.assertIsNone(getattr(mp, "save_path", None))

                with self.assertRaises(ValueError):
                    initialize_memory_components(
                        {"memory": {"episodic": {"enable": "flase"}}},
                        load_strategy_library=lambda _p: {},
                    )
                with self.assertRaises(ValueError):
                    initialize_memory_components(
                        {"memory": {"episodic": {"enable": False, "vector": {"enable": "flase"}}}},
                        load_strategy_library=lambda _p: {},
                    )
                with self.assertRaises(ValueError):
                    initialize_model_performance_memory(
                        {"memory": {"model_performance": {"enable": "flase"}}}
                    )

                enabled_empty = initialize_memory_components(
                    {"memory": {"episodic": {"enable": True}}},
                    load_strategy_library=lambda _p: {},
                )
                self.assertIsNotNone(enabled_empty["episodic_memory"])
                self.assertEqual(len(enabled_empty["episodic_memory"]), 0)

        # 3) accept_best_effort_on_exhaust strict bool + never restores incomparable candidates
        for falsy in (False, "false", "off", "0"):
            self.assertFalse(
                resolve_accept_best_effort(
                    config={"accept_best_effort_on_exhaust": falsy}, max_steps=1
                )
            )
        with self.assertRaises(ValueError):
            resolve_accept_best_effort(
                config={"accept_best_effort_on_exhaust": "flase"}, max_steps=1
            )
        safe_inc, reason_inc = evaluate_best_effort_candidate_safety(
            original_image=img,
            candidate={
                "image": edited,
                "improvement": 0.0,
                "incomparable": True,
                "reject_reason": "overall_score(incomparable: missing usable quality metrics)",
            },
        )
        self.assertFalse(safe_inc)
        self.assertEqual(reason_inc, "incomparable_quality")

        # 4) Intermittent-repeat aggregation + multi-candidate ranking clears stale selection_score
        ev = CombinedQualityEvaluator({
            "use_clip": False,
            "use_aesthetic": False,
            "use_imagereward": False,
            "use_brisque": False,
            "ugc": {"enabled": False},
            "realism": {"enable": False},
            "preference": {"enable": False},
            "style_consistency": {"enable": False},
            "pairwise": {
                "enable": True,
                "instruction_judge": {"enable": False, "local_fallback": False},
                "arcface": {"enable": False},
            },
            "weights": {"clip": 0.2, "brisque": 0.8, "resnet_identity": 0.2},
            "min_improvement": {"overall": 0.008, "overall_margin": 0.006},
        })
        ev.local_evaluator = mock.MagicMock(
            use_clip=True, use_aesthetic=False, use_imagereward=False, use_brisque=True
        )
        ev._pair_resnet = mock.MagicMock()
        ev._pair_resnet.compute.return_value = 1.0
        ag_r = object.__new__(SimpleImageEditingAgent)
        ag_r._session_gear = "none"
        ag_r._judge_vote_weight = 0.0
        ag_r._session_accepted_content = False
        ag_r._session_accepted_look = False
        ag_r._session_accepted_pose = False
        ag_r._session_accepted_remove = False
        for order in ([None, 0.10], [0.10, None]):
            ev.local_evaluator.score.side_effect = [
                {
                    "clip_score": 0.30,
                    "aesthetic_score": 0.0,
                    "imagereward_score": 0.0,
                    "brisque_score": None,
                    "overall_score": 0.30,
                },
                {
                    "clip_score": 0.30,
                    "aesthetic_score": 0.0,
                    "imagereward_score": 0.0,
                    "brisque_score": order[0],
                    "overall_score": 0.30 if order[0] is None else 0.78,
                },
                {
                    "clip_score": 0.30,
                    "aesthetic_score": 0.0,
                    "imagereward_score": 0.0,
                    "brisque_score": order[1],
                    "overall_score": 0.30 if order[1] is None else 0.78,
                },
                {
                    "clip_score": 0.38,
                    "aesthetic_score": 0.0,
                    "imagereward_score": 0.0,
                    "brisque_score": None,
                    "overall_score": 0.38,
                },
                {
                    "clip_score": 0.38,
                    "aesthetic_score": 0.0,
                    "imagereward_score": 0.0,
                    "brisque_score": None,
                    "overall_score": 0.38,
                },
            ]
            b_d = ev.score(img)
            a_agg = SimpleImageEditingAgent._aggregate_eval_details([
                ev.score(edited, before_image=img, instruction="A"),
                ev.score(edited, before_image=img, instruction="A"),
            ])
            b_agg = SimpleImageEditingAgent._aggregate_eval_details([
                ev.score(edited, before_image=img, instruction="B"),
                ev.score(edited, before_image=img, instruction="B"),
            ])
            self.assertNotIn("selection_score", a_agg)
            cb_a, ca_a, _ = ev.comparable_overall_scores(b_d, a_agg)
            cb_b, ca_b, _ = ev.comparable_overall_scores(b_d, b_agg)
            a_agg["_comparable_overall"] = float(b_d["overall_score"] + (ca_a - cb_a))
            b_agg["_comparable_overall"] = float(b_d["overall_score"] + (ca_b - cb_b))
            ca = ("A", {"prompt": "A", "instruction_type": "lighting"}, 0.30, edited, [0.30], a_agg)
            cb = ("B", {"prompt": "B", "instruction_type": "lighting"}, 0.38, edited, [0.38], b_agg)
            self.assertEqual(ag_r._rank_candidates_for_gear([ca, cb])[0][0], "B")
            self.assertEqual(ag_r._rank_candidates_for_gear([cb, ca])[0][0], "B")

        # 5) Alternate official origins (DashScope intl & BytePlus Ark) + Replicate credentials
        he_alt = HybridImageEditor({
            "routing": {"allow_api": True},
            "fallback_editor": "ds_intl",
            "editors": [
                {
                    "name": "ds_intl",
                    "model_type": "dashscope_image",
                    "op_strengths": ["semantic_edit"],
                    "api_config": {"base_url": "https://dashscope-intl.aliyuncs.com"},
                },
                {
                    "name": "ark_bp",
                    "model_type": "ark_image",
                    "op_strengths": ["semantic_edit"],
                    "api_config": {"base_url": "https://ark.ap-southeast.bytepluses.com/api/v3"},
                },
                {
                    "name": "rep_blank",
                    "model_type": "replicate",
                    "op_strengths": ["semantic_edit"],
                    "api_config": {"model_id": "owner/model:v1", "api_key": ""},
                },
                {
                    "name": "rep_alt",
                    "model_type": "replicate",
                    "op_strengths": ["semantic_edit"],
                    "api_config": {"model_id": "owner/model:v1", "api_key_env": "SYN_ALTERNATE"},
                },
            ],
        })
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                _build_adapters([], ["ds_intl", "ark_bp"], editor=he_alt, allow_api=True), {}
            )
        with mock.patch.dict(
            os.environ,
            {
                "DASHSCOPE_API_KEY": "ds-k1",
                "ARK_API_KEY": "ark-k1",
                "REPLICATE_API_TOKEN": "rep-ambient",
                "SYN_ALTERNATE": "rep-alt-1",
            },
            clear=True,
        ):
            ads1 = _build_adapters(
                [], ["ds_intl", "ark_bp", "rep_blank", "rep_alt"], editor=he_alt, allow_api=True
            )
            self.assertEqual(ads1["ds_intl"]._editor.api_key, "ds-k1")
            self.assertEqual(ads1["ark_bp"]._editor.api_key, "ark-k1")
            self.assertNotIn("rep_blank", ads1)
            self.assertEqual(ads1["rep_alt"]._api_key, "rep-alt-1")
        with mock.patch.dict(
            os.environ,
            {
                "DASHSCOPE_API_KEY": "ds-k2",
                "ARK_API_KEY": "ark-k2",
                "REPLICATE_API_TOKEN": "rep-ambient",
                "SYN_ALTERNATE": "rep-alt-2",
            },
            clear=True,
        ):
            ads2 = _build_adapters(
                [], ["ds_intl", "ark_bp", "rep_blank", "rep_alt"], editor=he_alt, allow_api=True
            )
            self.assertEqual(ads2["ds_intl"]._editor.api_key, "ds-k2")
            self.assertEqual(ads2["ark_bp"]._editor.api_key, "ark-k2")
            self.assertNotIn("rep_blank", ads2)
            self.assertEqual(ads2["rep_alt"]._api_key, "rep-alt-2")
        with mock.patch.dict(
            os.environ, {"REPLICATE_API_TOKEN": "rep-ambient"}, clear=True
        ):
            ads3 = _build_adapters(
                [], ["ds_intl", "ark_bp", "rep_blank", "rep_alt"], editor=he_alt, allow_api=True
            )
            self.assertEqual(ads3, {})

    def test_v9_editor_mt_switch_case_env_provider_planner_bools_hard_reject_vlm_refresh_diag(
        self,
    ):
        from photoagent.agent import evaluate_best_effort_candidate_safety
        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import deep_merge, read_config_with_extends
        from photoagent.providers import ProviderNotConfiguredError, VLMClient
        from photoagent.retouch import _build_adapters
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor
        from photoagent.sub_agents.memory_config import normalize_agent_config

        img = Image.new("RGB", (32, 32), (80, 90, 100))
        edited = Image.new("RGB", (32, 32), (160, 170, 180))

        # 1) Named editor model_type replacement strips inherited {name}_editor literal cred
        parent_ed = {
            "editor": {
                "exec_editors": [
                    {
                        "name": "studio",
                        "model_type": "dashscope_image",
                        "op_strengths": ["semantic_edit"],
                    }
                ],
                "exec_editor": {"enabled_editors": ["studio"], "fallback_editor": "studio"},
                "studio_editor": {"api_key": "literal-ds-only"},
            }
        }
        with mock.patch.dict(os.environ, {"ARK_API_KEY": "sk-ark-env"}, clear=True):
            child_ov = {
                "editor": {
                    "exec_editors": [
                        {
                            "name": "studio",
                            "model_type": "ark_image",
                            "op_strengths": ["semantic_edit"],
                        }
                    ]
                }
            }
            merged_ed = deep_merge(parent_ed, child_ov)
            self.assertNotIn("api_key", merged_ed["editor"]["studio_editor"])
            rt_ed = build_editor_runtime_config(merged_ed["editor"], merged_ed, "exec")
            he_sw = HybridImageEditor(rt_ed)
            ad_sw = he_sw.registry.get_adapter("studio")
            self.assertEqual(ad_sw._editor.api_key, "sk-ark-env")
            inj_sw = _build_adapters(
                [], ["studio"], allow_api=True, root_config=merged_ed
            )
            self.assertEqual(inj_sw["studio"]._editor.api_key, "sk-ark-env")

            # Explicit replacement api_config credential must not be overwritten by old block
            child_explicit = {
                "editor": {
                    "exec_editors": [
                        {
                            "name": "studio",
                            "model_type": "ark_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {"api_key": "env:ARK_API_KEY"},
                        }
                    ]
                }
            }
            merged_exp = deep_merge(parent_ed, child_explicit)
            rt_exp = build_editor_runtime_config(merged_exp["editor"], merged_exp, "exec")
            self.assertEqual(
                HybridImageEditor(rt_exp).registry.get_adapter("studio")._editor.api_key,
                "sk-ark-env",
            )

            # Same-model_type control preserves parent literal
            same_mt = deep_merge(
                parent_ed, {"editor": {"exec_editors": parent_ed["editor"]["exec_editors"]}}
            )
            self.assertEqual(
                same_mt["editor"]["studio_editor"].get("api_key"), "literal-ds-only"
            )

        # 2) Case-sensitive provider env references (env:VAR and ${VAR}) drop literal cred
        with mock.patch.dict(
            os.environ,
            {
                "SYN_PROVIDER": "openai",
                "syn_provider": "anthropic",
                "ANTHROPIC_API_KEY": "sk-anth-case",
            },
            clear=True,
        ):
            for p_ref, c_ref in (
                ("env:SYN_PROVIDER", "env:syn_provider"),
                ("${SYN_PROVIDER}", "${syn_provider}"),
            ):
                base_c = {"provider": p_ref, "api_key": "literal-openai-only"}
                dm_c = deep_merge(base_c, {"provider": c_ref})
                self.assertNotIn("api_key", dm_c)
                vc = VLMClient(dm_c)
                self.assertEqual(vc.resolved.name, "anthropic")
                self.assertEqual(vc.resolved.api_key, "sk-anth-case")

        with mock.patch.dict(
            os.environ,
            {
                "SYN_PROVIDER": "openai",
                "PHOTOAGENT_VLM_PROVIDER": "anthropic",
                "ANTHROPIC_API_KEY": "sk-anth-fb",
            },
            clear=True,
        ):
            with tempfile.TemporaryDirectory() as td:
                py = Path(td) / "p.yaml"
                cy = Path(td) / "c.yaml"
                py.write_text(
                    "perceiver:\n  provider: env:SYN_PROVIDER\n  api_key: literal-openai-only\n",
                    encoding="utf-8",
                )
                cy.write_text(
                    "extends: p.yaml\nperceiver:\n  provider: env:syn_provider\n",
                    encoding="utf-8",
                )
                yc = read_config_with_extends(str(cy))
                self.assertNotIn("api_key", yc["perceiver"])
                self.assertEqual(VLMClient(yc["perceiver"]).resolved.api_key, "sk-anth-fb")

        # 3) Planner switches (enable_strategy, test_time_compute_scaling, reflexion.enable)
        for falsy in (False, "false", "off", "0"):
            cfg_p = {
                "planner": {
                    "enable": True,
                    "enable_strategy": falsy,
                    "test_time_compute_scaling": falsy,
                },
                "reflexion": {"enable": falsy},
            }
            normalize_agent_config(cfg_p)
            self.assertIs(cfg_p["planner"]["enable_strategy"], False)
            self.assertIs(cfg_p["planner"]["test_time_compute_scaling"], False)
            self.assertIs(cfg_p["reflexion"]["enable"], False)
        for bad_field in (
            {"planner": {"enable": True, "enable_strategy": "flase"}},
            {"planner": {"enable": True, "test_time_compute_scaling": "flase"}},
            {"planner": {"enable": True}, "reflexion": {"enable": "flase"}},
        ):
            with self.assertRaises(ValueError):
                normalize_agent_config(bad_field)

        # 4) Hard policy rejections are permanently ineligible for best-effort restoration
        for bad_cand in (
            {
                "image": edited,
                "improvement": 0.080,
                "hard_rejected": True,
                "reject_reason": "identity_pose_forbidden: no back→frontal / new face",
            },
            {
                "image": edited,
                "improvement": 0.080,
                "reject_reason": "invent_people_forbidden",
            },
            {
                "image": edited,
                "improvement": 0.010,
                "reject_reason": "edit_noop: no visible change",
            },
        ):
            ok_be, reason_be = evaluate_best_effort_candidate_safety(
                original_image=img, candidate=bad_cand
            )
            self.assertFalse(ok_be)
            self.assertEqual(reason_be, "hard_policy_rejection")

        # 5) Long-lived VLMClient refreshes on credential rotation and fails closed on removal
        created_keys = []

        class _FakeAnthropicClient:
            def __init__(self, api_key=None, base_url=None, timeout=None):
                created_keys.append(api_key)
                self.api_key = api_key
                self.messages = self

            def create(self, **_kw):
                return mock.MagicMock(
                    content=[mock.MagicMock(type="text", text="ok")],
                    usage=mock.MagicMock(input_tokens=1, output_tokens=1),
                )

        fake_anth_mod = mock.MagicMock()
        fake_anth_mod.Anthropic.side_effect = _FakeAnthropicClient
        with mock.patch.dict("sys.modules", {"anthropic": fake_anth_mod}):
            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-anth-1"}, clear=True):
                vlm = VLMClient({"provider": "anthropic"})
                self.assertEqual(vlm.chat("hi", [img]), "ok")
                self.assertEqual(created_keys, ["sk-anth-1"])
            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-anth-2"}, clear=True):
                self.assertEqual(vlm.chat("hi", [img]), "ok")
                self.assertEqual(created_keys, ["sk-anth-1", "sk-anth-2"])
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ProviderNotConfiguredError):
                    vlm.chat("hi", [img])
                self.assertEqual(len(created_keys), 2)


    def test_v10_external_catalog_and_cross_phase_http_credential_isolation(self):
        """End-to-end HTTP submission checks for bundled/custom catalog and cross-phase creds."""
        import base64
        import io

        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import (
            REPO_ROOT,
            apply_config_overrides,
            deep_merge,
            load_agent_config_file,
        )
        from photoagent.retouch import _build_adapters
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor

        src = Image.new("RGB", (64, 64), (30, 80, 140))
        out_img = Image.new("RGB", (64, 64), (190, 140, 60))
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(recorded):
            def _post(url, headers=None, json=None, **_kw):
                recorded.append((url, (headers or {}).get("Authorization", ""), json))
                resp = mock.MagicMock(status_code=200)
                if "ark.cn-beijing.volces.com" in url:
                    resp.json.return_value = {"data": [{"b64_json": b64_png}]}
                else:
                    resp.json.return_value = {
                        "output": {
                            "choices": [
                                {
                                    "message": {
                                        "content": [
                                            {"image": f"data:image/png;base64,{b64_png}"}
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                return resp

            return _post

        def _exercise_both_paths(cfg, editor_name):
            posts = []
            with mock.patch("requests.post", side_effect=_fake_post(posts)):
                rt_ed = build_editor_runtime_config(cfg["editor"], cfg, "exec")
                hyb = HybridImageEditor(rt_ed)
                hyb.registry.get_adapter(editor_name).edit(src, {"description": "brighten"})
                fb = _build_adapters(
                    list(cfg["editor"].get("exec_editors") or []),
                    [editor_name],
                    allow_api=True,
                    root_config=cfg,
                )
                fb[editor_name].edit(src, {"description": "brighten"})
            self.assertEqual(len(posts), 2)
            return posts

        env = {
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "ARK_API_KEY": "syn-ark-env",
        }
        retouch_preset = os.path.join(REPO_ROOT, "config", "presets", "retouch.yaml")

        with mock.patch.dict(os.environ, env, clear=True):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)

                # (a) Bundled catalog via extends: retouch.yaml
                parent_y = root / "parent_bundled.yaml"
                parent_y.write_text(
                    f"extends: {retouch_preset}\n"
                    "editor:\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [qwen_image_edit_api]\n"
                    "    fallback_editor: qwen_image_edit_api\n"
                    "  qwen_image_edit_api_editor:\n"
                    "    api_key: syn-ds-only\n"
                    "retouch:\n"
                    "  use_scene_recipes: false\n"
                    "  style: none\n"
                    "  holistic_editors: [qwen_image_edit_api]\n",
                    encoding="utf-8",
                )
                p_posts = _exercise_both_paths(
                    load_agent_config_file(str(parent_y)), "qwen_image_edit_api"
                )
                for url, auth, _ in p_posts:
                    self.assertIn("dashscope.aliyuncs.com", url)
                    self.assertEqual(auth, "Bearer syn-ds-only")

                # YAML child replacing bundled qwen_image_edit_api -> ark_image
                child_sw = root / "child_bundled_ark.yaml"
                child_sw.write_text(
                    "extends: parent_bundled.yaml\n"
                    "editor:\n"
                    "  exec_editors:\n"
                    "    - name: qwen_image_edit_api\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n",
                    encoding="utf-8",
                )
                c_posts = _exercise_both_paths(
                    load_agent_config_file(str(child_sw)), "qwen_image_edit_api"
                )
                for url, auth, _ in c_posts:
                    self.assertEqual(
                        url, "https://ark.cn-beijing.volces.com/api/v3/images/generations"
                    )
                    self.assertEqual(auth, "Bearer syn-ark-env")

                # Positive control: preserving dashscope_image retains parent literal
                child_same = root / "child_bundled_same.yaml"
                child_same.write_text(
                    "extends: parent_bundled.yaml\n"
                    "editor:\n"
                    "  exec_editors:\n"
                    "    - name: qwen_image_edit_api\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n",
                    encoding="utf-8",
                )
                same_posts = _exercise_both_paths(
                    load_agent_config_file(str(child_same)), "qwen_image_edit_api"
                )
                for url, auth, _ in same_posts:
                    self.assertIn("dashscope.aliyuncs.com", url)
                    self.assertEqual(auth, "Bearer syn-ds-only")

                # Positive control: explicit runtime replacement credential wins
                child_rt = root / "child_bundled_rt_rep.yaml"
                child_rt.write_text(
                    "extends: parent_bundled.yaml\n"
                    "editor:\n"
                    "  exec_editors:\n"
                    "    - name: qwen_image_edit_api\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  qwen_image_edit_api_editor:\n"
                    "    api_key: syn-ark-explicit\n",
                    encoding="utf-8",
                )
                rt_posts = _exercise_both_paths(
                    load_agent_config_file(str(child_rt)), "qwen_image_edit_api"
                )
                for url, auth, _ in rt_posts:
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-explicit")

                # Python config_overrides on bundled parent
                py_sw = apply_config_overrides(
                    load_agent_config_file(str(parent_y)),
                    {
                        "editor": {
                            "exec_editors": [
                                {
                                    "name": "qwen_image_edit_api",
                                    "model_type": "ark_image",
                                    "op_strengths": ["semantic_edit"],
                                }
                            ]
                        }
                    },
                    config_path=str(parent_y),
                )
                for url, auth, _ in _exercise_both_paths(py_sw, "qwen_image_edit_api"):
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

                # (b) External catalog hosting BOTH profile and studio_editor literal
                cat1 = root / "cat1.yaml"
                cat1.write_text(
                    "exec_editors:\n"
                    "  - name: studio\n"
                    "    model_type: dashscope_image\n"
                    "    op_strengths: [semantic_edit]\n"
                    "studio_editor:\n"
                    "  api_key: syn-ds-from-cat\n",
                    encoding="utf-8",
                )
                cat_parent = root / "cat_parent.yaml"
                cat_parent.write_text(
                    "editor:\n"
                    "  catalog: cat1.yaml\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n",
                    encoding="utf-8",
                )
                for fname, body in (
                    (
                        "cat_child_no_key.yaml",
                        "extends: cat_parent.yaml\n"
                        "editor:\n"
                        "  exec_editors:\n"
                        "    - name: studio\n"
                        "      model_type: ark_image\n"
                        "      op_strengths: [semantic_edit]\n",
                    ),
                    (
                        "cat_child_explicit_key.yaml",
                        "extends: cat_parent.yaml\n"
                        "editor:\n"
                        "  exec_editors:\n"
                        "    - name: studio\n"
                        "      model_type: ark_image\n"
                        "      op_strengths: [semantic_edit]\n"
                        "      api_config:\n"
                        "        api_key: env:ARK_API_KEY\n",
                    ),
                ):
                    cf = root / fname
                    cf.write_text(body, encoding="utf-8")
                    for url, auth, _ in _exercise_both_paths(
                        load_agent_config_file(str(cf)), "studio"
                    ):
                        self.assertIn("ark.cn-beijing.volces.com", url)
                        self.assertEqual(auth, "Bearer syn-ark-env")

                # (c) Replacing editor.catalog itself (YAML inheritance + Python override)
                cat2 = root / "cat2.yaml"
                cat2.write_text(
                    "exec_editors:\n"
                    "  - name: studio\n"
                    "    model_type: ark_image\n"
                    "    op_strengths: [semantic_edit]\n",
                    encoding="utf-8",
                )
                cat_p_rt = root / "cat_parent_rt.yaml"
                cat_p_rt.write_text(
                    "editor:\n"
                    "  catalog: cat1.yaml\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "  studio_editor:\n"
                    "    api_key: syn-ds-only\n",
                    encoding="utf-8",
                )
                cat_swap_y = root / "cat_swap_child.yaml"
                cat_swap_y.write_text(
                    "extends: cat_parent_rt.yaml\n"
                    "editor:\n"
                    "  catalog: cat2.yaml\n",
                    encoding="utf-8",
                )
                for url, auth, _ in _exercise_both_paths(
                    load_agent_config_file(str(cat_swap_y)), "studio"
                ):
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

                py_cat_swap = apply_config_overrides(
                    load_agent_config_file(str(cat_p_rt)),
                    {"editor": {"catalog": str(cat2)}},
                    config_path=str(cat_p_rt),
                )
                for url, auth, _ in _exercise_both_paths(py_cat_swap, "studio"):
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

                # (d) Same-name cross-phase profile collision (exec=dashscope, simple=ark)
                xphase_parent = root / "xphase_parent.yaml"
                xphase_parent.write_text(
                    "use_mcts: false\n"
                    "editor:\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  simple_editors:\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "  studio_editor:\n"
                    "    api_key: syn-ds-only\n",
                    encoding="utf-8",
                )
                for url, auth, _ in _exercise_both_paths(
                    load_agent_config_file(str(xphase_parent)), "studio"
                ):
                    self.assertIn("dashscope.aliyuncs.com", url)
                    self.assertEqual(auth, "Bearer syn-ds-only")

                xphase_child = root / "xphase_child.yaml"
                xphase_child.write_text(
                    "extends: xphase_parent.yaml\n"
                    "editor:\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n",
                    encoding="utf-8",
                )
                for url, auth, _ in _exercise_both_paths(
                    load_agent_config_file(str(xphase_child)), "studio"
                ):
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

                py_xphase = apply_config_overrides(
                    load_agent_config_file(str(xphase_parent)),
                    {
                        "editor": {
                            "exec_editors": [
                                {
                                    "name": "studio",
                                    "model_type": "ark_image",
                                    "op_strengths": ["semantic_edit"],
                                }
                            ]
                        }
                    },
                    config_path=str(xphase_parent),
                )
                for url, auth, _ in _exercise_both_paths(py_xphase, "studio"):
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

                # (e) Unknown provenance fails closed
                unk = deep_merge(
                    {
                        "editor": {
                            "studio_editor": {"api_key": "syn-ds-only"},
                            "exec_editor": {"enabled_editors": ["studio"]},
                        }
                    },
                    {
                        "editor": {
                            "exec_editors": [
                                {
                                    "name": "studio",
                                    "model_type": "ark_image",
                                    "op_strengths": ["semantic_edit"],
                                }
                            ]
                        }
                    },
                )
                self.assertNotIn("api_key", unk["editor"]["studio_editor"])
                for url, auth, _ in _exercise_both_paths(unk, "studio"):
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

    def test_v10_provider_env_ref_whitespace_case_and_runtime_rebind_sdk(self):
        """SDK-level verification of whitespace/case env refs and long-lived provider drift."""
        from photoagent.config_loader import deep_merge, read_config_with_extends
        from photoagent.providers import ProviderNotConfiguredError, VLMClient, resolve_provider
        from photoagent.service import EditRequest, PhotoAgentService

        img = Image.new("RGB", (32, 32), (80, 120, 160))
        sdk_calls = []

        class _FakeOpenAIClient:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                msgs = kwargs.get("messages") or []
                has_img = any(
                    isinstance(c, dict) and c.get("type") == "image_url"
                    for m in msgs
                    if isinstance(m.get("content"), list)
                    for c in m["content"]
                )
                sdk_calls.append(("openai", self._api_key, self._base_url, has_img))
                msg = mock.MagicMock(content='{"steps":[]}')
                return mock.MagicMock(
                    choices=[mock.MagicMock(message=msg, finish_reason="stop")],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        class _FakeAnthropicClient:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.messages = self

            def create(self, **kwargs):
                msgs = kwargs.get("messages") or []
                has_img = any(
                    isinstance(c, dict) and c.get("type") == "image"
                    for m in msgs
                    if isinstance(m.get("content"), list)
                    for c in m["content"]
                )
                sdk_calls.append(("anthropic", self._api_key, self._base_url, has_img))
                return mock.MagicMock(
                    content=[mock.MagicMock(type="text", text='{"score": 0.5}')],
                    stop_reason="end_turn",
                    usage=mock.MagicMock(input_tokens=1, output_tokens=1),
                )

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAIClient
        fake_anth = mock.MagicMock()
        fake_anth.Anthropic.side_effect = _FakeAnthropicClient

        base_env = {
            "SYN_PROVIDER": "openai",
            "syn_provider": "anthropic",
            "PHOTOAGENT_VLM_PROVIDER": "anthropic",
            "OPENAI_API_KEY": "syn-oai-env",
            "ANTHROPIC_API_KEY": "syn-anth-env",
        }

        with mock.patch.dict("sys.modules", {"openai": fake_oai, "anthropic": fake_anth}):
            # (a) Braced whitespace and case-sensitivity through YAML & Python overrides + SDK
            with mock.patch.dict(os.environ, base_env, clear=True):
                with tempfile.TemporaryDirectory() as td:
                    p_yaml = Path(td) / "parent.yaml"
                    p_yaml.write_text(
                        "perceiver:\n"
                        '  provider: "${SYN_PROVIDER}"\n'
                        "  api_key: syn-oai-only\n",
                        encoding="utf-8",
                    )
                    parent_dict = {
                        "perceiver": {
                            "provider": "${SYN_PROVIDER}",
                            "api_key": "syn-oai-only",
                        }
                    }
                    cases = [
                        ("${SYN_PROVIDER}", "openai", "syn-oai-only"),
                        ("${ SYN_PROVIDER }", "openai", "syn-oai-only"),
                        ("${SYN_PROVIDER }", "openai", "syn-oai-only"),
                        ("env: SYN_PROVIDER", "openai", "syn-oai-only"),
                        ("${syn_provider}", "anthropic", "syn-anth-env"),
                        ("env:syn_provider", "anthropic", "syn-anth-env"),
                        ("${ MISSING }", "anthropic", "syn-anth-env"),
                        ("${}", "anthropic", "syn-anth-env"),
                    ]
                    for idx, (spec, exp_kind, exp_key) in enumerate(cases):
                        c_yaml = Path(td) / f"c_{idx}.yaml"
                        c_yaml.write_text(
                            f"extends: parent.yaml\nperceiver:\n  provider: {spec!r}\n",
                            encoding="utf-8",
                        )
                        for cfg_obj in (
                            read_config_with_extends(str(c_yaml)),
                            deep_merge(parent_dict, {"perceiver": {"provider": spec}}),
                        ):
                            sdk_calls.clear()
                            VLMClient(cfg_obj["perceiver"]).chat("plan", [img])
                            self.assertEqual(len(sdk_calls), 1)
                            kind, key, _, has_img = sdk_calls[0]
                            self.assertEqual((kind, key, has_img), (exp_kind, exp_key, True))

            # (b) Long-lived VLMClient refuses rebinding literal cred on provider drift
            for prov_ref in ("env:SYN_PROVIDER", "${SYN_PROVIDER}"):
                sdk_calls.clear()
                with mock.patch.dict(os.environ, base_env, clear=True):
                    client = VLMClient({"provider": prov_ref, "api_key": "syn-oai-only"})
                    client.chat("r1", [img])
                    self.assertEqual(sdk_calls[-1][:2], ("openai", "syn-oai-only"))

                    os.environ["SYN_PROVIDER"] = "anthropic"
                    with self.assertRaises(ProviderNotConfiguredError):
                        client.chat("r2", [img])
                    self.assertEqual(len(sdk_calls), 1)

                    os.environ.pop("SYN_PROVIDER", None)
                    with self.assertRaises(ProviderNotConfiguredError):
                        client.chat("r3", [img])
                    self.assertEqual(len(sdk_calls), 1)

                    # Fresh resolution with unset env ref + literal key also fails closed
                    with self.assertRaises(ProviderNotConfiguredError):
                        resolve_provider({"provider": prov_ref, "api_key": "syn-oai-only"})

                    os.environ["SYN_PROVIDER"] = "openai"
                    client.chat("r4", [img])
                    self.assertEqual(sdk_calls[-1][:2], ("openai", "syn-oai-only"))

            # Positive control: ambient keys follow runtime provider transitions cleanly
            sdk_calls.clear()
            with mock.patch.dict(os.environ, base_env, clear=True):
                amb = VLMClient({"provider": "env:SYN_PROVIDER"})
                amb.chat("a1", [img])
                self.assertEqual(sdk_calls[-1][:2], ("openai", "syn-oai-env"))
                os.environ["SYN_PROVIDER"] = "anthropic"
                amb.chat("a2", [img])
                self.assertEqual(sdk_calls[-1][:2], ("anthropic", "syn-anth-env"))
                os.environ.pop("SYN_PROVIDER", None)
                amb.chat("a3", [img])
                self.assertEqual(sdk_calls[-1][:2], ("anthropic", "syn-anth-env"))

            # (c) Reused PhotoAgentService: Anthropic rotation, removal, restoration & cleanup
            sdk_calls.clear()
            clear_calls = []

            class _FakeReusedAgent:
                def __init__(self, vlm_eval, vlm_judge, vlm_plan):
                    self.config = {"retouch": {"enable": False}, "max_edit_rounds": 1}
                    self.evaluator = mock.MagicMock()
                    self._vlm_eval = vlm_eval
                    self._vlm_judge = vlm_judge
                    self._vlm_plan = vlm_plan

                def edit_image_with_instructions(self, input_path, output_path, **_kw):
                    self._vlm_eval.chat("score", [img])
                    self._vlm_judge.chat("judge", [img, img])
                    self._vlm_plan.chat("plan", [img])
                    img.save(output_path)
                    return {
                        "success": True,
                        "exit_kind": "edited",
                        "initial_score": 0.4,
                        "final_score": 0.5,
                        "improvement": 0.1,
                        "edits_applied": 1,
                        "output_path": output_path,
                    }

                def clear_session(self):
                    clear_calls.append(True)

            with tempfile.TemporaryDirectory() as td:
                in_p = str(Path(td) / "in.png")
                img.save(in_p)
                with mock.patch.dict(
                    os.environ, {"SYN_ANTH_KEY": "syn-anth-orig"}, clear=True
                ):
                    cfg_anth = {
                        "provider": "anthropic",
                        "api_key": "env:SYN_ANTH_KEY",
                        "base_url": "https://api.anthropic.com",
                    }
                    agent = _FakeReusedAgent(
                        VLMClient(cfg_anth), VLMClient(cfg_anth), VLMClient(cfg_anth)
                    )
                    with mock.patch(
                        "photoagent.agent.SimpleImageEditingAgent", return_value=agent
                    ):
                        svc = PhotoAgentService(config_path="api")

                        svc.edit(
                            EditRequest(input_path=in_p, output_path=str(Path(td) / "o1.png"))
                        )
                        self.assertEqual([c[1] for c in sdk_calls], ["syn-anth-orig"] * 3)

                        os.environ["SYN_ANTH_KEY"] = "syn-anth-rot"
                        sdk_calls.clear()
                        svc.edit(
                            EditRequest(input_path=in_p, output_path=str(Path(td) / "o2.png"))
                        )
                        self.assertEqual([c[1] for c in sdk_calls], ["syn-anth-rot"] * 3)

                        os.environ.pop("SYN_ANTH_KEY", None)
                        sdk_calls.clear()
                        with self.assertRaises(ProviderNotConfiguredError):
                            svc.edit(
                                EditRequest(input_path=in_p, output_path=str(Path(td) / "o3.png"))
                            )
                        self.assertEqual(sdk_calls, [])

                        os.environ["SYN_ANTH_KEY"] = "syn-anth-restored"
                        svc.edit(
                            EditRequest(input_path=in_p, output_path=str(Path(td) / "o4.png"))
                        )
                        self.assertEqual([c[1] for c in sdk_calls], ["syn-anth-restored"] * 3)
                        self.assertEqual(len(clear_calls), 4)

    def test_v10_planner_bool_switches_full_session_sdk_counts(self):
        """Full editing session counts text-planner SDK calls for strategy/difficulty/reflexion."""
        from photoagent.agent import SimpleImageEditingAgent
        from photoagent.sub_agents.memory_config import normalize_agent_config

        img = Image.new("RGB", (48, 48), (60, 90, 120))
        edited = Image.new("RGB", (48, 48), (110, 150, 190))

        def _run_session(strat_val, diff_val=None, rx_val=None):
            if diff_val is None:
                diff_val = strat_val
            if rx_val is None:
                rx_val = strat_val
            prompts = []

            class _FakeAnth:
                def __init__(self, **_kw):
                    self.messages = self

                def create(self, **kwargs):
                    txt = " ".join(
                        c.get("text", "")
                        for m in kwargs.get("messages") or []
                        for c in (m.get("content") or [])
                        if isinstance(c, dict) and c.get("type") == "text"
                    )
                    prompts.append(txt)
                    return mock.MagicMock(
                        content=[
                            mock.MagicMock(
                                type="text",
                                text='{"difficulty":"medium","strategy":"balance tone",'
                                '"lesson":"keep natural"}',
                            )
                        ],
                        stop_reason="end_turn",
                        usage=mock.MagicMock(input_tokens=1, output_tokens=1),
                    )

            fake_anth = mock.MagicMock()
            fake_anth.Anthropic.side_effect = _FakeAnth

            with tempfile.TemporaryDirectory() as td:
                in_p = str(Path(td) / "in.png")
                out_p = str(Path(td) / "out.png")
                img.save(in_p)
                cfg = {
                    "use_mcts": False,
                    "max_edit_rounds": 1,
                    "topk_simulation": 1,
                    "topk_mcts": 1,
                    "min_improvement": 0.05,
                    "accept_best_effort_on_exhaust": False,
                    "restore_resolution": False,
                    "planner": {
                        "enable": True,
                        "provider": "anthropic",
                        "enable_strategy": strat_val,
                        "test_time_compute_scaling": diff_val,
                    },
                    "reflexion": {"enable": rx_val},
                    "orchestration": {"use_cascade_cache": False},
                    "memory": {"preset": "off"},
                    "evaluator": {
                        "type": "combined",
                        "use_clip": False,
                        "use_aesthetic": False,
                        "use_imagereward": False,
                        "use_brisque": False,
                        "ugc": {"enabled": False},
                        "pairwise": {"enable": False},
                        "realism": {"enable": False},
                        "preference": {"enable": False},
                        "style_consistency": {"enable": False},
                    },
                    "perceiver": {
                        "transport": "api",
                        "provider": "anthropic",
                        "model_id": "claude-test",
                    },
                    "editor": {
                        "exec_editors": [],
                        "exec_editor": {"enabled_editors": []},
                    },
                }
                normalize_agent_config(cfg)
                with (
                    mock.patch.dict("sys.modules", {"anthropic": fake_anth}),
                    mock.patch.dict(
                        os.environ,
                        {"ANTHROPIC_API_KEY": "syn-anth", "PHOTOAGENT_HOME": td},
                        clear=True,
                    ),
                    mock.patch.object(SimpleImageEditingAgent, "_load_config", return_value=cfg),
                    mock.patch("photoagent.agent.VLMInstructionGenerator") as mock_perc,
                    mock.patch("photoagent.agent.HybridImageEditor") as mock_ed,
                    mock.patch("photoagent.agent.CombinedQualityEvaluator") as mock_ev_cls,
                ):
                    perc = mock_perc.return_value
                    perc.plan_atomic_steps.return_value = [
                        {
                            "prompt": "adjust brightness slightly",
                            "description": "adjust brightness slightly",
                            "op_type": "brightness",
                            "metadata": {},
                        }
                    ]
                    perc.rank_actions.side_effect = lambda _im, acts, **_kw: list(acts)

                    ed = mock_ed.return_value
                    ed.execute_action.return_value = edited
                    ed.get_executable_tool_names.return_value = ["cv2"]
                    ed.get_editor_info.return_value = {
                        "registered_models": ["cv2"],
                        "available_models": ["cv2"],
                        "fallback_editor": "cv2",
                        "fallback_stats": {"total": 0},
                    }
                    ed.get_tool_selection_stats.return_value = {"total": 0}
                    ed.tool_selector = None
                    ed.registry = mock.MagicMock()

                    from photoagent.sub_agents.evaluation import CombinedQualityEvaluator

                    ev = CombinedQualityEvaluator(
                        {
                            "use_clip": False,
                            "use_aesthetic": False,
                            "use_imagereward": False,
                            "use_brisque": False,
                            "ugc": {"enabled": False},
                            "pairwise": {"enable": False},
                            "realism": {"enable": False},
                            "preference": {"enable": False},
                            "style_consistency": {"enable": False},
                            "min_improvement": {"overall": 0.05},
                        }
                    )

                    def _score_planner(im, **_kw):
                        val = 0.50 if im.convert("RGB").tobytes() == img.tobytes() else 0.45
                        return {
                            "overall_score": val,
                            "aesthetic_score": val,
                            "quality_available": True,
                            "comparable_score": val,
                        }

                    ev.score = _score_planner
                    mock_ev_cls.return_value = ev

                    agent = SimpleImageEditingAgent(config_path=None)
                    agent.edit_image_with_instructions(
                        input_path=in_p,
                        output_path=out_p,
                        max_steps=1,
                        user_prompt="SYN_GOAL_WARM_SUNLIGHT",
                    )
                    published = Image.open(out_p).convert("RGB")
                    self.assertEqual(published.tobytes(), img.tobytes())
            return prompts

        for falsy in (False, "false", "off", "0"):
            self.assertEqual(_run_session(falsy), [])

        for bad in (("flase", False, False), (False, "flase", False), (False, False, "flase")):
            with self.assertRaises(ValueError):
                _run_session(*bad)

        self.assertEqual(len(_run_session(True, False, False)), 1)
        self.assertEqual(len(_run_session(False, True, False)), 1)
        self.assertEqual(len(_run_session(False, False, True)), 1)

        enabled_prompts = _run_session(True, True, True)
        self.assertEqual(len(enabled_prompts), 3)
        self.assertTrue(all("SYN_GOAL_WARM_SUNLIGHT" in p for p in enabled_prompts))

    def test_v10_hard_rejection_timeout_fallback_png_and_sidecar_publication(self):
        """Timeout fallback identity-pose edit is hard-rejected and never best-effort published."""
        import base64
        import io
        import json

        from photoagent.agent import SimpleImageEditingAgent
        from photoagent.result_serialization import sidecar_path_for
        from photoagent.sub_agents.edit_gears import get_gear
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        orig = Image.new("RGB", (48, 48), (25, 65, 115))
        cand = Image.new("RGB", (48, 48), (40, 80, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        gemini_calls = []

        def _fake_gemini_post(url, headers=None, json=None, **_kw):
            gemini_calls.append(url)
            resp = mock.MagicMock(status_code=200)
            resp.json.return_value = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": b64_png,
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
            return resp

        def _run_hard_reject(gear_name, best_effort_val, instruction_text, expect_applied):
            gemini_calls.clear()
            with tempfile.TemporaryDirectory() as td:
                in_p = str(Path(td) / "in.png")
                out_p = str(Path(td) / "out.png")
                orig.save(in_p)

                cfg = {
                    "use_mcts": False,
                    "max_edit_rounds": 1,
                    "topk_simulation": 1,
                    "topk_mcts": 1,
                    "min_improvement": 0.05,
                    "accept_best_effort_on_exhaust": best_effort_val,
                    "restore_resolution": False,
                    "planner": {"enable": False},
                    "reflexion": {"enable": False},
                    "orchestration": {"use_cascade_cache": False},
                    "memory": {"preset": "off"},
                    "evaluator": {"type": "combined", "pairwise": {"enable": False}},
                    "perceiver": {
                        "transport": "api",
                        "provider": "openai",
                        "model_id": "gpt-test",
                        "api_key": "syn-oai",
                    },
                    "editor": {
                        "exec_editors": [
                            {
                                "name": "nano_banana",
                                "model_type": "nano_banana",
                                "op_strengths": ["semantic_edit", "global_edit"],
                                "api_config": {
                                    "model": "gemini-3.1-flash-image",
                                    "api_key": "env:GEMINI_API_KEY",
                                    "api_base": "https://generativelanguage.googleapis.com",
                                    "transport": "gemini_native",
                                },
                            }
                        ],
                        "exec_editor": {
                            "enabled_editors": ["nano_banana"],
                            "fallback_editor": "nano_banana",
                        },
                    },
                }

                from photoagent.sub_agents.evaluation import CombinedQualityEvaluator

                gear = get_gear(gear_name)
                ev = CombinedQualityEvaluator(
                    {
                        "use_clip": False,
                        "use_aesthetic": False,
                        "use_imagereward": False,
                        "use_brisque": False,
                        "ugc": {"enabled": False},
                        "pairwise": {"enable": False},
                        "realism": {"enable": False},
                        "preference": {"enable": False},
                        "style_consistency": {"enable": False},
                        "min_improvement": {"overall": 0.05},
                    }
                )

                def _score_hard(im, **_kw):
                    is_orig = im.convert("RGB").tobytes() == orig.tobytes()
                    val = 0.50 if (is_orig or expect_applied) else 0.58
                    return {
                        "overall_score": val,
                        "aesthetic_score": val,
                        "quality_available": True,
                        "comparable_score": val,
                        "face_identity": 1.0,
                    }

                ev.score = _score_hard

                with (
                    mock.patch.dict(
                        os.environ,
                        {"GEMINI_API_KEY": "syn-gem", "PHOTOAGENT_HOME": td},
                        clear=True,
                    ),
                    mock.patch("requests.post", side_effect=_fake_gemini_post),
                    mock.patch.object(SimpleImageEditingAgent, "_load_config", return_value=cfg),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    mock.patch.object(
                        VLMInstructionGenerator,
                        "_generate_text_with_backend",
                        side_effect=TimeoutError("synthetic planner timeout"),
                    ),
                    mock.patch.object(
                        VLMInstructionGenerator,
                        "rank_actions",
                        lambda self_p, _im, acts, **_kw: list(acts),
                    ),
                ):
                    agent = SimpleImageEditingAgent(config_path=None)
                    agent._session_gear = gear_name
                    res = agent.edit_image_with_instructions(
                        input_path=in_p,
                        output_path=out_p,
                        max_steps=1,
                        user_prompt=instruction_text,
                        perceiver_hint=(gear or {}).get("perceiver_hint"),
                    )
                    pub_bytes = Image.open(out_p).convert("RGB").tobytes()
                    side = json.loads(Path(sidecar_path_for(out_p)).read_text(encoding="utf-8"))
                    return res, pub_bytes, side, len(gemini_calls)

        # Hard-rejected identity-pose edit must NEVER be restored even with best_effort=True
        for gear_name in ("vivid", "bold"):
            for be_val in (False, True):
                res, pub_b, side, n_http = _run_hard_reject(
                    gear_name,
                    be_val,
                    "turn the person around so their back faces away and show their frontal face",
                    expect_applied=False,
                )
                self.assertEqual(n_http, 1)
                self.assertEqual(res.get("edits_applied"), 0)
                self.assertFalse(res.get("best_effort_applied", False))
                self.assertEqual(pub_b, orig.tobytes())
                self.assertTrue(
                    any(s.get("status") == "rejected" for s in (side.get("trajectory") or []))
                )
                rounds = (side.get("edit_summary") or {}).get("rounds") or []
                self.assertEqual(len(rounds), 1)
                self.assertIn("identity_pose_forbidden", str(res.get("last_reject_reason") or ""))
                self.assertAlmostEqual(float(rounds[0].get("gain") or 0.0), 0.080, places=3)

        # Positive control: ordinary zero-gain candidate obeys accept_best_effort_on_exhaust
        res_ok, pub_ok, _, _ = _run_hard_reject(
            "vivid", True, "gently brighten shadows", expect_applied=True
        )
        self.assertEqual(res_ok.get("edits_applied"), 1)
        self.assertEqual(pub_ok, cand.tobytes())
        for falsy in (False, "false", "off", "0"):
            res_no, pub_no, _, _ = _run_hard_reject(
                "vivid", falsy, "gently brighten shadows", expect_applied=True
            )
            self.assertEqual(res_no.get("edits_applied"), 0)
            self.assertEqual(pub_no, orig.tobytes())

    def test_v10_retouch_holistic_winner_refined_and_nonwinner_sidecar_reconciliation(self):
        """Retouch raw_result and published sidecar agree for one-shot, refined and agent wins."""
        import json

        from photoagent.result_serialization import sidecar_path_for
        from photoagent.service import EditRequest, PhotoAgentService

        orig = Image.new("RGB", (48, 48), (30, 50, 70))
        holistic_cand = Image.new("RGB", (48, 48), (120, 180, 90))
        refined_cand = Image.new("RGB", (48, 48), (200, 120, 180))
        agent_cand = Image.new("RGB", (48, 48), (90, 130, 210))

        def _make_agent(edit_fn, eval_fn):
            agent = mock.MagicMock()
            agent.config = {
                "retouch": {
                    "enable": True,
                    "use_scene_recipes": False,
                    "style": "none",
                    "holistic_gears": ["standard"],
                    "holistic_editors": ["nano_banana"],
                },
                "default_gear": "standard",
                "max_edit_rounds": 1,
                "restore_resolution": False,
                "editor": {"exec_editors": []},
            }
            agent.editor = mock.MagicMock()
            agent.editor._is_api_allowed.return_value = True
            agent.evaluator = mock.MagicMock()
            agent.evaluator.score.side_effect = eval_fn
            agent.evaluator.last_pairwise_verdict = {"faithful": True}
            agent.edit_image_with_instructions.side_effect = edit_fn
            return agent

        with tempfile.TemporaryDirectory() as td:
            in_p = str(Path(td) / "in.png")
            orig.save(in_p)

            # 1) One-shot holistic winner
            out1 = str(Path(td) / "oneshot.png")
            side1_p = sidecar_path_for(out1)

            def _edit_oneshot(input_path, output_path, **_kw):
                holistic_cand.save(output_path)
                Path(side1_p).write_text(
                    json.dumps(
                        {
                            "initial_score": 0.45,
                            "final_score": 0.45,
                            "total_improvement": 0.0,
                            "raw_initial_score": 0.45,
                            "raw_final_score": 0.45,
                            "edit_summary": {"rounds": []},
                            "models_used": [],
                        }
                    ),
                    encoding="utf-8",
                )
                return {
                    "success": True,
                    "exit_kind": "no_improvement",
                    "initial_score": 0.45,
                    "final_score": 0.45,
                    "improvement": 0.0,
                    "raw_initial_score": 0.45,
                    "raw_final_score": 0.45,
                    "edits_applied": 0,
                    "output_path": output_path,
                    "repro_meta_path": side1_p,
                }

            ag1 = _make_agent(_edit_oneshot, lambda _im, **_k: {"overall_score": 0.30})
            svc1 = PhotoAgentService(agent=ag1)
            with mock.patch(
                "photoagent.retouch.holistic_pass",
                return_value=(
                    holistic_cand,
                    [{"editor": "nano_banana", "score": 0.40, "chosen": True}],
                ),
            ):
                r1 = svc1.edit(EditRequest(input_path=in_p, output_path=out1, gear="standard"))
            s1 = json.loads(Path(side1_p).read_text(encoding="utf-8"))
            self.assertEqual(r1.holistic["final"], "one-shot")
            self.assertEqual(r1.edits_applied, 1)
            self.assertAlmostEqual(r1.raw_result["initial_score"], 0.30, places=4)
            self.assertAlmostEqual(r1.raw_result["final_score"], 0.40, places=4)
            self.assertAlmostEqual(r1.raw_result["improvement"], 0.10, places=4)
            self.assertAlmostEqual(r1.raw_result["refinement_raw_initial_score"], 0.45, places=4)
            self.assertAlmostEqual(r1.raw_result["refinement_raw_final_score"], 0.45, places=4)
            self.assertAlmostEqual(s1["initial_score"], 0.30, places=4)
            self.assertAlmostEqual(s1["final_score"], 0.40, places=4)
            self.assertAlmostEqual(s1["total_improvement"], 0.10, places=4)
            self.assertAlmostEqual(s1["raw_final_score"], 0.40, places=4)
            self.assertAlmostEqual(s1["refinement_raw_initial_score"], 0.45, places=4)
            self.assertAlmostEqual(s1["refinement_raw_final_score"], 0.45, places=4)
            self.assertEqual(
                Image.open(out1).convert("RGB").tobytes(),
                holistic_cand.tobytes(),
            )

            # 2) Refined holistic winner
            out2 = str(Path(td) / "refined.png")
            side2_p = sidecar_path_for(out2)

            def _edit_refined(input_path, output_path, **_kw):
                refined_cand.save(output_path)
                Path(side2_p).write_text(
                    json.dumps(
                        {
                            "initial_score": 0.45,
                            "final_score": 0.40,
                            "total_improvement": 0.10,
                            "raw_initial_score": 0.45,
                            "raw_final_score": 0.40,
                            "edit_summary": {
                                "rounds": [
                                    {
                                        "round": 1,
                                        "op": "color_grade",
                                        "editor": "cv2",
                                        "accepted": True,
                                        "gain": 0.05,
                                    }
                                ]
                            },
                            "models_used": ["cv2"],
                        }
                    ),
                    encoding="utf-8",
                )
                return {
                    "success": True,
                    "exit_kind": "edited",
                    "initial_score": 0.45,
                    "final_score": 0.40,
                    "improvement": 0.10,
                    "raw_initial_score": 0.45,
                    "raw_final_score": 0.40,
                    "original_pairwise": {"faithful": True},
                    "edits_applied": 1,
                    "output_path": output_path,
                    "repro_meta_path": side2_p,
                }

            ag2 = _make_agent(_edit_refined, lambda _im, **_k: {"overall_score": 0.30})
            svc2 = PhotoAgentService(agent=ag2)
            with mock.patch(
                "photoagent.retouch.holistic_pass",
                return_value=(
                    holistic_cand,
                    [{"editor": "nano_banana", "score": 0.40, "chosen": True}],
                ),
            ):
                r2 = svc2.edit(EditRequest(input_path=in_p, output_path=out2, gear="standard"))
            s2 = json.loads(Path(side2_p).read_text(encoding="utf-8"))
            self.assertEqual(r2.holistic["final"], "refined")
            self.assertEqual(r2.edits_applied, 2)
            self.assertAlmostEqual(r2.raw_result["refinement_raw_initial_score"], 0.45, places=4)
            self.assertAlmostEqual(r2.raw_result["refinement_raw_final_score"], 0.40, places=4)
            self.assertAlmostEqual(s2["refinement_raw_initial_score"], 0.45, places=4)
            self.assertAlmostEqual(s2["refinement_raw_final_score"], 0.40, places=4)
            self.assertAlmostEqual(s2["total_improvement"], 0.10, places=4)
            self.assertEqual(
                Image.open(out2).convert("RGB").tobytes(),
                refined_cand.tobytes(),
            )

            # 3) Holistic attempted, agent wins (raw_final_score=0.786 preserved, no refinement_*)
            out3 = str(Path(td) / "agent_wins.png")
            side3_p = sidecar_path_for(out3)

            def _edit_agent_wins(input_path, output_path, **_kw):
                agent_cand.save(output_path)
                Path(side3_p).write_text(
                    json.dumps(
                        {
                            "initial_score": 0.30,
                            "final_score": 0.33,
                            "total_improvement": 0.03,
                            "raw_initial_score": 0.30,
                            "raw_final_score": 0.786,
                            "edit_summary": {
                                "rounds": [
                                    {
                                        "round": 1,
                                        "op": "brightness",
                                        "editor": "cv2",
                                        "accepted": True,
                                        "gain": 0.03,
                                    }
                                ]
                            },
                            "models_used": ["cv2"],
                        }
                    ),
                    encoding="utf-8",
                )
                return {
                    "success": True,
                    "exit_kind": "edited",
                    "initial_score": 0.30,
                    "final_score": 0.33,
                    "improvement": 0.03,
                    "raw_initial_score": 0.30,
                    "raw_final_score": 0.786,
                    "edits_applied": 1,
                    "output_path": output_path,
                    "repro_meta_path": side3_p,
                }

            ag3 = _make_agent(_edit_agent_wins, lambda _im, **_k: {"overall_score": 0.30})
            svc3 = PhotoAgentService(agent=ag3)
            with mock.patch(
                "photoagent.retouch.holistic_pass",
                return_value=(
                    None,
                    [{"editor": "nano_banana", "score": 0.25, "chosen": False}],
                ),
            ):
                r3 = svc3.edit(EditRequest(input_path=in_p, output_path=out3, gear="standard"))
            s3 = json.loads(Path(side3_p).read_text(encoding="utf-8"))
            self.assertEqual(r3.holistic["final"], "agent")
            self.assertAlmostEqual(r3.raw_result["raw_final_score"], 0.786, places=4)
            self.assertAlmostEqual(s3["raw_final_score"], 0.786, places=4)
            self.assertAlmostEqual(s3["final_score"], 0.33, places=4)
            self.assertAlmostEqual(s3["total_improvement"], 0.03, places=4)
            self.assertNotIn("refinement_raw_initial_score", r3.raw_result)
            self.assertNotIn("refinement_raw_final_score", r3.raw_result)
            self.assertNotIn("refinement_raw_initial_score", s3)
            self.assertNotIn("refinement_raw_final_score", s3)


    def test_v11_retouch_scene_selection_and_lazy_vlm_credential_binding(self):
        """Real PhotoAgentService Retouch scene selection & lazy VLM clients enforce bindings."""
        import base64
        import io

        from photoagent.config_loader import REPO_ROOT
        from photoagent.providers import CredentialBindingError, ProviderNotConfiguredError
        from photoagent.service import EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.evaluation_scorers import _InstructionFollowAPIJudge
        from photoagent.sub_agents.planner import EditPlanner

        orig = Image.new("RGB", (48, 48), (40, 80, 120))
        cand = Image.new("RGB", (48, 48), (55, 95, 135))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        sdk_calls = []
        gemini_calls = []

        class _FakeOpenAI:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                sdk_calls.append(("openai", self._api_key, self._base_url))
                txt = (
                    '{"scene": "other", "style": "none"}'
                    if kwargs.get("max_tokens") == 80
                    or kwargs.get("max_completion_tokens") == 80
                    else '{"steps": []}'
                )
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content=txt), finish_reason="stop"
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        class _FakeAnthropic:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.messages = self

            def create(self, **kwargs):
                sdk_calls.append(("anthropic", self._api_key, self._base_url))
                return mock.MagicMock(
                    content=[
                        mock.MagicMock(
                            type="text",
                            text='{"scene": "other", "style": "none", "score": 0.5}',
                        )
                    ],
                    stop_reason="end_turn",
                    usage=mock.MagicMock(input_tokens=1, output_tokens=1),
                )

        def _fake_gemini(url, **_kw):
            gemini_calls.append(url)
            resp = mock.MagicMock(status_code=200)
            resp.json.return_value = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"inlineData": {"mimeType": "image/png", "data": b64_png}}
                            ]
                        }
                    }
                ]
            }
            return resp

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI
        fake_anth = mock.MagicMock()
        fake_anth.Anthropic.side_effect = _FakeAnthropic
        retouch_preset = os.path.join(REPO_ROOT, "config", "presets", "retouch.yaml")

        ev = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev.score = lambda _im, **_k: {
            "overall_score": 0.50,
            "aesthetic_score": 0.50,
            "quality_available": True,
            "comparable_score": 0.50,
        }

        with mock.patch.dict("sys.modules", {"openai": fake_oai, "anthropic": fake_anth}):
            # (a) Default Retouch scene selection with env:SYN_PROVIDER and ${SYN_PROVIDER}
            for prov_ref in ("env:SYN_PROVIDER", "${SYN_PROVIDER}"):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    in_p = str(root / "in.png")
                    orig.save(in_p)
                    cfg_y = root / "retouch_scene.yaml"
                    cfg_y.write_text(
                        f"extends: {retouch_preset}\n"
                        "max_edit_rounds: 1\n"
                        "memory:\n"
                        "  preset: off\n"
                        "orchestration:\n"
                        "  use_cascade_cache: false\n"
                        "perceiver:\n"
                        f"  provider: {prov_ref!r}\n"
                        "  api_key: syn-oai-lit\n"
                        "editor:\n"
                        "  exec_editor:\n"
                        "    enabled_editors: [nano_banana]\n"
                        "    fallback_editor: nano_banana\n"
                        "retouch:\n"
                        "  enable: true\n"
                        "  use_scene_recipes: true\n"
                        "  style: auto\n"
                        "  holistic_gears: []\n",
                        encoding="utf-8",
                    )
                    env = {
                        "SYN_PROVIDER": "openai",
                        "PHOTOAGENT_VLM_PROVIDER": "anthropic",
                        "OPENAI_API_KEY": "syn-oai-env",
                        "ANTHROPIC_API_KEY": "syn-anth-env",
                        "GEMINI_API_KEY": "syn-gem-env",
                        "PHOTOAGENT_HOME": td,
                    }
                    with (
                        mock.patch.dict(os.environ, env, clear=True),
                        mock.patch("requests.post", side_effect=_fake_gemini),
                        mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    ):
                        svc = PhotoAgentService(config_path=str(cfg_y))
                        agent = svc._get_agent()
                        clears = []
                        orig_clear = agent.clear_session
                        agent.clear_session = lambda: (clears.append(True), orig_clear())

                        # Request 1: initial OpenAI -> scene selection + planner use syn-oai-lit
                        sdk_calls.clear()
                        svc.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "o1.png"),
                                gear="standard",
                            )
                        )
                        self.assertGreaterEqual(len(sdk_calls), 1)
                        self.assertTrue(
                            all(c[0] == "openai" and c[1] == "syn-oai-lit" for c in sdk_calls)
                        )

                        # Request 2: SYN_PROVIDER switches to anthropic -> blocked BEFORE scene call
                        os.environ["SYN_PROVIDER"] = "anthropic"
                        sdk_calls.clear()
                        with self.assertRaises(CredentialBindingError):
                            svc.edit(
                                EditRequest(
                                    input_path=in_p,
                                    output_path=str(root / "o2.png"),
                                    gear="standard",
                                )
                            )
                        self.assertEqual(sdk_calls, [])

                        # Request 3: SYN_PROVIDER removed (fallback anthropic) -> blocked
                        os.environ.pop("SYN_PROVIDER", None)
                        sdk_calls.clear()
                        with self.assertRaises(ProviderNotConfiguredError):
                            svc.edit(
                                EditRequest(
                                    input_path=in_p,
                                    output_path=str(root / "o3.png"),
                                    gear="standard",
                                )
                            )
                        self.assertEqual(sdk_calls, [])

                        # Request 4: SYN_PROVIDER restored -> works again with syn-oai-lit
                        os.environ["SYN_PROVIDER"] = "openai"
                        sdk_calls.clear()
                        svc.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "o4.png"),
                                gear="standard",
                            )
                        )
                        self.assertGreaterEqual(len(sdk_calls), 1)
                        self.assertTrue(
                            all(c[0] == "openai" and c[1] == "syn-oai-lit" for c in sdk_calls)
                        )
                        self.assertEqual(len(clears), 4)

            # (b) Destination-origin drift on fixed provider during Retouch scene selection
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                in_p = str(root / "in.png")
                orig.save(in_p)
                cfg_y = root / "retouch_origin.yaml"
                cfg_y.write_text(
                    f"extends: {retouch_preset}\n"
                    "max_edit_rounds: 1\n"
                    "memory:\n"
                    "  preset: off\n"
                    "orchestration:\n"
                    "  use_cascade_cache: false\n"
                    "perceiver:\n"
                    "  provider: openai\n"
                    "  api_key: syn-oai-lit\n"
                    "  base_url: env:SYN_BASE\n"
                    "editor:\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [nano_banana]\n"
                    "    fallback_editor: nano_banana\n"
                    "retouch:\n"
                    "  enable: true\n"
                    "  use_scene_recipes: true\n"
                    "  style: auto\n"
                    "  holistic_gears: []\n",
                    encoding="utf-8",
                )
                env = {
                    "SYN_BASE": "https://one.invalid/v1",
                    "GEMINI_API_KEY": "syn-gem-env",
                    "PHOTOAGENT_HOME": td,
                }
                with (
                    mock.patch.dict(os.environ, env, clear=True),
                    mock.patch("requests.post", side_effect=_fake_gemini),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                ):
                    svc = PhotoAgentService(config_path=str(cfg_y))
                    sdk_calls.clear()
                    svc.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "o1.png"),
                            gear="standard",
                        )
                    )
                    self.assertTrue(
                        all(
                            c[1] == "syn-oai-lit" and c[2] == "https://one.invalid/v1"
                            for c in sdk_calls
                        )
                    )
                    os.environ["SYN_BASE"] = "https://two.invalid/v1"
                    sdk_calls.clear()
                    with self.assertRaises(CredentialBindingError):
                        svc.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "o2.png"),
                                gear="standard",
                            )
                        )
                    self.assertEqual(sdk_calls, [])

            # (c) Lazy EditPlanner and _InstructionFollowAPIJudge enforce init-time bindings
            env_lazy = {
                "SYN_PROVIDER": "openai",
                "ANTHROPIC_API_KEY": "syn-anth-env",
            }
            with mock.patch.dict(os.environ, env_lazy, clear=True):
                ep = EditPlanner({"provider": "env:SYN_PROVIDER", "api_key": "syn-oai-lit"})
                judge = _InstructionFollowAPIJudge(
                    {"provider": "env:SYN_PROVIDER", "api_key": "syn-oai-lit"}
                )
                os.environ["SYN_PROVIDER"] = "anthropic"
                sdk_calls.clear()
                with self.assertRaises(CredentialBindingError):
                    ep._get_client()
                with self.assertRaises(CredentialBindingError):
                    judge.compute(orig, cand, "brighten")
                self.assertEqual(sdk_calls, [])

    def test_v11_null_fallback_disabled_dups_custom_models_mcts_and_nested_http(self):
        """HTTP-boundary regressions for v11 catalog, null-list, MCTS and nested runtime fixes."""
        import base64
        import io

        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import (
            REPO_ROOT,
            apply_config_overrides,
            load_agent_config_file,
        )
        from photoagent.retouch import _build_adapters
        from photoagent.service import EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor

        src = Image.new("RGB", (48, 48), (30, 70, 120))
        out_img = Image.new("RGB", (48, 48), (50, 90, 140))
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(recorded):
            def _post(url, headers=None, json=None, **_kw):
                recorded.append((url, (headers or {}).get("Authorization", "")))
                resp = mock.MagicMock(status_code=200)
                if "ark.cn-beijing.volces.com" in url or "new.invalid" in url:
                    resp.json.return_value = {"data": [{"b64_json": b64_png}]}
                else:
                    resp.json.return_value = {
                        "output": {
                            "choices": [
                                {
                                    "message": {
                                        "content": [
                                            {"image": f"data:image/png;base64,{b64_png}"}
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                return resp

            return _post

        def _exec_http(cfg, editor_name, phase="exec"):
            posts = []
            with mock.patch("requests.post", side_effect=_fake_post(posts)):
                rt = build_editor_runtime_config(cfg["editor"], cfg, phase)
                hyb = HybridImageEditor(rt)
                hyb.registry.get_adapter(editor_name).edit(src, {"description": "brighten"})
                if phase == "exec":
                    fb = _build_adapters(
                        list(cfg["editor"].get("exec_editors") or []),
                        [editor_name],
                        allow_api=True,
                        root_config=cfg,
                    )
                    fb[editor_name].edit(src, {"description": "brighten"})
            return posts

        env = {
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "ARK_API_KEY": "syn-ark-env",
            "OPENAI_API_KEY": "syn-oai-env",
        }
        retouch_preset = os.path.join(REPO_ROOT, "config", "presets", "retouch.yaml")

        with mock.patch.dict(os.environ, env, clear=True):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)

                # (a) Bundled catalog restored via exec_editors: null (YAML & Python)
                p_null = root / "p_bundled_null.yaml"
                p_null.write_text(
                    f"extends: {retouch_preset}\n"
                    "editor:\n"
                    "  exec_editors:\n"
                    "    - name: qwen_image_edit_api\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [qwen_image_edit_api]\n"
                    "    fallback_editor: qwen_image_edit_api\n"
                    "  qwen_image_edit_api_editor:\n"
                    "    api_key: syn-ark-lit\n",
                    encoding="utf-8",
                )
                c_null = root / "c_bundled_null.yaml"
                c_null.write_text(
                    "extends: p_bundled_null.yaml\neditor:\n  exec_editors: null\n",
                    encoding="utf-8",
                )
                for cfg_obj in (
                    load_agent_config_file(str(c_null)),
                    apply_config_overrides(
                        load_agent_config_file(str(p_null)),
                        {"editor": {"exec_editors": None}},
                        config_path=str(p_null),
                    ),
                ):
                    posts = _exec_http(cfg_obj, "qwen_image_edit_api")
                    self.assertEqual(len(posts), 2)
                    for url, auth in posts:
                        self.assertIn("dashscope.aliyuncs.com", url)
                        self.assertEqual(auth, "Bearer syn-ds-env")

                # (b) Generic editor.editors fallback on exec_editors: null (YAML & Python)
                p_gen = root / "p_gen.yaml"
                p_gen.write_text(
                    "editor:\n"
                    "  catalog: null\n"
                    "  editors:\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "  studio_editor:\n"
                    "    api_key: syn-ds-lit\n",
                    encoding="utf-8",
                )
                c_gen = root / "c_gen.yaml"
                c_gen.write_text(
                    "extends: p_gen.yaml\neditor:\n  exec_editors: null\n",
                    encoding="utf-8",
                )
                for cfg_obj in (
                    load_agent_config_file(str(c_gen)),
                    apply_config_overrides(
                        load_agent_config_file(str(p_gen)),
                        {"editor": {"exec_editors": None}},
                        config_path=str(p_gen),
                    ),
                ):
                    posts = _exec_http(cfg_obj, "studio")
                    self.assertEqual(len(posts), 2)
                    for url, auth in posts:
                        self.assertIn("ark.cn-beijing.volces.com", url)
                        self.assertEqual(auth, "Bearer syn-ark-env")

                # (c) cat1 -> cat2 replacement with inherited generic editor.editors
                cat1 = root / "cat1.yaml"
                cat1.write_text(
                    "exec_editors:\n"
                    "  - name: studio\n"
                    "    model_type: dashscope_image\n"
                    "    op_strengths: [semantic_edit]\n",
                    encoding="utf-8",
                )
                cat2 = root / "cat2.yaml"
                cat2.write_text(
                    "exec_editors:\n"
                    "  - name: studio\n"
                    "    model_type: ark_image\n"
                    "    op_strengths: [semantic_edit]\n",
                    encoding="utf-8",
                )
                p_gen_cat = root / "p_gen_cat.yaml"
                p_gen_cat.write_text(
                    "editor:\n"
                    "  catalog: cat1.yaml\n"
                    "  editors:\n"
                    "    - name: studio\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "  studio_editor:\n"
                    "    api_key: syn-ds-lit\n",
                    encoding="utf-8",
                )
                c_gen_cat = root / "c_gen_cat.yaml"
                c_gen_cat.write_text(
                    "extends: p_gen_cat.yaml\neditor:\n  catalog: cat2.yaml\n",
                    encoding="utf-8",
                )
                for cfg_obj in (
                    load_agent_config_file(str(c_gen_cat)),
                    apply_config_overrides(
                        load_agent_config_file(str(p_gen_cat)),
                        {"editor": {"catalog": str(cat2)}},
                        config_path=str(p_gen_cat),
                    ),
                ):
                    for url, auth in _exec_http(cfg_obj, "studio"):
                        self.assertIn("ark.cn-beijing.volces.com", url)
                        self.assertEqual(auth, "Bearer syn-ark-env")

                # (d) Disabled duplicate profile does not obscure active model_type
                p_dup = root / "p_dup.yaml"
                p_dup.write_text(
                    "editor:\n"
                    "  catalog: null\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      enabled: false\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "  studio_editor:\n"
                    "    api_key: syn-ds-lit\n",
                    encoding="utf-8",
                )
                c_dup = root / "c_dup.yaml"
                c_dup.write_text(
                    "extends: p_dup.yaml\n"
                    "editor:\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n",
                    encoding="utf-8",
                )
                for url, auth in _exec_http(load_agent_config_file(str(c_dup)), "studio"):
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

                # (e) YAML custom_models expansion changing provider strips old literal
                p_cust = root / "p_cust.yaml"
                p_cust.write_text(
                    "editor:\n"
                    "  catalog: null\n"
                    "  exec_editors: []\n"
                    "  exec_editor:\n"
                    "    enabled_editors: []\n"
                    "  custom_models: [m1]\n"
                    "  custom_edit:\n"
                    "    provider: dashscope_image\n"
                    "  custom_m1_editor:\n"
                    "    api_key: syn-ds-lit\n",
                    encoding="utf-8",
                )
                c_cust = root / "c_cust.yaml"
                c_cust.write_text(
                    "extends: p_cust.yaml\n"
                    "editor:\n"
                    "  custom_edit:\n"
                    "    provider: ark_image\n",
                    encoding="utf-8",
                )
                for url, auth in _exec_http(load_agent_config_file(str(c_cust)), "custom_m1"):
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

                # (f) Missing parent-relative catalog cannot be hijacked by child-dir file
                dir_a = root / "dir_a"
                dir_b = root / "dir_b"
                dir_a.mkdir()
                dir_b.mkdir()
                (dir_a / "parent.yaml").write_text(
                    "editor:\n"
                    "  catalog: missing_rel.yaml\n"
                    "  studio_editor:\n"
                    "    api_key: syn-ds-lit\n",
                    encoding="utf-8",
                )
                (dir_b / "missing_rel.yaml").write_text(
                    "exec_editors:\n"
                    "  - name: studio\n"
                    "    model_type: ark_image\n"
                    "    op_strengths: [semantic_edit]\n",
                    encoding="utf-8",
                )
                (dir_b / "child.yaml").write_text(
                    "extends: ../dir_a/parent.yaml\n", encoding="utf-8"
                )
                with self.assertRaises(FileNotFoundError):
                    load_agent_config_file(str(dir_b / "child.yaml"))

                # (g) Replacement catalog credential precedence parity (YAML vs Python)
                cat_old = root / "cat_old.yaml"
                cat_old.write_text(
                    "exec_editors:\n"
                    "  - name: studio\n"
                    "    model_type: dashscope_image\n"
                    "    op_strengths: [semantic_edit]\n"
                    "studio_editor:\n"
                    "  api_key: syn-ds-cat1\n",
                    encoding="utf-8",
                )
                p_cat_prec = root / "p_cat_prec.yaml"
                p_cat_prec.write_text(
                    "editor:\n"
                    "  catalog: cat_old.yaml\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n",
                    encoding="utf-8",
                )
                repl_cases = [
                    (
                        "cat_ark_rt.yaml",
                        "exec_editors:\n  - name: studio\n    model_type: ark_image\n"
                        "    op_strengths: [semantic_edit]\n"
                        "studio_editor:\n  api_key: syn-ark-cat2\n",
                        "ark.cn-beijing.volces.com",
                        "Bearer syn-ark-cat2",
                    ),
                    (
                        "cat_ds_rt.yaml",
                        "exec_editors:\n  - name: studio\n    model_type: dashscope_image\n"
                        "    op_strengths: [semantic_edit]\n"
                        "studio_editor:\n  api_key: syn-ds-cat2\n",
                        "dashscope.aliyuncs.com",
                        "Bearer syn-ds-cat2",
                    ),
                    (
                        "cat_ds_prof.yaml",
                        "exec_editors:\n  - name: studio\n    model_type: dashscope_image\n"
                        "    op_strengths: [semantic_edit]\n"
                        "    api_config:\n      api_key: syn-ds-prof2\n",
                        "dashscope.aliyuncs.com",
                        "Bearer syn-ds-prof2",
                    ),
                ]
                for idx, (cname, cbody, host_sub, exp_auth) in enumerate(repl_cases):
                    cf = root / cname
                    cf.write_text(cbody, encoding="utf-8")
                    yc = root / f"c_prec_{idx}.yaml"
                    yc.write_text(
                        f"extends: p_cat_prec.yaml\neditor:\n  catalog: {cname}\n",
                        encoding="utf-8",
                    )
                    for cfg_obj in (
                        load_agent_config_file(str(yc)),
                        apply_config_overrides(
                            load_agent_config_file(str(p_cat_prec)),
                            {"editor": {"catalog": str(cf)}},
                            config_path=str(p_cat_prec),
                        ),
                    ):
                        for url, auth in _exec_http(cfg_obj, "studio"):
                            self.assertIn(host_sub, url)
                            self.assertEqual(auth, exp_auth)

                # (h) Active MCTS cross-phase same-name collision isolates shared literal
                p_mcts = root / "p_mcts.yaml"
                p_mcts.write_text(
                    "use_mcts: false\n"
                    "editor:\n"
                    "  catalog: null\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  simple_editors:\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "      api_config:\n"
                    "        api_key: env:ARK_API_KEY\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "  simple_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "  studio_editor:\n"
                    "    api_key: syn-ds-lit\n",
                    encoding="utf-8",
                )
                c_mcts = root / "c_mcts.yaml"
                c_mcts.write_text("extends: p_mcts.yaml\nuse_mcts: true\n", encoding="utf-8")
                for cfg_obj in (
                    load_agent_config_file(str(c_mcts)),
                    apply_config_overrides(
                        load_agent_config_file(str(p_mcts)),
                        {"use_mcts": True},
                        config_path=str(p_mcts),
                    ),
                ):
                    sim_posts = _exec_http(cfg_obj, "studio", phase="simple")
                    self.assertEqual(len(sim_posts), 1)
                    self.assertIn("ark.cn-beijing.volces.com", sim_posts[0][0])
                    self.assertEqual(sim_posts[0][1], "Bearer syn-ark-env")
                    exec_posts = _exec_http(cfg_obj, "studio", phase="exec")
                    for url, auth in exec_posts:
                        self.assertIn("dashscope.aliyuncs.com", url)
                        self.assertEqual(auth, "Bearer syn-ds-env")

                # (i) Nested runtime overrides: URL-only isolation & model_type transition
                p_nest_url = root / "p_nest_url.yaml"
                p_nest_url.write_text(
                    "editor:\n"
                    "  catalog: null\n"
                    "  exec_editors:\n"
                    "    - name: flux\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [flux]\n"
                    "    fallback_editor: flux\n"
                    "  flux_editor:\n"
                    "    api_key: syn-ark-lit\n",
                    encoding="utf-8",
                )
                c_nest_url = root / "c_nest_url.yaml"
                c_nest_url.write_text(
                    "extends: p_nest_url.yaml\n"
                    "editor:\n"
                    "  exec_editor:\n"
                    "    flux_editor:\n"
                    "      base_url: https://new.invalid/api/v3\n",
                    encoding="utf-8",
                )
                for cfg_obj in (
                    load_agent_config_file(str(c_nest_url)),
                    apply_config_overrides(
                        load_agent_config_file(str(p_nest_url)),
                        {
                            "editor": {
                                "exec_editor": {
                                    "flux_editor": {"base_url": "https://new.invalid/api/v3"}
                                }
                            }
                        },
                        config_path=str(p_nest_url),
                    ),
                ):
                    rt = build_editor_runtime_config(cfg_obj["editor"], cfg_obj, "exec")
                    ad = HybridImageEditor(rt).registry.get_adapter("flux")
                    self.assertFalse(ad.is_available())
                    self.assertEqual(ad._editor.api_key, "")

                for ed_name in ("flux", "step1x"):
                    p_nmt = root / f"p_nmt_{ed_name}.yaml"
                    p_nmt.write_text(
                        "editor:\n"
                        "  catalog: null\n"
                        "  exec_editors:\n"
                        f"    - name: {ed_name}\n"
                        "      model_type: dashscope_image\n"
                        "      op_strengths: [semantic_edit]\n"
                        "  exec_editor:\n"
                        f"    enabled_editors: [{ed_name}]\n"
                        f"    fallback_editor: {ed_name}\n"
                        f"    {ed_name}_editor:\n"
                        "      api_key: syn-ds-lit\n",
                        encoding="utf-8",
                    )
                    c_nmt = root / f"c_nmt_{ed_name}.yaml"
                    c_nmt.write_text(
                        f"extends: p_nmt_{ed_name}.yaml\n"
                        "editor:\n"
                        "  exec_editors:\n"
                        f"    - name: {ed_name}\n"
                        "      model_type: ark_image\n"
                        "      op_strengths: [semantic_edit]\n"
                        "      api_config:\n"
                        "        api_key: env:ARK_API_KEY\n",
                        encoding="utf-8",
                    )
                    for cfg_obj in (
                        load_agent_config_file(str(c_nmt)),
                        apply_config_overrides(
                            load_agent_config_file(str(p_nmt)),
                            {
                                "editor": {
                                    "exec_editors": [
                                        {
                                            "name": ed_name,
                                            "model_type": "ark_image",
                                            "op_strengths": ["semantic_edit"],
                                            "api_config": {"api_key": "env:ARK_API_KEY"},
                                        }
                                    ]
                                }
                            },
                            config_path=str(p_nmt),
                        ),
                    ):
                        for url, auth in _exec_http(cfg_obj, ed_name):
                            self.assertIn("ark.cn-beijing.volces.com", url)
                            self.assertEqual(auth, "Bearer syn-ark-env")

                # (j) Complete PhotoAgentService.edit() session on bundled catalog replacement
                svc_y = root / "c_svc_bundled.yaml"
                svc_y.write_text(
                    f"extends: {retouch_preset}\n"
                    "max_edit_rounds: 1\n"
                    "memory:\n"
                    "  preset: off\n"
                    "orchestration:\n"
                    "  use_cascade_cache: false\n"
                    "perceiver:\n"
                    "  provider: openai\n"
                    "  api_key: syn-oai-env\n"
                    "editor:\n"
                    "  exec_editors:\n"
                    "    - name: qwen_image_edit_api\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [qwen_image_edit_api]\n"
                    "    fallback_editor: qwen_image_edit_api\n"
                    "retouch:\n"
                    "  enable: true\n"
                    "  use_scene_recipes: false\n"
                    "  style: none\n"
                    "  holistic_gears: [standard]\n"
                    "  holistic_editors: [qwen_image_edit_api]\n",
                    encoding="utf-8",
                )
                in_p = str(root / "svc_in.png")
                out_p = str(root / "svc_out.png")
                src.save(in_p)
                svc_posts = []
                ev = CombinedQualityEvaluator(
                    {
                        "use_clip": False,
                        "use_aesthetic": False,
                        "use_imagereward": False,
                        "use_brisque": False,
                        "ugc": {"enabled": False},
                        "pairwise": {"enable": False},
                        "realism": {"enable": False},
                        "preference": {"enable": False},
                        "style_consistency": {"enable": False},
                    }
                )
                ev.score = lambda im, **_k: {
                    "overall_score": 0.30 if im.convert("RGB").tobytes() == src.tobytes() else 0.40,
                    "aesthetic_score": 0.40,
                    "quality_available": True,
                    "comparable_score": (
                        0.30 if im.convert("RGB").tobytes() == src.tobytes() else 0.40
                    ),
                }
                ev.last_pairwise_verdict = {"faithful": True}

                class _FakeOai:
                    def __init__(self, **_kw):
                        self.chat = self
                        self.completions = self

                    def create(self, **_kw):
                        return mock.MagicMock(
                            choices=[
                                mock.MagicMock(
                                    message=mock.MagicMock(content='{"steps": []}'),
                                    finish_reason="stop",
                                )
                            ],
                            usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                        )

                fake_oai_mod = mock.MagicMock()
                fake_oai_mod.OpenAI.side_effect = _FakeOai
                with (
                    mock.patch.dict("sys.modules", {"openai": fake_oai_mod}),
                    mock.patch.dict(os.environ, {**env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(svc_posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                ):
                    svc = PhotoAgentService(config_path=str(svc_y))
                    svc.edit(EditRequest(input_path=in_p, output_path=out_p, gear="standard"))
                self.assertGreaterEqual(len(svc_posts), 1)
                for url, auth in svc_posts:
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

    def test_v11_retouch_real_holistic_pass_end_to_end_reconciliation(self):
        """Real PhotoAgentService + real holistic_pass HTTP verifies PNG & sidecar diagnostics."""
        import base64
        import io
        import json

        from photoagent.config_loader import REPO_ROOT
        from photoagent.result_serialization import sidecar_path_for
        from photoagent.service import EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        orig = Image.new("RGB", (48, 48), (30, 50, 70))
        holistic_cand = Image.new("RGB", (48, 48), (45, 75, 100))
        refined_cand = Image.new("RGB", (48, 48), (60, 90, 115))

        def _b64(im):
            b = io.BytesIO()
            im.save(b, format="PNG")
            return base64.b64encode(b.getvalue()).decode("ascii")

        holistic_b64 = _b64(holistic_cand)
        refined_b64 = _b64(refined_cand)
        retouch_preset = os.path.join(REPO_ROOT, "config", "presets", "retouch.yaml")

        def _make_gem_seq(seq):
            idx = [0]

            def _fake_gem(url, **_kw):
                cur = seq[min(idx[0], len(seq) - 1)]
                idx[0] += 1
                resp = mock.MagicMock(status_code=200)
                resp.json.return_value = {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"inlineData": {"mimeType": "image/png", "data": cur}}
                                ]
                            }
                        }
                    ]
                }
                return resp

            return _fake_gem

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_p = str(root / "in.png")
            orig.save(in_p)
            cfg_y = root / "real_holistic.yaml"
            cfg_y.write_text(
                f"extends: {retouch_preset}\n"
                "max_edit_rounds: 1\n"
                "restore_resolution: false\n"
                "accept_best_effort_on_exhaust: false\n"
                "memory:\n"
                "  preset: off\n"
                "orchestration:\n"
                "  use_cascade_cache: false\n"
                "perceiver:\n"
                "  provider: openai\n"
                "  api_key: syn-oai-env\n"
                "editor:\n"
                "  exec_editor:\n"
                "    enabled_editors: [nano_banana]\n"
                "    fallback_editor: nano_banana\n"
                "retouch:\n"
                "  enable: true\n"
                "  use_scene_recipes: false\n"
                "  style: none\n"
                "  holistic_gears: [standard]\n"
                "  holistic_editors: [nano_banana]\n",
                encoding="utf-8",
            )
            env = {
                "GEMINI_API_KEY": "syn-gem-env",
                "OPENAI_API_KEY": "syn-oai-env",
                "PHOTOAGENT_HOME": td,
            }

            # 1) One-shot holistic winner (no refinement steps produced)
            ev1 = CombinedQualityEvaluator(
                {
                    "use_clip": False,
                    "use_aesthetic": False,
                    "use_imagereward": False,
                    "use_brisque": False,
                    "ugc": {"enabled": False},
                    "pairwise": {"enable": False},
                    "realism": {"enable": False},
                    "preference": {"enable": False},
                    "style_consistency": {"enable": False},
                }
            )

            def _score_oneshot(im, before_image=None, **_kw):
                is_orig = im.convert("RGB").tobytes() == orig.tobytes()
                if is_orig:
                    val = 0.30
                elif before_image is not None:
                    val = 0.40
                    ev1.last_pairwise_verdict = {
                        "parse_ok": True,
                        "preference": 1,
                        "faithful": True,
                        "score": 0.9,
                    }
                else:
                    val = 0.45
                return {
                    "overall_score": val,
                    "aesthetic_score": val,
                    "quality_available": True,
                    "comparable_score": val,
                }

            ev1.score = _score_oneshot
            out1 = str(root / "oneshot.png")
            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch("requests.post", side_effect=_make_gem_seq([holistic_b64])),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev1),
                mock.patch.object(VLMInstructionGenerator, "plan_atomic_steps", return_value=[]),
            ):
                res1 = PhotoAgentService(config_path=str(cfg_y)).edit(
                    EditRequest(input_path=in_p, output_path=out1, gear="standard")
                )
            s1 = json.loads(Path(sidecar_path_for(out1)).read_text(encoding="utf-8"))
            self.assertEqual(res1.holistic["final"], "one-shot")
            self.assertEqual(res1.edits_applied, 1)
            self.assertAlmostEqual(res1.raw_result["initial_score"], 0.30, places=4)
            self.assertAlmostEqual(res1.raw_result["final_score"], 0.40, places=4)
            self.assertAlmostEqual(res1.raw_result["improvement"], 0.10, places=4)
            self.assertAlmostEqual(res1.raw_result["refinement_raw_initial_score"], 0.45, places=4)
            self.assertAlmostEqual(res1.raw_result["refinement_raw_final_score"], 0.45, places=4)
            self.assertAlmostEqual(s1["initial_score"], 0.30, places=4)
            self.assertAlmostEqual(s1["final_score"], 0.40, places=4)
            self.assertAlmostEqual(s1["total_improvement"], 0.10, places=4)
            self.assertAlmostEqual(s1["raw_final_score"], 0.40, places=4)
            self.assertAlmostEqual(s1["refinement_raw_initial_score"], 0.45, places=4)
            self.assertAlmostEqual(s1["refinement_raw_final_score"], 0.45, places=4)
            self.assertEqual(Image.open(out1).convert("RGB").tobytes(), holistic_cand.tobytes())

            # 2) Refined holistic winner (real holistic_pass + real Gemini refinement step)
            ev2 = CombinedQualityEvaluator(
                {
                    "use_clip": False,
                    "use_aesthetic": False,
                    "use_imagereward": False,
                    "use_brisque": False,
                    "ugc": {"enabled": False},
                    "pairwise": {"enable": False},
                    "realism": {"enable": False},
                    "preference": {"enable": False},
                    "style_consistency": {"enable": False},
                }
            )

            def _score_refined(im, before_image=None, **_kw):
                raw_b = im.convert("RGB").tobytes()
                if raw_b == orig.tobytes():
                    val = 0.30
                elif raw_b == holistic_cand.tobytes():
                    if before_image is not None:
                        val = 0.40
                        ev2.last_pairwise_verdict = {
                            "parse_ok": True,
                            "preference": 1,
                            "faithful": True,
                            "score": 0.9,
                        }
                    else:
                        val = 0.45
                else:
                    if before_image is not None:
                        val = 0.40
                        ev2.last_pairwise_verdict = {
                            "parse_ok": True,
                            "preference": 1,
                            "faithful": True,
                            "score": 0.95,
                        }
                    else:
                        val = 0.50
                return {
                    "overall_score": val,
                    "aesthetic_score": val,
                    "quality_available": True,
                    "comparable_score": val,
                }

            ev2.score = _score_refined
            out2 = str(root / "refined.png")
            with (
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch(
                    "requests.post", side_effect=_make_gem_seq([holistic_b64, refined_b64])
                ),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev2),
                mock.patch.object(
                    VLMInstructionGenerator,
                    "plan_atomic_steps",
                    return_value=[
                        {
                            "prompt": "gently polish contrast",
                            "description": "gently polish contrast",
                            "op_type": "semantic_edit",
                            "metadata": {},
                        }
                    ],
                ),
                mock.patch.object(
                    VLMInstructionGenerator,
                    "rank_actions",
                    lambda self_p, _im, acts, **_kw: list(acts),
                ),
            ):
                res2 = PhotoAgentService(config_path=str(cfg_y)).edit(
                    EditRequest(input_path=in_p, output_path=out2, gear="standard")
                )
            s2 = json.loads(Path(sidecar_path_for(out2)).read_text(encoding="utf-8"))
            self.assertEqual(res2.holistic["final"], "refined")
            self.assertEqual(res2.edits_applied, 2)
            self.assertAlmostEqual(res2.raw_result["initial_score"], 0.30, places=4)
            self.assertAlmostEqual(res2.raw_result["final_score"], 0.40, places=4)
            self.assertAlmostEqual(res2.raw_result["improvement"], 0.10, places=4)
            self.assertAlmostEqual(res2.raw_result["refinement_raw_initial_score"], 0.45, places=4)
            self.assertAlmostEqual(s2["initial_score"], 0.30, places=4)
            self.assertAlmostEqual(s2["final_score"], 0.40, places=4)
            self.assertAlmostEqual(s2["total_improvement"], 0.10, places=4)
            self.assertAlmostEqual(s2["refinement_raw_initial_score"], 0.45, places=4)
            self.assertEqual(Image.open(out2).convert("RGB").tobytes(), refined_cand.tobytes())


    def test_v12_deferred_scene_selection_unresolved_lazy_vlm_and_hosted_origin_drift(self):
        """Deferred Retouch scene selection, unresolved lazy VLM, and hosted origin drift."""
        import base64
        import io

        from photoagent.config_loader import REPO_ROOT
        from photoagent.providers import CredentialBindingError
        from photoagent.service import EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.evaluation_scorers import _InstructionFollowAPIJudge
        from photoagent.sub_agents.planner import EditPlanner

        orig = Image.new("RGB", (48, 48), (35, 75, 115))
        cand = Image.new("RGB", (48, 48), (50, 90, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
        retouch_preset = os.path.join(REPO_ROOT, "config", "presets", "retouch.yaml")

        sdk_calls = []

        class _FakeOpenAI:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                sdk_calls.append(("openai", self._api_key, self._base_url))
                txt = (
                    '{"scene": "other", "style": "none"}'
                    if kwargs.get("max_tokens") == 80
                    or kwargs.get("max_completion_tokens") == 80
                    else '{"steps": []}'
                )
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content=txt), finish_reason="stop"
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        class _FakeAnthropic:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.messages = self

            def create(self, **_kw):
                sdk_calls.append(("anthropic", self._api_key, self._base_url))
                return mock.MagicMock(
                    content=[
                        mock.MagicMock(
                            type="text", text='{"scene": "other", "style": "none"}'
                        )
                    ],
                    stop_reason="end_turn",
                    usage=mock.MagicMock(input_tokens=1, output_tokens=1),
                )

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI
        fake_anth = mock.MagicMock()
        fake_anth.Anthropic.side_effect = _FakeAnthropic

        ev = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev.score = lambda _im, **_k: {
            "overall_score": 0.40,
            "aesthetic_score": 0.40,
            "quality_available": True,
            "comparable_score": 0.40,
        }

        def _fast_stub_post(*_a, **_kw):
            r = mock.MagicMock(status_code=200)
            r.json.return_value = {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"inlineData": {"mimeType": "image/png", "data": b64_png}}
                            ]
                        }
                    }
                ]
            }
            return r

        with mock.patch.dict("sys.modules", {"openai": fake_oai, "anthropic": fake_anth}):
            # (a) Deferred first scene selection: gear="none", then drift, then gear="standard"
            for prov_ref in ("env:SYN_PROVIDER", "${SYN_PROVIDER}"):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    in_p = str(root / "in.png")
                    orig.save(in_p)
                    cfg_y = root / "deferred_scene.yaml"
                    cfg_y.write_text(
                        f"extends: {retouch_preset}\n"
                        "max_edit_rounds: 1\n"
                        "memory:\n"
                        "  preset: off\n"
                        "orchestration:\n"
                        "  use_cascade_cache: false\n"
                        "perceiver:\n"
                        f"  provider: {prov_ref!r}\n"
                        "  api_key: syn-oai-lit\n"
                        "editor:\n"
                        "  exec_editor:\n"
                        "    enabled_editors: [nano_banana]\n"
                        "    fallback_editor: nano_banana\n"
                        "retouch:\n"
                        "  enable: true\n"
                        "  use_scene_recipes: true\n"
                        "  style: auto\n"
                        "  holistic_gears: []\n",
                        encoding="utf-8",
                    )
                    env = {
                        "SYN_PROVIDER": "openai",
                        "PHOTOAGENT_VLM_PROVIDER": "anthropic",
                        "OPENAI_API_KEY": "syn-oai-env",
                        "ANTHROPIC_API_KEY": "syn-anth-env",
                        "GEMINI_API_KEY": "syn-gem-env",
                        "PHOTOAGENT_HOME": td,
                    }
                    with (
                        mock.patch.dict(os.environ, env, clear=True),
                        mock.patch("requests.post", side_effect=_fast_stub_post),
                        mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    ):
                        svc = PhotoAgentService(config_path=str(cfg_y))
                        agent = svc._get_agent()
                        clears = []
                        orig_clear = agent.clear_session
                        agent.clear_session = lambda: (clears.append(True), orig_clear())

                        # Request 1: gear="none" (defers scene select; planner inits OpenAI)
                        sdk_calls.clear()
                        svc.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "o1.png"),
                                gear="none",
                            )
                        )
                        self.assertTrue(
                            all(c[0] == "openai" and c[1] == "syn-oai-lit" for c in sdk_calls)
                        )

                        # Switch SYN_PROVIDER -> anthropic, now first standard scene-selection call
                        os.environ["SYN_PROVIDER"] = "anthropic"
                        sdk_calls.clear()
                        with self.assertRaises(CredentialBindingError):
                            svc.edit(
                                EditRequest(
                                    input_path=in_p,
                                    output_path=str(root / "o2.png"),
                                    gear="standard",
                                )
                            )
                        self.assertEqual(sdk_calls, [])

                        # Restore SYN_PROVIDER -> openai: standard scene selection succeeds
                        os.environ["SYN_PROVIDER"] = "openai"
                        sdk_calls.clear()
                        svc.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "o3.png"),
                                gear="standard",
                            )
                        )
                        self.assertGreaterEqual(len(sdk_calls), 1)
                        self.assertTrue(
                            all(c[0] == "openai" and c[1] == "syn-oai-lit" for c in sdk_calls)
                        )
                        self.assertEqual(len(clears), 3)

            # (b) Deferred scene selection with destination-origin drift (literal + foreign key)
            for key_spec, extra_env, exp_key in (
                ("syn-oai-lit", {}, "syn-oai-lit"),
                ("env:SYN_FOREIGN_VLM", {"SYN_FOREIGN_VLM": "syn-for-vlm"}, "syn-for-vlm"),
            ):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    in_p = str(root / "in.png")
                    orig.save(in_p)
                    cfg_y = root / "deferred_origin.yaml"
                    cfg_y.write_text(
                        f"extends: {retouch_preset}\n"
                        "max_edit_rounds: 1\n"
                        "memory:\n"
                        "  preset: off\n"
                        "orchestration:\n"
                        "  use_cascade_cache: false\n"
                        "perceiver:\n"
                        "  provider: openai\n"
                        f"  api_key: {key_spec!r}\n"
                        "  base_url: env:SYN_BASE\n"
                        "editor:\n"
                        "  exec_editor:\n"
                        "    enabled_editors: [nano_banana]\n"
                        "    fallback_editor: nano_banana\n"
                        "retouch:\n"
                        "  enable: true\n"
                        "  use_scene_recipes: true\n"
                        "  style: auto\n"
                        "  holistic_gears: []\n",
                        encoding="utf-8",
                    )
                    env = {
                        "SYN_BASE": "https://one.invalid/v1",
                        "GEMINI_API_KEY": "syn-gem-env",
                        "PHOTOAGENT_HOME": td,
                        **extra_env,
                    }
                    with (
                        mock.patch.dict(os.environ, env, clear=True),
                        mock.patch("requests.post", side_effect=_fast_stub_post),
                        mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    ):
                        svc = PhotoAgentService(config_path=str(cfg_y))
                        svc.edit(
                            EditRequest(
                                input_path=in_p, output_path=str(root / "o1.png"), gear="none"
                            )
                        )
                        os.environ["SYN_BASE"] = "https://two.invalid/v1"
                        sdk_calls.clear()
                        with self.assertRaises(CredentialBindingError):
                            svc.edit(
                                EditRequest(
                                    input_path=in_p,
                                    output_path=str(root / "o2.png"),
                                    gear="standard",
                                )
                            )
                        self.assertEqual(sdk_calls, [])
                        os.environ["SYN_BASE"] = "https://one.invalid/v1"
                        sdk_calls.clear()
                        svc.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "o3.png"),
                                gear="standard",
                            )
                        )
                        self.assertTrue(
                            all(
                                c[1] == exp_key and c[2] == "https://one.invalid/v1"
                                for c in sdk_calls
                            )
                        )

            # (c) Unresolved lazy binding fails closed on provider or origin drift
            with mock.patch.dict(os.environ, {"SYN_PROVIDER": "openai"}, clear=True):
                ep = EditPlanner(
                    {
                        "provider": "env:SYN_PROVIDER",
                        "api_key": "syn-oai-lit",
                        "base_url": "env:SYN_BASE",
                    }
                )
                judge = _InstructionFollowAPIJudge(
                    {
                        "provider": "env:SYN_PROVIDER",
                        "api_key": "syn-oai-lit",
                        "base_url": "env:SYN_BASE",
                    }
                )
                os.environ["SYN_PROVIDER"] = "anthropic"
                os.environ["SYN_BASE"] = "https://api.anthropic.com"
                sdk_calls.clear()
                with self.assertRaises(CredentialBindingError):
                    ep.is_available()
                with self.assertRaises(CredentialBindingError):
                    judge.compute(orig, cand, "brighten")
                self.assertEqual(sdk_calls, [])

            with mock.patch.dict(
                os.environ,
                {"SYN_PROVIDER": "openai", "SYN_BASE": "https://one.invalid/v1"},
                clear=True,
            ):
                ep2 = EditPlanner(
                    {
                        "provider": "env:SYN_PROVIDER",
                        "api_key": "env:SYN_FOREIGN_KEY",
                        "base_url": "env:SYN_BASE",
                    }
                )
                judge2 = _InstructionFollowAPIJudge(
                    {
                        "provider": "env:SYN_PROVIDER",
                        "api_key": "env:SYN_FOREIGN_KEY",
                        "base_url": "env:SYN_BASE",
                    }
                )
                os.environ["SYN_FOREIGN_KEY"] = "syn-for-key"
                os.environ["SYN_BASE"] = "https://two.invalid/v1"
                sdk_calls.clear()
                with self.assertRaises(CredentialBindingError):
                    ep2.is_available()
                with self.assertRaises(CredentialBindingError):
                    judge2.compute(orig, cand, "brighten")
                self.assertEqual(sdk_calls, [])

            # (d) Hosted image editor runtime destination-origin drift (literal + foreign key)
            for key_spec, init_extra, rot_val, exp_init, exp_rot in (
                ("syn-ark-lit", {}, None, "Bearer syn-ark-lit", None),
                (
                    "env:SYN_FOR_ARK",
                    {"SYN_FOR_ARK": "syn-for-1"},
                    "syn-for-2",
                    "Bearer syn-for-1",
                    "Bearer syn-for-2",
                ),
            ):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    in_p = str(root / "in.png")
                    orig.save(in_p)
                    cfg_y = root / "hosted_origin.yaml"
                    cfg_y.write_text(
                        "max_edit_rounds: 1\n"
                        "restore_resolution: false\n"
                        "evaluator: {}\n"
                        "memory:\n"
                        "  preset: off\n"
                        "orchestration:\n"
                        "  use_cascade_cache: false\n"
                        "perceiver:\n"
                        "  provider: openai\n"
                        "  api_key: syn-oai-env\n"
                        "editor:\n"
                        "  catalog: null\n"
                        "  exec_editors:\n"
                        "    - name: studio\n"
                        "      model_type: ark_image\n"
                        "      op_strengths: [semantic_edit]\n"
                        "  exec_editor:\n"
                        "    enabled_editors: [studio]\n"
                        "    fallback_editor: studio\n"
                        "  studio_editor:\n"
                        f"    api_key: {key_spec!r}\n"
                        "    base_url: env:SYN_BASE\n"
                        "retouch:\n"
                        "  enable: true\n"
                        "  use_scene_recipes: false\n"
                        "  style: none\n"
                        "  holistic_gears: [standard]\n"
                        "  holistic_editors: [studio]\n",
                        encoding="utf-8",
                    )
                    http_calls = []

                    def _fake_ark(url, headers=None, **_kw):
                        http_calls.append((url, (headers or {}).get("Authorization", "")))
                        resp = mock.MagicMock(status_code=200)
                        resp.json.return_value = {"data": [{"b64_json": b64_png}]}
                        return resp

                    env = {
                        "SYN_BASE": "https://one.invalid/v1",
                        "OPENAI_API_KEY": "syn-oai-env",
                        "PHOTOAGENT_HOME": td,
                        **init_extra,
                    }
                    with (
                        mock.patch.dict(os.environ, env, clear=True),
                        mock.patch("requests.post", side_effect=_fake_ark),
                        mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    ):
                        svc = PhotoAgentService(config_path=str(cfg_y))
                        http_calls.clear()
                        svc.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "h1.png"),
                                gear="standard",
                            )
                        )
                        self.assertGreaterEqual(len(http_calls), 1)
                        self.assertTrue(
                            all(
                                u.startswith("https://one.invalid/v1/") and a == exp_init
                                for u, a in http_calls
                            )
                        )

                        # Same-origin foreign key rotation works
                        if rot_val is not None:
                            os.environ["SYN_FOR_ARK"] = rot_val
                            http_calls.clear()
                            svc.edit(
                                EditRequest(
                                    input_path=in_p,
                                    output_path=str(root / "h_rot.png"),
                                    gear="standard",
                                )
                            )
                            self.assertGreaterEqual(len(http_calls), 1)
                            self.assertTrue(
                                all(
                                    u.startswith("https://one.invalid/v1/") and a == exp_rot
                                    for u, a in http_calls
                                )
                            )

                        # Origin drift -> zero HTTP submissions to two.invalid
                        os.environ["SYN_BASE"] = "https://two.invalid/v1"
                        http_calls.clear()
                        svc.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "h2.png"),
                                gear="standard",
                            )
                        )
                        self.assertEqual(http_calls, [])

                        # Restore one.invalid -> resumes cleanly
                        os.environ["SYN_BASE"] = "https://one.invalid/v1"
                        http_calls.clear()
                        svc.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "h3.png"),
                                gear="standard",
                            )
                        )
                        expected_after = exp_rot or exp_init
                        self.assertGreaterEqual(len(http_calls), 1)
                        self.assertTrue(
                            all(
                                u.startswith("https://one.invalid/v1/") and a == expected_after
                                for u, a in http_calls
                            )
                        )

    def test_v12_mcts_borrowing_whitelist_custom_expansion_and_nested_catalog_parity(self):
        """Real MCTS search, generic/custom Python parity, and nested catalog precedence."""
        import base64
        import io

        from photoagent.agent import SimpleImageEditingAgent
        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import (
            apply_config_overrides,
            load_agent_config_file,
        )
        from photoagent.retouch import _build_adapters
        from photoagent.service import EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        src = Image.new("RGB", (48, 48), (30, 70, 120))
        out_img = Image.new("RGB", (48, 48), (45, 85, 135))
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(recorded):
            def _post(url, headers=None, json=None, **_kw):
                recorded.append((url, (headers or {}).get("Authorization", "")))
                resp = mock.MagicMock(status_code=200)
                if "ark.cn-beijing.volces.com" in url:
                    resp.json.return_value = {"data": [{"b64_json": b64_png}]}
                else:
                    resp.json.return_value = {
                        "output": {
                            "choices": [
                                {
                                    "message": {
                                        "content": [
                                            {"image": f"data:image/png;base64,{b64_png}"}
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                return resp

            return _post

        def _exec_http(cfg, editor_name, phase="exec"):
            posts = []
            with mock.patch("requests.post", side_effect=_fake_post(posts)):
                rt = build_editor_runtime_config(cfg["editor"], cfg, phase)
                hyb = HybridImageEditor(rt)
                ad = hyb.registry.get_adapter(editor_name)
                if ad is not None:
                    ad.edit(src, {"description": "brighten"})
                if phase == "exec":
                    fb = _build_adapters(
                        list(cfg["editor"].get("exec_editors") or []),
                        [editor_name],
                        allow_api=True,
                        root_config=cfg,
                    )
                    if editor_name in fb:
                        fb[editor_name].edit(src, {"description": "brighten"})
            return posts

        env = {
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "ARK_API_KEY": "syn-ark-env",
            "OPENAI_API_KEY": "syn-oai-env",
        }

        with mock.patch.dict(os.environ, env, clear=True):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                in_p = str(root / "in.png")
                src.save(in_p)

                # (a) Real MCTS search: borrowing after simple_editors: [] and simple_editors: null
                p_borrow = root / "p_mcts_borrow.yaml"
                p_borrow.write_text(
                    "use_mcts: true\n"
                    "max_edit_rounds: 1\n"
                    "evaluator: {}\n"
                    "topk_mcts: 1\n"
                    "topk_simulation: 1\n"
                    "search:\n"
                    "  n_simulations: 1\n"
                    "  max_depth: 1\n"
                    "  allowed_cost_tiers: [free, cheap, medium, expensive]\n"
                    "memory:\n"
                    "  preset: off\n"
                    "orchestration:\n"
                    "  use_cascade_cache: false\n"
                    "perceiver:\n"
                    "  provider: openai\n"
                    "  api_key: syn-oai-env\n"
                    "editor:\n"
                    "  catalog: null\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  simple_editors:\n"
                    "    - name: studio\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "  simple_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "    studio_editor:\n"
                    "      api_key: syn-ds-only\n",
                    encoding="utf-8",
                )
                ev_mcts = CombinedQualityEvaluator(
                    {
                        "use_clip": False,
                        "use_aesthetic": False,
                        "use_imagereward": False,
                        "use_brisque": False,
                        "ugc": {"enabled": False},
                        "pairwise": {"enable": False},
                        "realism": {"enable": False},
                        "preference": {"enable": False},
                        "style_consistency": {"enable": False},
                    }
                )
                ev_mcts.score = lambda im, **_k: {
                    "overall_score": 0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60,
                    "aesthetic_score": 0.60,
                    "quality_available": True,
                    "comparable_score": (
                        0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60
                    ),
                }
                for tag, ov_val in (("empty", []), ("null", None)):
                    c_b = root / f"c_borrow_{tag}.yaml"
                    yaml_val = "[]" if ov_val == [] else "null"
                    c_b.write_text(
                        f"extends: p_mcts_borrow.yaml\neditor:\n  simple_editors: {yaml_val}\n",
                        encoding="utf-8",
                    )
                    for mode, cfg_p, cfg_ov in (
                        ("yaml", str(c_b), None),
                        ("py", str(p_borrow), {"editor": {"simple_editors": ov_val}}),
                    ):
                        posts = []
                        with (
                            mock.patch.dict(
                                os.environ, {**env, "PHOTOAGENT_HOME": td}, clear=True
                            ),
                            mock.patch("requests.post", side_effect=_fake_post(posts)),
                            mock.patch(
                                "photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts
                            ),
                            mock.patch.object(
                                VLMInstructionGenerator,
                                "plan_atomic_steps",
                                return_value=[
                                    {
                                        "prompt": "gently brighten shadows",
                                        "description": "gently brighten shadows",
                                        "op_type": "semantic_edit",
                                        "metadata": {},
                                    }
                                ],
                            ),
                            mock.patch.object(
                                VLMInstructionGenerator,
                                "rank_actions",
                                lambda self_p, _im, acts, **_kw: list(acts),
                            ),
                        ):
                            ag = SimpleImageEditingAgent(
                                config_path=cfg_p, config_overrides=cfg_ov
                            )
                            ag.edit_image_with_instructions(
                                input_path=in_p,
                                output_path=str(root / f"mcts_{tag}_{mode}.png"),
                                max_steps=1,
                                user_prompt="gently brighten shadows",
                            )
                        self.assertGreaterEqual(len(posts), 2)
                        for url, auth in posts:
                            self.assertIn("ark.cn-beijing.volces.com", url)
                            self.assertEqual(auth, "Bearer syn-ark-env")

                # (b) MCTS execution whitelist transition & cross-phase deletion
                p_wl = root / "p_mcts_wl.yaml"
                p_wl.write_text(
                    "use_mcts: false\n"
                    "editor:\n"
                    "  catalog: null\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "    - name: second\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  simple_editors:\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "      api_config:\n"
                    "        api_key: env:ARK_API_KEY\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio, second]\n"
                    "    fallback_editor: studio\n"
                    "  simple_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "  studio_editor:\n"
                    "    api_key: syn-ds-lit\n"
                    "  second_editor:\n"
                    "    api_key: syn-ds-two\n",
                    encoding="utf-8",
                )
                c_wl = root / "c_mcts_wl.yaml"
                c_wl.write_text(
                    "extends: p_mcts_wl.yaml\n"
                    "use_mcts: true\n"
                    "editor:\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [second]\n"
                    "    fallback_editor: second\n",
                    encoding="utf-8",
                )
                c_del = root / "c_mcts_del.yaml"
                c_del.write_text(
                    "extends: p_mcts_wl.yaml\n"
                    "use_mcts: true\n"
                    "editor:\n"
                    "  exec_editors:\n"
                    "    - name: second\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [second]\n"
                    "    fallback_editor: second\n",
                    encoding="utf-8",
                )
                for cfg_obj in (
                    load_agent_config_file(str(c_wl)),
                    apply_config_overrides(
                        load_agent_config_file(str(p_wl)),
                        {
                            "use_mcts": True,
                            "editor": {
                                "exec_editor": {
                                    "enabled_editors": ["second"],
                                    "fallback_editor": "second",
                                }
                            },
                        },
                        config_path=str(p_wl),
                    ),
                    load_agent_config_file(str(c_del)),
                    apply_config_overrides(
                        load_agent_config_file(str(p_wl)),
                        {
                            "use_mcts": True,
                            "editor": {
                                "exec_editors": [
                                    {
                                        "name": "second",
                                        "model_type": "dashscope_image",
                                        "op_strengths": ["semantic_edit"],
                                    }
                                ],
                                "exec_editor": {
                                    "enabled_editors": ["second"],
                                    "fallback_editor": "second",
                                },
                            },
                        },
                        config_path=str(p_wl),
                    ),
                ):
                    sim_posts = _exec_http(cfg_obj, "studio", phase="simple")
                    self.assertEqual(len(sim_posts), 1)
                    self.assertIn("ark.cn-beijing.volces.com", sim_posts[0][0])
                    self.assertEqual(sim_posts[0][1], "Bearer syn-ark-env")
                    ex_posts = _exec_http(cfg_obj, "second", phase="exec")
                    self.assertEqual(len(ex_posts), 2)
                    for url, auth in ex_posts:
                        self.assertIn("dashscope.aliyuncs.com", url)
                        self.assertEqual(auth, "Bearer syn-ds-two")

                # (c) Generic editor.editors + custom_models collision (YAML, Python & Service)
                p_gc = root / "p_gen_custom.yaml"
                p_gc.write_text(
                    "max_edit_rounds: 1\n"
                    "memory:\n"
                    "  preset: off\n"
                    "orchestration:\n"
                    "  use_cascade_cache: false\n"
                    "perceiver:\n"
                    "  provider: openai\n"
                    "  api_key: syn-oai-env\n"
                    "editor:\n"
                    "  catalog: null\n"
                    "  editors:\n"
                    "    - name: custom_m1\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [custom_m1]\n"
                    "    fallback_editor: custom_m1\n"
                    "  custom_m1_editor:\n"
                    "    api_key: syn-ds-lit\n"
                    "retouch:\n"
                    "  enable: true\n"
                    "  use_scene_recipes: false\n"
                    "  style: none\n"
                    "  holistic_gears: [standard]\n"
                    "  holistic_editors: [custom_m1]\n",
                    encoding="utf-8",
                )
                c_gc = root / "c_gen_custom.yaml"
                c_gc.write_text(
                    "extends: p_gen_custom.yaml\n"
                    "editor:\n"
                    "  custom_models: [m1]\n"
                    "  custom_edit:\n"
                    "    provider: ark_image\n",
                    encoding="utf-8",
                )
                for cfg_obj in (
                    load_agent_config_file(str(c_gc)),
                    apply_config_overrides(
                        load_agent_config_file(str(p_gc)),
                        {
                            "editor": {
                                "custom_models": ["m1"],
                                "custom_edit": {"provider": "ark_image"},
                            }
                        },
                        config_path=str(p_gc),
                    ),
                ):
                    posts = _exec_http(cfg_obj, "custom_m1")
                    self.assertEqual(len(posts), 2)
                    for url, auth in posts:
                        self.assertIn("ark.cn-beijing.volces.com", url)
                        self.assertEqual(auth, "Bearer syn-ark-env")

                # (d) Python custom_models replacement, clearing, and exec_editors: null
                p_cr = root / "p_cust_repl.yaml"
                p_cr.write_text(
                    "max_edit_rounds: 1\n"
                    "evaluator: {}\n"
                    "memory:\n"
                    "  preset: off\n"
                    "orchestration:\n"
                    "  use_cascade_cache: false\n"
                    "perceiver:\n"
                    "  provider: openai\n"
                    "  api_key: syn-oai-env\n"
                    "editor:\n"
                    "  catalog: null\n"
                    "  exec_editors: []\n"
                    "  exec_editor:\n"
                    "    enabled_editors: []\n"
                    "  custom_models: [m1]\n"
                    "  custom_edit:\n"
                    "    provider: dashscope_image\n"
                    "  custom_m1_editor:\n"
                    "    api_key: syn-ds-lit\n"
                    "retouch:\n"
                    "  enable: true\n"
                    "  use_scene_recipes: false\n"
                    "  style: none\n"
                    "  holistic_gears: [standard]\n"
                    "  holistic_editors: [custom_m1]\n",
                    encoding="utf-8",
                )
                py_ark = apply_config_overrides(
                    load_agent_config_file(str(p_cr)),
                    {"editor": {"custom_edit": {"provider": "ark_image"}}},
                    config_path=str(p_cr),
                )
                self.assertEqual(
                    [(r["name"], r["model_type"]) for r in py_ark["editor"]["exec_editors"]],
                    [("custom_m1", "ark_image")],
                )
                for url, auth in _exec_http(py_ark, "custom_m1"):
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

                py_empty = apply_config_overrides(
                    load_agent_config_file(str(p_cr)),
                    {"editor": {"custom_models": []}},
                    config_path=str(p_cr),
                )
                self.assertEqual(py_empty["editor"]["exec_editors"], [])
                self.assertEqual(py_empty["editor"]["exec_editor"]["enabled_editors"], [])
                self.assertEqual(_exec_http(py_empty, "custom_m1"), [])

                # Complete service check for Python custom_models: [] -> 0 hosted submissions
                svc_posts = []
                with (
                    mock.patch.dict(os.environ, {**env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(svc_posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                    ),
                ):
                    svc = PhotoAgentService(
                        config_path=str(p_cr),
                        config_overrides={"editor": {"custom_models": []}},
                    )
                    svc.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "cust_cleared.png"),
                            gear="standard",
                        )
                    )
                self.assertEqual(svc_posts, [])

                py_m2 = apply_config_overrides(
                    load_agent_config_file(str(p_cr)),
                    {"editor": {"custom_models": ["m2"]}},
                    config_path=str(p_cr),
                )
                self.assertEqual(
                    [r["name"] for r in py_m2["editor"]["exec_editors"]], ["custom_m2"]
                )
                self.assertEqual(_exec_http(py_m2, "custom_m1"), [])

                # exec_editors: null + active custom_models (no catalog) must not raise TypeError
                py_null_cm = apply_config_overrides(
                    load_agent_config_file(str(p_cr)),
                    {"editor": {"exec_editors": None}},
                    config_path=str(p_cr),
                )
                self.assertEqual(
                    [r["name"] for r in py_null_cm["editor"]["exec_editors"]], ["custom_m1"]
                )

                # (e) Nested catalog runtime block replacement & equal-inline credential parity
                cat_n1 = root / "cat_n1.yaml"
                cat_n1.write_text(
                    "exec_editors:\n"
                    "  - name: studio\n"
                    "    model_type: dashscope_image\n"
                    "    op_strengths: [semantic_edit]\n"
                    "exec_editor:\n"
                    "  enabled_editors: [studio]\n"
                    "  fallback_editor: studio\n"
                    "  studio_editor:\n"
                    "    api_key: syn-old-ds\n",
                    encoding="utf-8",
                )
                p_nest_cat = root / "p_nest_cat.yaml"
                p_nest_cat.write_text("editor:\n  catalog: cat_n1.yaml\n", encoding="utf-8")
                nest_cases = [
                    (
                        "cat_n_ark.yaml",
                        "exec_editors:\n  - name: studio\n    model_type: ark_image\n"
                        "    op_strengths: [semantic_edit]\n"
                        "exec_editor:\n  enabled_editors: [studio]\n  fallback_editor: studio\n"
                        "  studio_editor:\n    api_key: syn-new-ark\n",
                        "ark.cn-beijing.volces.com",
                        "Bearer syn-new-ark",
                    ),
                    (
                        "cat_n_ds.yaml",
                        "exec_editors:\n  - name: studio\n    model_type: dashscope_image\n"
                        "    op_strengths: [semantic_edit]\n"
                        "exec_editor:\n  enabled_editors: [studio]\n  fallback_editor: studio\n"
                        "  studio_editor:\n    api_key: syn-new-ds\n",
                        "dashscope.aliyuncs.com",
                        "Bearer syn-new-ds",
                    ),
                    (
                        "cat_n_prof.yaml",
                        "exec_editors:\n  - name: studio\n    model_type: dashscope_image\n"
                        "    op_strengths: [semantic_edit]\n"
                        "    api_config:\n      api_key: syn-prof-ds\n"
                        "exec_editor:\n  enabled_editors: [studio]\n  fallback_editor: studio\n",
                        "dashscope.aliyuncs.com",
                        "Bearer syn-prof-ds",
                    ),
                ]
                for idx, (cname, cbody, host_sub, exp_auth) in enumerate(nest_cases):
                    cf = root / cname
                    cf.write_text(cbody, encoding="utf-8")
                    yc = root / f"c_nest_cat_{idx}.yaml"
                    yc.write_text(
                        f"extends: p_nest_cat.yaml\neditor:\n  catalog: {cname}\n",
                        encoding="utf-8",
                    )
                    for cfg_obj in (
                        load_agent_config_file(str(yc)),
                        apply_config_overrides(
                            load_agent_config_file(str(p_nest_cat)),
                            {"editor": {"catalog": str(cf)}},
                            config_path=str(p_nest_cat),
                        ),
                    ):
                        posts = _exec_http(cfg_obj, "studio")
                        self.assertEqual(len(posts), 2)
                        for url, auth in posts:
                            self.assertIn(host_sub, url)
                            self.assertEqual(auth, exp_auth)

                # Equal-inline credential preserved on same-model catalog replacement (YAML == Py)
                cat_eq1 = root / "cat_eq1.yaml"
                cat_eq1.write_text(
                    "exec_editors:\n"
                    "  - name: studio\n"
                    "    model_type: dashscope_image\n"
                    "    op_strengths: [semantic_edit]\n"
                    "exec_editor:\n"
                    "  enabled_editors: [studio]\n"
                    "  fallback_editor: studio\n"
                    "studio_editor:\n"
                    "  api_key: syn-old-ds\n",
                    encoding="utf-8",
                )
                p_eq_inline = root / "p_eq_inline.yaml"
                p_eq_inline.write_text(
                    "editor:\n"
                    "  catalog: cat_eq1.yaml\n"
                    "  studio_editor:\n"
                    "    api_key: syn-old-ds\n",
                    encoding="utf-8",
                )
                cat_eq2 = root / "cat_eq2.yaml"
                cat_eq2.write_text(
                    "exec_editors:\n"
                    "  - name: studio\n"
                    "    model_type: dashscope_image\n"
                    "    op_strengths: [semantic_edit]\n"
                    "exec_editor:\n"
                    "  enabled_editors: [studio]\n"
                    "  fallback_editor: studio\n"
                    "studio_editor:\n"
                    "  api_key: syn-cat2-ds\n",
                    encoding="utf-8",
                )
                c_eq_inline = root / "c_eq_inline.yaml"
                c_eq_inline.write_text(
                    "extends: p_eq_inline.yaml\neditor:\n  catalog: cat_eq2.yaml\n",
                    encoding="utf-8",
                )
                for cfg_obj in (
                    load_agent_config_file(str(c_eq_inline)),
                    apply_config_overrides(
                        load_agent_config_file(str(p_eq_inline)),
                        {"editor": {"catalog": str(cat_eq2)}},
                        config_path=str(p_eq_inline),
                    ),
                ):
                    for url, auth in _exec_http(cfg_obj, "studio"):
                        self.assertIn("dashscope.aliyuncs.com", url)
                        self.assertEqual(auth, "Bearer syn-old-ds")

    def test_v13_external_catalog_mcts_generic_custom_aliases_and_request_overrides(self):
        """External-catalog MCTS/generic collisions, custom aliases, request overrides & origins."""
        import base64
        import io

        from photoagent.agent import SimpleImageEditingAgent
        from photoagent.agent_components import build_editor_runtime_config
        from photoagent.config_loader import apply_config_overrides, load_agent_config_file
        from photoagent.providers import CredentialBindingError, VLMClient
        from photoagent.service import BatchRequest, EditRequest, PhotoAgentService
        from photoagent.sub_agents.editor_registry import EditorRegistry
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.hybrid_editor import HybridImageEditor
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        src = Image.new("RGB", (48, 48), (35, 75, 115))
        cand = Image.new("RGB", (48, 48), (50, 90, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(log):
            def _post(url, headers=None, **_kw):
                log.append((url, (headers or {}).get("Authorization", "")))
                r = mock.MagicMock(status_code=200)
                if "dashscope" in url:
                    r.json.return_value = {
                        "output": {
                            "choices": [
                                {
                                    "message": {
                                        "content": [
                                            {"image": f"data:image/png;base64,{b64_png}"}
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                else:
                    r.json.return_value = {"data": [{"b64_json": b64_png}]}
                return r

            return _post

        def _fake_get(*_a, **_kw):
            r = mock.MagicMock(status_code=200)
            r.content = base64.b64decode(b64_png)
            return r

        class _FakeOpenAI:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.chat = self
                self.completions = self

            def create(self, **_kw):
                oai_calls.append((self._api_key, self._base_url))
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content='{"steps": []}'),
                            finish_reason="stop",
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        oai_calls = []
        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI

        ev = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev.score = lambda im, **_k: {
            "overall_score": 0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60,
            "aesthetic_score": 0.60,
            "quality_available": True,
            "comparable_score": (
                0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60
            ),
        }

        base_env = {
            "OPENAI_API_KEY": "syn-oai-env",
            "ARK_API_KEY": "syn-ark-env",
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "GEMINI_API_KEY": "syn-gem-env",
            "OLD": "old-key",
            "NEW": "new-key",
        }

        def _exec_http(cfg_obj, name, phase="exec", env_extra=None):
            posts = []
            rt_cfg = build_editor_runtime_config(cfg_obj["editor"], cfg_obj, phase)
            e = {**base_env, **(env_extra or {})}
            with (
                mock.patch.dict(os.environ, e, clear=True),
                mock.patch("requests.post", side_effect=_fake_post(posts)),
                mock.patch("requests.get", side_effect=_fake_get),
            ):
                ed = HybridImageEditor(rt_cfg)
                ad = ed.registry.get_adapter(name)
                if ad is not None:
                    ad.edit(
                        src, {"prompt": "gently brighten shadows", "op_type": "semantic_edit"}
                    )
            return posts

        with (
            mock.patch.dict("sys.modules", {"openai": fake_oai}),
            tempfile.TemporaryDirectory() as td,
        ):
            root = Path(td)
            in_p = str(root / "in.png")
            src.save(in_p)

            # (a) External-catalog MCTS borrowing: simple_editors: [] drops DashScope cred
            cat_b = root / "cat_mcts_borrow.yaml"
            cat_b.write_text(
                "exec_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "simple_editors:\n"
                "  - name: studio\n"
                "    model_type: dashscope_image\n"
                "    op_strengths: [semantic_edit]\n"
                "simple_editor:\n"
                "  enabled_editors: [studio]\n"
                "  fallback_editor: studio\n"
                "  studio_editor:\n"
                "    api_key: syn-ds-only\n",
                encoding="utf-8",
            )
            p_cb = root / "p_cat_borrow.yaml"
            p_cb.write_text(
                "use_mcts: true\n"
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "topk_mcts: 1\n"
                "topk_simulation: 1\n"
                "search:\n"
                "  n_simulations: 1\n"
                "  max_depth: 1\n"
                "  allowed_cost_tiers: [free, cheap, medium, expensive]\n"
                "memory:\n"
                "  preset: off\n"
                "orchestration:\n"
                "  use_cascade_cache: false\n"
                "perceiver:\n"
                "  provider: openai\n"
                "  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: cat_mcts_borrow.yaml\n",
                encoding="utf-8",
            )
            c_cb_empty = root / "c_cat_borrow_empty.yaml"
            c_cb_empty.write_text(
                "extends: p_cat_borrow.yaml\neditor:\n  simple_editors: []\n",
                encoding="utf-8",
            )
            c_cb_null = root / "c_cat_borrow_null.yaml"
            c_cb_null.write_text(
                "extends: p_cat_borrow.yaml\neditor:\n  simple_editors: null\n",
                encoding="utf-8",
            )
            for mode, cfg_p, cfg_ov in (
                ("yaml", str(c_cb_empty), None),
                ("py", str(p_cb), {"editor": {"simple_editors": []}}),
            ):
                posts = []
                with (
                    mock.patch.dict(
                        os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True
                    ),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("requests.get", side_effect=_fake_get),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    mock.patch.object(
                        VLMInstructionGenerator,
                        "plan_atomic_steps",
                        return_value=[
                            {
                                "prompt": "gently brighten shadows",
                                "description": "gently brighten shadows",
                                "op_type": "semantic_edit",
                                "metadata": {},
                            }
                        ],
                    ),
                    mock.patch.object(
                        VLMInstructionGenerator,
                        "rank_actions",
                        lambda _s, _im, acts, **_kw: list(acts),
                    ),
                ):
                    ag = SimpleImageEditingAgent(config_path=cfg_p, config_overrides=cfg_ov)
                    ag.edit_image_with_instructions(
                        input_path=in_p,
                        output_path=str(root / f"ext_borrow_{mode}.png"),
                        max_steps=1,
                        user_prompt="gently brighten shadows",
                    )
                self.assertGreaterEqual(len(posts), 2)
                for url, auth in posts:
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

            # simple_editors: null inherits catalog simple_editors (DashScope + syn-ds-only)
            for cfg_obj in (
                load_agent_config_file(str(c_cb_null)),
                apply_config_overrides(
                    load_agent_config_file(str(p_cb)),
                    {"editor": {"simple_editors": None}},
                    config_path=str(p_cb),
                ),
            ):
                sim_posts = _exec_http(cfg_obj, "studio", phase="simple")
                self.assertEqual(len(sim_posts), 1)
                self.assertIn("dashscope.aliyuncs.com", sim_posts[0][0])
                self.assertEqual(sim_posts[0][1], "Bearer syn-ds-only")

            # (b) External-catalog cross-phase deletion strips flat DashScope literal
            cat_del = root / "cat_xdel.yaml"
            cat_del.write_text(
                "exec_editors:\n"
                "  - name: studio\n"
                "    model_type: dashscope_image\n"
                "    op_strengths: [semantic_edit]\n"
                "  - name: second\n"
                "    model_type: dashscope_image\n"
                "    op_strengths: [semantic_edit]\n"
                "simple_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "exec_editor:\n"
                "  enabled_editors: [studio, second]\n"
                "simple_editor:\n"
                "  enabled_editors: [studio]\n"
                "studio_editor:\n"
                "  api_key: ds-lit\n",
                encoding="utf-8",
            )
            p_xdel = root / "p_xdel.yaml"
            p_xdel.write_text(
                "use_mcts: true\neditor:\n  catalog: cat_xdel.yaml\n",
                encoding="utf-8",
            )
            c_xdel = root / "c_xdel.yaml"
            c_xdel.write_text(
                "extends: p_xdel.yaml\n"
                "editor:\n"
                "  exec_editors:\n"
                "    - name: second\n"
                "      model_type: dashscope_image\n"
                "      op_strengths: [semantic_edit]\n"
                "  exec_editor:\n"
                "    enabled_editors: [second]\n",
                encoding="utf-8",
            )
            for cfg_obj in (
                load_agent_config_file(str(c_xdel)),
                apply_config_overrides(
                    load_agent_config_file(str(p_xdel)),
                    {
                        "editor": {
                            "exec_editors": [
                                {
                                    "name": "second",
                                    "model_type": "dashscope_image",
                                    "op_strengths": ["semantic_edit"],
                                }
                            ],
                            "exec_editor": {"enabled_editors": ["second"]},
                        }
                    },
                    config_path=str(p_xdel),
                ),
            ):
                sim_posts = _exec_http(cfg_obj, "studio", phase="simple")
                self.assertEqual(len(sim_posts), 1)
                self.assertIn("ark.cn-beijing.volces.com", sim_posts[0][0])
                self.assertEqual(sim_posts[0][1], "Bearer syn-ark-env")

            # (c) External-catalog generic editors + custom_models collision (YAML, Py & Service)
            cat_gc = root / "cat_gen_custom.yaml"
            cat_gc.write_text(
                "editors:\n"
                "  - name: custom_m1\n"
                "    model_type: dashscope_image\n"
                "    op_strengths: [semantic_edit]\n"
                "custom_m1_editor:\n"
                "  api_key: ds-lit\n",
                encoding="utf-8",
            )
            p_cat_gc = root / "p_cat_gc.yaml"
            p_cat_gc.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n"
                "  preset: off\n"
                "orchestration:\n"
                "  use_cascade_cache: false\n"
                "perceiver:\n"
                "  provider: openai\n"
                "  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: cat_gen_custom.yaml\n"
                "  editors:\n"
                "    - name: custom_m1\n"
                "      model_type: dashscope_image\n"
                "      op_strengths: [semantic_edit]\n"
                "retouch:\n"
                "  enable: true\n"
                "  use_scene_recipes: false\n"
                "  style: none\n"
                "  holistic_gears: [standard]\n"
                "  holistic_editors: [custom_m1]\n",
                encoding="utf-8",
            )
            c_cat_gc = root / "c_cat_gc.yaml"
            c_cat_gc.write_text(
                "extends: p_cat_gc.yaml\n"
                "editor:\n"
                "  custom_models: [m1]\n"
                "  custom_edit:\n"
                "    provider: ark_image\n",
                encoding="utf-8",
            )
            for mode, cfg_p, cfg_ov in (
                ("yaml", str(c_cat_gc), None),
                (
                    "py",
                    str(p_cat_gc),
                    {"editor": {"custom_models": ["m1"], "custom_edit": {"provider": "ark_image"}}},
                ),
            ):
                svc_posts = []
                with (
                    mock.patch.dict(
                        os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True
                    ),
                    mock.patch("requests.post", side_effect=_fake_post(svc_posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                    ),
                ):
                    svc = PhotoAgentService(config_path=cfg_p, config_overrides=cfg_ov)
                    svc.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"cat_gc_{mode}.png"),
                            gear="standard",
                        )
                    )
                self.assertGreaterEqual(len(svc_posts), 1)
                for url, auth in svc_posts:
                    self.assertIn("ark.cn-beijing.volces.com", url)
                    self.assertEqual(auth, "Bearer syn-ark-env")

            # (d) Custom-model alias deduplication (api_base / api_key_env never reuse retired)
            p_ret = root / "p_retired.yaml"
            p_ret.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n"
                "  preset: off\n"
                "orchestration:\n"
                "  use_cascade_cache: false\n"
                "perceiver:\n"
                "  provider: openai\n"
                "  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: retired\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        model: m1\n"
                "        api_base: https://old.invalid/v1\n"
                "        api_key_env: OLD\n"
                "  exec_editor:\n"
                "    enabled_editors: []\n"
                "retouch:\n"
                "  enable: true\n"
                "  use_scene_recipes: false\n"
                "  style: none\n"
                "  holistic_gears: [standard]\n"
                "  holistic_editors: [custom_m1, retired]\n",
                encoding="utf-8",
            )
            c_ret = root / "c_retired.yaml"
            c_ret.write_text(
                "extends: p_retired.yaml\n"
                "editor:\n"
                "  custom_models: [m1]\n"
                "  custom_edit:\n"
                "    provider: ark_image\n"
                "    api_base: https://new.invalid/v1\n"
                "    api_key_env: NEW\n",
                encoding="utf-8",
            )
            ret_ov = {
                "editor": {
                    "custom_models": ["m1"],
                    "custom_edit": {
                        "provider": "ark_image",
                        "api_base": "https://new.invalid/v1",
                        "api_key_env": "NEW",
                    },
                }
            }
            for mode, cfg_p, cfg_ov in (("yaml", str(c_ret), None), ("py", str(p_ret), ret_ov)):
                posts = []
                with (
                    mock.patch.dict(
                        os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True
                    ),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                    ),
                ):
                    svc = PhotoAgentService(config_path=cfg_p, config_overrides=cfg_ov)
                    ag = svc._get_agent()
                    self.assertEqual(
                        ag.config["editor"]["exec_editor"]["enabled_editors"], ["custom_m1"]
                    )
                    svc.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"ret_{mode}.png"),
                            gear="standard",
                        )
                    )
                self.assertGreaterEqual(len(posts), 1)
                for url, auth in posts:
                    self.assertTrue(url.startswith("https://new.invalid/v1/"))
                    self.assertEqual(auth, "Bearer new-key")

            # (e) Request-level config_overrides & config_path enforced (and rejected for ext agent)
            p_req = root / "p_req.yaml"
            p_req.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n"
                "  preset: off\n"
                "orchestration:\n"
                "  use_cascade_cache: false\n"
                "perceiver:\n"
                "  provider: openai\n"
                "  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: studio\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "  exec_editor:\n"
                "    enabled_editors: [studio]\n"
                "    fallback_editor: studio\n"
                "retouch:\n"
                "  enable: true\n"
                "  use_scene_recipes: false\n"
                "  style: none\n"
                "  holistic_gears: [standard]\n"
                "  holistic_editors: [studio]\n",
                encoding="utf-8",
            )
            p_req_off = root / "p_req_off.yaml"
            p_req_off.write_text(
                "extends: p_req.yaml\nrouting:\n  allow_api: false\n",
                encoding="utf-8",
            )
            with (
                mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                mock.patch.object(VLMInstructionGenerator, "plan_atomic_steps", return_value=[]),
            ):
                svc_req = PhotoAgentService(config_path=str(p_req))
                # First: request-level allow_api=False -> 0 hosted calls
                for req_kwargs in (
                    {"config_overrides": {"routing": {"allow_api": False}}},
                    {"config_overrides": {"editor": {"exec_editors": []}}},
                    {"config_path": str(p_req_off)},
                ):
                    posts = []
                    with mock.patch("requests.post", side_effect=_fake_post(posts)):
                        svc_req.edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / "req_blocked.png"),
                                gear="standard",
                                **req_kwargs,
                            )
                        )
                    self.assertEqual(posts, [])

                # Batch-level config_overrides also enforces offline restriction
                b_in = root / "batch_in"
                b_out = root / "batch_out"
                b_in.mkdir()
                src.save(b_in / "img1.png")
                posts = []
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    svc_req.batch(
                        BatchRequest(
                            input_dir=str(b_in),
                            output_dir=str(b_out),
                            instruction="brighten",
                            gear="standard",
                            config_overrides={"routing": {"allow_api": False}},
                        )
                    )
                self.assertEqual(posts, [])

                # Parent service remains unaffected for subsequent unrestricted request
                posts = []
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    svc_req.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "req_allowed.png"),
                            gear="standard",
                        )
                    )
                self.assertGreaterEqual(len(posts), 1)

                # External agent explicitly rejects request-level config overrides
                with self.assertRaises(ValueError):
                    PhotoAgentService(agent=mock.MagicMock()).edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "ext_ag.png"),
                            config_overrides={"routing": {"allow_api": False}},
                        )
                    )

            # (f) PHOTOAGENT_CONFIG anchors relative Python catalog overrides
            ext_dir = root / "ext_cfg_root"
            (ext_dir / "config").mkdir(parents=True)
            (ext_dir / "config" / "editors_catalog.yaml").write_text(
                "exec_editors: []\n", encoding="utf-8"
            )
            ext_base = ext_dir / "base.yaml"
            ext_base.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n"
                "  preset: off\n"
                "orchestration:\n"
                "  use_cascade_cache: false\n"
                "perceiver:\n"
                "  provider: openai\n"
                "  api_key: syn-oai-env\n"
                "editor:\n"
                "  exec_editor:\n"
                "    enabled_editors: [nano_banana]\n"
                "    fallback_editor: nano_banana\n"
                "retouch:\n"
                "  enable: true\n"
                "  use_scene_recipes: false\n"
                "  style: none\n"
                "  holistic_gears: [standard]\n"
                "  holistic_editors: [nano_banana]\n",
                encoding="utf-8",
            )
            cat_ov = {"editor": {"catalog": "config/editors_catalog.yaml"}}
            for cfg_arg in (str(ext_base), None):
                posts = []
                with (
                    mock.patch.dict(
                        os.environ,
                        {**base_env, "PHOTOAGENT_CONFIG": str(ext_base), "PHOTOAGENT_HOME": td},
                        clear=True,
                    ),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                    ),
                ):
                    svc = PhotoAgentService(config_path=cfg_arg, config_overrides=cat_ov)
                    ag = svc._get_agent()
                    self.assertEqual(ag.editor.registry.list_all(), [])
                    svc.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "env_anchor.png"),
                            gear="standard",
                        )
                    )
                self.assertEqual(posts, [])

            # (g) Direct EditorRegistry.from_config(), canonical-key origin drift, & .copy()
            with mock.patch.dict(
                os.environ,
                {"SYN_BASE": "https://one.invalid/v1", "ARK_API_KEY": "ark-env-1"},
                clear=True,
            ):
                reg = EditorRegistry.from_config(
                    [
                        {
                            "name": "direct_lit",
                            "model_type": "ark_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {"api_key": "lit-k", "base_url": "env:SYN_BASE"},
                        },
                        {
                            "name": "direct_canon",
                            "model_type": "ark_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {
                                "api_key": "env:ARK_API_KEY",
                                "base_url": "env:SYN_BASE",
                            },
                        },
                    ]
                )
                # Drift BEFORE first adapter lookup -> blocked immediately
                os.environ["SYN_BASE"] = "https://two.invalid/v1"
                self.assertIsNone(reg.get_adapter("direct_lit"))
                self.assertIsNone(reg.get_adapter("direct_canon"))
                self.assertFalse(reg.is_profile_likely_available(reg.get_profile("direct_lit")))
                self.assertFalse(reg.is_profile_likely_available(reg.get_profile("direct_canon")))
                # Restore + rotate canonical key -> succeeds cleanly
                os.environ["SYN_BASE"] = "https://one.invalid/v1"
                os.environ["ARK_API_KEY"] = "ark-env-2"
                ad_c = reg.get_adapter("direct_canon")
                self.assertIsNotNone(ad_c)
                posts = []
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    ad_c.edit(src, {"prompt": "brighten", "op_type": "semantic_edit"})
                self.assertEqual(len(posts), 1)
                self.assertTrue(posts[0][0].startswith("https://one.invalid/v1/"))
                self.assertEqual(posts[0][1], "Bearer ark-env-2")

            # VLMClient explicit canonical key also blocks cross-origin drift
            with mock.patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "sk-oai-1", "SYN_BASE": "https://one.invalid/v1"},
                clear=True,
            ):
                cli = VLMClient(
                    {
                        "provider": "openai",
                        "api_key": "env:OPENAI_API_KEY",
                        "base_url": "env:SYN_BASE",
                    }
                )
                os.environ["OPENAI_API_KEY"] = "sk-oai-2"
                oai_calls.clear()
                cli.chat("hi")
                self.assertEqual(oai_calls, [("sk-oai-2", "https://one.invalid/v1")])
                os.environ["SYN_BASE"] = "https://two.invalid/v1"
                oai_calls.clear()
                with self.assertRaises(CredentialBindingError):
                    cli.chat("hi")
                self.assertEqual(oai_calls, [])

            # _MaterializedConfig.copy() preserves replay metadata for clearing custom_models
            loaded_c = load_agent_config_file(str(c_ret))
            copied_c = loaded_c.copy()
            cleared_c = apply_config_overrides(copied_c, {"editor": {"custom_models": []}})
            self.assertEqual(cleared_c["editor"]["exec_editor"]["enabled_editors"], [])
            self.assertEqual(
                [r["name"] for r in cleared_c["editor"]["exec_editors"]],
                ["retired"],
            )

    def test_v14_catalog_sanitized_dedup_ephemeral_bindings_and_path_normalization(self):
        """v14 counterexamples: sanitized dedup, blank/dup/model, ephemeral bindings & paths."""
        import base64
        import io

        from photoagent.providers import CredentialBindingError
        from photoagent.service import BatchRequest, EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        src = Image.new("RGB", (48, 48), (35, 75, 115))
        cand = Image.new("RGB", (48, 48), (50, 90, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(log):
            def _post(url, headers=None, json=None, **_kw):
                log.append(
                    (
                        url,
                        (headers or {}).get("Authorization", ""),
                        (json or {}).get("model") if isinstance(json, dict) else None,
                    )
                )
                r = mock.MagicMock(status_code=200)
                r.json.return_value = {"data": [{"b64_json": b64_png}]}
                return r

            return _post

        sdk_calls = []

        class _FakeOpenAI:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                sdk_calls.append((self._api_key, self._base_url))
                txt = (
                    '{"scene": "other", "style": "none"}'
                    if kwargs.get("max_tokens") == 80
                    or kwargs.get("max_completion_tokens") == 80
                    else '{"steps": []}'
                )
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content=txt), finish_reason="stop"
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI

        ev = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev.score = lambda im, **_k: {
            "overall_score": 0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60,
            "aesthetic_score": 0.60,
            "quality_available": True,
            "comparable_score": (
                0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60
            ),
        }

        base_env = {
            "OPENAI_API_KEY": "syn-oai-env",
            "ARK_API_KEY": "syn-ark-env",
            "GEMINI_API_KEY": "syn-gem-env",
            "OLD": "old-key",
            "NEW": "new-key",
        }

        with (
            mock.patch.dict("sys.modules", {"openai": fake_oai}),
            tempfile.TemporaryDirectory() as td,
        ):
            root = Path(td)
            in_p = str(root / "in.png")
            src.save(in_p)

            # (a) Catalog sanitization before custom-model dedup (flat + phase-nested)
            for tag, rt_yaml in (
                (
                    "flat",
                    "exec_editor:\n  enabled_editors: []\n"
                    "retired_editor:\n  api_base: https://new.invalid/v1\n  api_key_env: NEW\n",
                ),
                (
                    "nested",
                    "exec_editor:\n  enabled_editors: []\n  retired_editor:\n"
                    "    api_base: https://new.invalid/v1\n    api_key_env: NEW\n",
                ),
            ):
                cat_f = root / f"cat_sdedup_{tag}.yaml"
                cat_f.write_text(
                    "exec_editors:\n"
                    "  - name: retired\n"
                    "    model_type: ark_image\n"
                    "    api_config: {model: m1}\n" + rt_yaml,
                    encoding="utf-8",
                )
                p_f = root / f"p_sdedup_{tag}.yaml"
                p_f.write_text(
                    "max_edit_rounds: 1\n"
                    "evaluator: {}\n"
                    "memory:\n  preset: off\n"
                    "orchestration:\n  use_cascade_cache: false\n"
                    "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                    "editor:\n"
                    f"  catalog: {cat_f.name}\n"
                    "  exec_editors:\n"
                    "    - name: retired\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "      api_config:\n"
                    "        model: m1\n"
                    "        api_base: https://old.invalid/v1\n"
                    "        api_key_env: OLD\n"
                    "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                    "  holistic_gears: [standard]\n  holistic_editors: [retired, custom_m1]\n",
                    encoding="utf-8",
                )
                c_f = root / f"c_sdedup_{tag}.yaml"
                c_f.write_text(
                    f"extends: {p_f.name}\n"
                    "editor:\n  custom_models: [m1]\n  custom_edit:\n"
                    "    provider: ark_image\n    api_base: https://new.invalid/v1\n"
                    "    api_key_env: NEW\n",
                    encoding="utf-8",
                )
                ov_cm = {
                    "editor": {
                        "custom_models": ["m1"],
                        "custom_edit": {
                            "provider": "ark_image",
                            "api_base": "https://new.invalid/v1",
                            "api_key_env": "NEW",
                        },
                    }
                }
                for mode, sp, sov, rov in (
                    ("yaml", str(c_f), None, None),
                    ("py", str(p_f), ov_cm, None),
                    ("req", str(p_f), None, ov_cm),
                ):
                    posts = []
                    with (
                        mock.patch.dict(
                            os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True
                        ),
                        mock.patch("requests.post", side_effect=_fake_post(posts)),
                        mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                        mock.patch.object(
                            VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                        ),
                    ):
                        PhotoAgentService(config_path=sp, config_overrides=sov).edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / f"sdedup_{tag}_{mode}.png"),
                                gear="standard",
                                config_overrides=rov,
                            )
                        )
                    self.assertGreaterEqual(len(posts), 1)
                    for url, auth, model_id in posts:
                        self.assertTrue(url.startswith("https://new.invalid/v1/"))
                        self.assertEqual(auth, "Bearer new-key")
                        self.assertEqual(model_id, "m1")

            # (b) Explicit blank aliases, duplicate profile names, and runtime model override
            p_edge = root / "p_dedup_edges.yaml"
            p_edge.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: retired\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        model: m1\n"
                "        api_base: https://new.invalid/v1\n"
                "        api_key_env: NEW\n"
                "  exec_editor:\n"
                "    enabled_editors: []\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [retired, custom_m1]\n",
                encoding="utf-8",
            )
            for blank_extra in ({"api_key": ""}, {"base_url": ""}):
                posts = []
                with (
                    mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                    ),
                ):
                    PhotoAgentService(
                        config_path=str(p_edge),
                        config_overrides={
                            "editor": {
                                "custom_models": ["m1"],
                                "custom_edit": {
                                    "provider": "ark_image",
                                    "api_base": "https://new.invalid/v1",
                                    "api_key_env": "NEW",
                                    **blank_extra,
                                },
                            }
                        },
                    ).edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "blank_alias.png"),
                            gear="standard",
                        )
                    )
                self.assertEqual(posts, [])

            # Duplicate enabled profile names: last-row-wins -> never reuse shadowed row
            p_dup = root / "p_dup_names.yaml"
            p_dup.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: retired\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        model: m1\n"
                "        api_base: https://new.invalid/v1\n"
                "        api_key_env: NEW\n"
                "    - name: retired\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        model: m1\n"
                "        api_base: https://old.invalid/v1\n"
                "        api_key_env: OLD\n"
                "  exec_editor:\n"
                "    enabled_editors: []\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [retired, custom_m1]\n",
                encoding="utf-8",
            )
            posts = []
            with (
                mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                mock.patch("requests.post", side_effect=_fake_post(posts)),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                mock.patch.object(VLMInstructionGenerator, "plan_atomic_steps", return_value=[]),
            ):
                PhotoAgentService(
                    config_path=str(p_dup),
                    config_overrides={
                        "editor": {
                            "custom_models": ["m1"],
                            "custom_edit": {
                                "provider": "ark_image",
                                "api_base": "https://new.invalid/v1",
                                "api_key_env": "NEW",
                            },
                        }
                    },
                ).edit(
                    EditRequest(
                        input_path=in_p, output_path=str(root / "dup_out.png"), gear="standard"
                    )
                )
            self.assertGreaterEqual(len(posts), 1)
            for url, auth, model_id in posts:
                self.assertTrue(url.startswith("https://new.invalid/v1/"))
                self.assertEqual(auth, "Bearer new-key")
                self.assertEqual(model_id, "m1")

            # Runtime model override in retired_editor prevents reusing retired for model m1
            p_rmod = root / "p_rt_model.yaml"
            p_rmod.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: retired\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        model: m1\n"
                "        api_base: https://new.invalid/v1\n"
                "        api_key_env: NEW\n"
                "  retired_editor:\n"
                "    model: retired-model\n"
                "  exec_editor:\n"
                "    enabled_editors: []\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [retired, custom_m1]\n",
                encoding="utf-8",
            )
            posts = []
            with (
                mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                mock.patch("requests.post", side_effect=_fake_post(posts)),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                mock.patch.object(VLMInstructionGenerator, "plan_atomic_steps", return_value=[]),
            ):
                PhotoAgentService(
                    config_path=str(p_rmod),
                    config_overrides={
                        "editor": {
                            "custom_models": ["m1"],
                            "custom_edit": {
                                "provider": "ark_image",
                                "api_base": "https://new.invalid/v1",
                                "api_key_env": "NEW",
                            },
                        }
                    },
                ).edit(
                    EditRequest(
                        input_path=in_p, output_path=str(root / "rmod_out.png"), gear="standard"
                    )
                )
            self.assertGreaterEqual(len(posts), 1)
            for url, auth, model_id in posts:
                self.assertTrue(url.startswith("https://new.invalid/v1/"))
                self.assertEqual(model_id, "m1")

            # (c) Inherited origin bindings survive unrelated request/batch overrides (Hosted+VLM)
            p_ephem = root / "p_ephem.yaml"
            p_ephem.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n"
                "  provider: openai\n"
                "  api_key: env:OPENAI_API_KEY\n"
                "  base_url: env:SYN_VLM_BASE\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: studio\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        api_key: env:ARK_API_KEY\n"
                "        base_url: env:SYN_ARK_BASE\n"
                "  exec_editor:\n"
                "    enabled_editors: [studio]\n"
                "    fallback_editor: studio\n"
                "retouch:\n  enable: true\n  use_scene_recipes: true\n  style: auto\n"
                "  holistic_gears: [standard]\n  holistic_editors: [studio]\n",
                encoding="utf-8",
            )
            ephem_env = {
                **base_env,
                "SYN_VLM_BASE": "https://vlm-one.invalid/v1",
                "SYN_ARK_BASE": "https://ark-one.invalid/v1",
                "PHOTOAGENT_HOME": td,
            }
            with (
                mock.patch.dict(os.environ, ephem_env, clear=True),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
            ):
                svc_e = PhotoAgentService(config_path=str(p_ephem))
                posts = []
                sdk_calls.clear()
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    svc_e.edit(
                        EditRequest(
                            input_path=in_p, output_path=str(root / "e1.png"), gear="standard"
                        )
                    )
                self.assertGreaterEqual(len(posts), 1)
                self.assertTrue(
                    all(u.startswith("https://ark-one.invalid/v1/") for u, _, _ in posts)
                )
                self.assertTrue(all(b == "https://vlm-one.invalid/v1" for _, b in sdk_calls))

                # Drift Ark origin only -> unrelated EditRequest & BatchRequest overrides blocked
                os.environ["SYN_ARK_BASE"] = "https://ark-two.invalid/v1"
                posts = []
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    svc_e.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "e2.png"),
                            gear="standard",
                            config_overrides={"max_edit_rounds": 2},
                        )
                    )
                self.assertEqual(posts, [])

                b_in = root / "eb_in"
                b_out = root / "eb_out"
                b_in.mkdir()
                src.save(b_in / "i.png")
                posts = []
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    svc_e.batch(
                        BatchRequest(
                            input_dir=str(b_in),
                            output_dir=str(b_out),
                            instruction="brighten",
                            gear="standard",
                            config_overrides={"max_edit_rounds": 2},
                        )
                    )
                self.assertEqual(posts, [])

                # Drift VLM origin -> unrelated request override raises CredentialBindingError
                os.environ["SYN_ARK_BASE"] = "https://ark-one.invalid/v1"
                os.environ["SYN_VLM_BASE"] = "https://vlm-two.invalid/v1"
                sdk_calls.clear()
                posts = []
                with (
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    self.assertRaises(CredentialBindingError),
                ):
                    svc_e.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "e3.png"),
                            gear="standard",
                            config_overrides={"max_edit_rounds": 2},
                        )
                    )
                self.assertEqual(sdk_calls, [])
                self.assertEqual(posts, [])

                # Restore both origins -> unrelated override request succeeds at original origins
                os.environ["SYN_VLM_BASE"] = "https://vlm-one.invalid/v1"
                sdk_calls.clear()
                posts = []
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    svc_e.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "e4.png"),
                            gear="standard",
                            config_overrides={"max_edit_rounds": 2},
                        )
                    )
                self.assertGreaterEqual(len(posts), 1)
                self.assertTrue(
                    all(u.startswith("https://ark-one.invalid/v1/") for u, _, _ in posts)
                )
                self.assertTrue(all(b == "https://vlm-one.invalid/v1" for _, b in sdk_calls))

            # (d) Mutable constructor overrides & equivalent /./ paths preserve restrictions
            p_mut = root / "p_mut.yaml"
            p_mut.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: studio\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "  exec_editor:\n"
                "    enabled_editors: [studio]\n"
                "    fallback_editor: studio\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [studio]\n",
                encoding="utf-8",
            )
            with (
                mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                mock.patch.object(VLMInstructionGenerator, "plan_atomic_steps", return_value=[]),
            ):
                mut_ov = {"routing": {"allow_api": True}}
                svc_m = PhotoAgentService(config_path=str(p_mut), config_overrides=mut_ov)
                posts = []
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    svc_m.edit(
                        EditRequest(
                            input_path=in_p, output_path=str(root / "m1.png"), gear="standard"
                        )
                    )
                self.assertGreaterEqual(len(posts), 1)

                # Mutate caller's dict after init, then send explicit request restriction
                mut_ov["routing"]["allow_api"] = False
                posts = []
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    svc_m.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "m2.png"),
                            gear="standard",
                            config_overrides={"routing": {"allow_api": False}},
                        )
                    )
                self.assertEqual(posts, [])

                # Equivalent /./ config_path preserves constructor-level allow_api=False
                svc_off = PhotoAgentService(
                    config_path=str(p_mut),
                    config_overrides={"routing": {"allow_api": False}},
                )
                dot_path = str(root / "." / p_mut.name)
                posts = []
                with mock.patch("requests.post", side_effect=_fake_post(posts)):
                    svc_off.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / "m3.png"),
                            gear="standard",
                            config_path=dot_path,
                        )
                    )
                self.assertEqual(posts, [])

            # (e) Explicit config_path with leading whitespace anchors relative catalog override
            ws_dir = root / "ws_cfg_dir"
            (ws_dir / "config").mkdir(parents=True)
            (ws_dir / "config" / "editors_catalog.yaml").write_text(
                "exec_editors: []\n", encoding="utf-8"
            )
            ws_base = ws_dir / "base.yaml"
            ws_base.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  exec_editor:\n"
                "    enabled_editors: [nano_banana]\n"
                "    fallback_editor: nano_banana\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [nano_banana]\n",
                encoding="utf-8",
            )
            posts = []
            with (
                mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                mock.patch("requests.post", side_effect=_fake_post(posts)),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev),
                mock.patch.object(VLMInstructionGenerator, "plan_atomic_steps", return_value=[]),
            ):
                svc_ws = PhotoAgentService(
                    config_path=" " + str(ws_base) + " ",
                    config_overrides={"editor": {"catalog": "config/editors_catalog.yaml"}},
                )
                self.assertEqual(svc_ws._get_agent().editor.registry.list_all(), [])
                svc_ws.edit(
                    EditRequest(
                        input_path=in_p, output_path=str(root / "ws_out.png"), gear="standard"
                    )
                )
            self.assertEqual(posts, [])

    def test_v15_unified_custom_dedup_and_delegated_evaluator_vlm_bindings(self):
        """v15 counterexamples: MCTS/order/vllm dedup & delegated evaluator VLM bindings."""
        import base64
        import io

        from photoagent.providers import CredentialBindingError
        from photoagent.service import BatchRequest, EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        src = Image.new("RGB", (48, 48), (35, 75, 115))
        cand = Image.new("RGB", (48, 48), (50, 90, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(log):
            def _post(url, headers=None, **_kw):
                log.append((url, (headers or {}).get("Authorization", "")))
                r = mock.MagicMock(status_code=200)
                r.json.return_value = {"data": [{"b64_json": b64_png}]}
                return r

            return _post

        sdk_calls = []

        class _FakeOpenAI:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                sdk_calls.append((self._api_key, self._base_url))
                msgs = str(kwargs.get("messages", ""))
                if "aesthetic" in msgs.lower() or "rating" in msgs.lower():
                    txt = '{"score": 7.5}'
                elif "regions" in msgs.lower() or "BEFORE" in msgs:
                    txt = '{"score": 0.8, "regions": []}'
                else:
                    txt = '{"steps": []}'
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content=txt), finish_reason="stop"
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI

        ev_stub = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev_stub.score = lambda im, **_k: {
            "overall_score": 0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60,
            "aesthetic_score": 0.60,
            "quality_available": True,
            "comparable_score": (
                0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60
            ),
        }

        base_env = {
            "OPENAI_API_KEY": "syn-oai-env",
            "ARK_API_KEY": "syn-ark-env",
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "OLD": "old-key",
            "NEW": "new-key",
        }

        with (
            mock.patch.dict("sys.modules", {"openai": fake_oai}),
            tempfile.TemporaryDirectory() as td,
        ):
            root = Path(td)
            in_p = str(root / "in.png")
            src.save(in_p)
            b_in = root / "b_in"
            b_in.mkdir()
            src.save(b_in / "i.png")

            # (a) MCTS cross-phase endpoint stripping during custom-model deduplication
            p_mcts = root / "p_v15_mcts.yaml"
            p_mcts.write_text(
                "use_mcts: true\n"
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: retired\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        model: m1\n"
                "        api_base: https://old.invalid/v1\n"
                "        api_key_env: OLD\n"
                "  simple_editors:\n"
                "    - name: retired\n"
                "      model_type: dashscope_image\n"
                "      op_strengths: [semantic_edit]\n"
                "  exec_editor:\n"
                "    enabled_editors: []\n"
                "  simple_editor:\n"
                "    enabled_editors: [retired]\n"
                "  retired_editor:\n"
                "    api_base: https://new.invalid/v1\n"
                "    api_key_env: NEW\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [retired, custom_m1]\n",
                encoding="utf-8",
            )
            c_mcts = root / "c_v15_mcts.yaml"
            c_mcts.write_text(
                "extends: p_v15_mcts.yaml\n"
                "editor:\n  custom_models: [m1]\n  custom_edit:\n"
                "    provider: ark_image\n    api_base: https://new.invalid/v1\n"
                "    api_key_env: NEW\n",
                encoding="utf-8",
            )
            ov_new = {
                "editor": {
                    "custom_models": ["m1"],
                    "custom_edit": {
                        "provider": "ark_image",
                        "api_base": "https://new.invalid/v1",
                        "api_key_env": "NEW",
                    },
                }
            }
            for mode, sp, sov, rov in (
                ("yaml", str(c_mcts), None, None),
                ("py", str(p_mcts), ov_new, None),
                ("req", str(p_mcts), None, ov_new),
            ):
                posts = []
                with (
                    mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_stub),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                    ),
                ):
                    PhotoAgentService(config_path=sp, config_overrides=sov).edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"mcts_{mode}.png"),
                            gear="standard",
                            config_overrides=rov,
                        )
                    )
                self.assertGreaterEqual(len(posts), 1)
                for url, auth in posts:
                    self.assertTrue(url.startswith("https://new.invalid/v1/"))
                    self.assertEqual(auth, "Bearer new-key")

            # (b) Flat + nested runtime merge order: foreign key without URL fails closed
            p_ord = root / "p_v15_order.yaml"
            p_ord.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: retired\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        model: m1\n"
                "        api_base: https://old.invalid/v1\n"
                "        api_key_env: OLD\n"
                "  retired_editor:\n"
                "    api_base: https://new.invalid/v1\n"
                "    api_key_env: NEW\n"
                "  exec_editor:\n"
                "    enabled_editors: []\n"
                "    retired_editor:\n"
                "      api_key_env: OLD\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [retired, custom_m1]\n",
                encoding="utf-8",
            )
            ov_old_only = {
                "editor": {
                    "custom_models": ["m1"],
                    "custom_edit": {"provider": "ark_image", "api_key_env": "OLD"},
                }
            }
            for mode, sov, rov in (("py", ov_old_only, None), ("req", None, ov_old_only)):
                posts = []
                with (
                    mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_stub),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                    ),
                ):
                    PhotoAgentService(config_path=str(p_ord), config_overrides=sov).edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"ord_{mode}.png"),
                            gear="standard",
                            config_overrides=rov,
                        )
                    )
                self.assertEqual(posts, [])

            # (c) Unsupported vllm_base_url alias cannot spoof Ark destination identity
            p_vllm = root / "p_v15_vllm.yaml"
            p_vllm.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: retired\n"
                "      model_type: ark_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        model: m1\n"
                "        vllm_base_url: https://new.invalid/v1\n"
                "        api_key_env: ARK_API_KEY\n"
                "  exec_editor:\n"
                "    enabled_editors: []\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [retired, custom_m1]\n",
                encoding="utf-8",
            )
            ov_ark_new = {
                "editor": {
                    "custom_models": ["m1"],
                    "custom_edit": {
                        "provider": "ark_image",
                        "api_base": "https://new.invalid/v1",
                        "api_key_env": "ARK_API_KEY",
                    },
                }
            }
            vllm_env = {
                **base_env,
                "ARK_BASE_URL": "https://old.invalid/v1",
                "PHOTOAGENT_HOME": td,
            }
            for mode, sov, rov in (("py", ov_ark_new, None), ("req", None, ov_ark_new)):
                posts = []
                with (
                    mock.patch.dict(os.environ, vllm_env, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_stub),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                    ),
                ):
                    PhotoAgentService(config_path=str(p_vllm), config_overrides=sov).edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"vllm_{mode}.png"),
                            gear="standard",
                            config_overrides=rov,
                        )
                    )
                self.assertGreaterEqual(len(posts), 1)
                for url, auth in posts:
                    self.assertTrue(url.startswith("https://new.invalid/v1/"))
                    self.assertEqual(auth, "Bearer syn-ark-env")

            # (d) Evaluator VLM bindings survive delegated edit & batch overrides
            #     (both eager _VLMAestheticScorer and lazy _InstructionFollowAPIJudge)
            for tag, eval_yaml, need_step in (
                (
                    "aesthetic",
                    "evaluator:\n"
                    "  use_clip: false\n"
                    "  use_imagereward: false\n"
                    "  use_brisque: false\n"
                    "  use_aesthetic: true\n"
                    "  aesthetic_backend: vlm\n"
                    "  aesthetic_vlm:\n"
                    "    provider: openai\n"
                    "    api_key: env:J_KEY\n"
                    "    base_url: env:J_BASE\n"
                    "  ugc:\n    enabled: false\n"
                    "  pairwise:\n    enable: false\n"
                    "  realism:\n    enable: false\n"
                    "  preference:\n    enable: false\n"
                    "  style_consistency:\n    enable: false\n",
                    False,
                ),
                (
                    "instr_judge",
                    "evaluator:\n"
                    "  use_clip: false\n"
                    "  use_imagereward: false\n"
                    "  use_brisque: false\n"
                    "  use_aesthetic: false\n"
                    "  ugc:\n    enabled: false\n"
                    "  pairwise:\n"
                    "    enable: true\n"
                    "    instruction_judge:\n"
                    "      enable: true\n"
                    "      provider: openai\n"
                    "      api_key: env:J_KEY\n"
                    "      base_url: env:J_BASE\n"
                    "  realism:\n    enable: false\n"
                    "  preference:\n    enable: false\n"
                    "  style_consistency:\n    enable: false\n",
                    True,
                ),
            ):
                p_ev = root / f"p_ev_{tag}.yaml"
                p_ev.write_text(
                    "max_edit_rounds: 1\n"
                    "memory:\n  preset: off\n"
                    "orchestration:\n  use_cascade_cache: false\n"
                    "perceiver:\n"
                    "  provider: openai\n"
                    "  api_key: env:OPENAI_API_KEY\n"
                    "  base_url: https://perceiver.invalid/v1\n"
                    + eval_yaml
                    + "editor:\n"
                    "  catalog: null\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    fallback_editor: studio\n"
                    "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                    "  holistic_gears: [standard]\n  holistic_editors: [studio]\n",
                    encoding="utf-8",
                )
                j_env = {
                    **base_env,
                    "J_KEY": "syn-judge-key",
                    "J_BASE": "https://judge-one.invalid/v1",
                    "PHOTOAGENT_HOME": td,
                }
                plan_steps = (
                    [
                        {
                            "prompt": "gently brighten shadows",
                            "description": "gently brighten shadows",
                            "op_type": "semantic_edit",
                            "metadata": {},
                        }
                    ]
                    if need_step
                    else []
                )
                with (
                    mock.patch.dict(os.environ, j_env, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post([])),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=plan_steps
                    ),
                ):
                    svc_j = PhotoAgentService(config_path=str(p_ev))
                    # 1) Initial request uses judge-one.invalid
                    sdk_calls.clear()
                    svc_j.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"ev_{tag}_1.png"),
                            prompt="gently brighten shadows",
                            gear="standard",
                        )
                    )
                    j_calls = [c for c in sdk_calls if c[0] == "syn-judge-key"]
                    self.assertGreaterEqual(len(j_calls), 1)
                    self.assertTrue(
                        all(b == "https://judge-one.invalid/v1" for _, b in j_calls)
                    )

                    # 2) Drift J_BASE -> judge-two.invalid: ordinary, delegated edit & batch
                    #    all make ZERO judge SDK calls to judge-two.invalid
                    os.environ["J_BASE"] = "https://judge-two.invalid/v1"
                    for req_ov in (None, {"max_edit_rounds": 2}):
                        sdk_calls.clear()
                        try:
                            svc_j.edit(
                                EditRequest(
                                    input_path=in_p,
                                    output_path=str(root / f"ev_{tag}_drift.png"),
                                    prompt="gently brighten shadows",
                                    gear="standard",
                                    config_overrides=req_ov,
                                )
                            )
                        except CredentialBindingError:
                            pass
                        self.assertEqual(
                            [c for c in sdk_calls if c[0] == "syn-judge-key"], []
                        )

                    sdk_calls.clear()
                    svc_j.batch(
                        BatchRequest(
                            input_dir=str(b_in),
                            output_dir=str(root / f"ev_{tag}_bout"),
                            instruction="gently brighten shadows",
                            gear="standard",
                            config_overrides={"max_edit_rounds": 2},
                        )
                    )
                    self.assertEqual([c for c in sdk_calls if c[0] == "syn-judge-key"], [])

                    # 3) Restore J_BASE -> judge-one.invalid: delegated override succeeds
                    os.environ["J_BASE"] = "https://judge-one.invalid/v1"
                    sdk_calls.clear()
                    svc_j.edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"ev_{tag}_rest.png"),
                            prompt="gently brighten shadows",
                            gear="standard",
                            config_overrides={"max_edit_rounds": 2},
                        )
                    )
                    j_calls = [c for c in sdk_calls if c[0] == "syn-judge-key"]
                    self.assertGreaterEqual(len(j_calls), 1)
                    self.assertTrue(
                        all(b == "https://judge-one.invalid/v1" for _, b in j_calls)
                    )

    def test_v16_generated_custom_stale_runtime_dashscope_region_and_clip_off_mcts(self):
        """v16 counterexamples: generated stale runtime, DashScope region, and CLIP-off MCTS."""
        import base64
        import io

        from photoagent.config_loader import load_agent_config_file
        from photoagent.service import BatchRequest, EditRequest, PhotoAgentService
        from photoagent.sub_agents.editor_pools import expand_custom_editors
        from photoagent.sub_agents.editor_registry import EditorRegistry
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.hosted_image_editors import DashScopeImageEditor
        from photoagent.sub_agents.instruction import VLMInstructionGenerator
        from photoagent.sub_agents.search import ImprovedMCTSSearcher, MCTSNode

        src = Image.new("RGB", (48, 48), (35, 75, 115))
        cand = Image.new("RGB", (48, 48), (50, 90, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(log):
            def _post(url, headers=None, json=None, **_kw):
                log.append(
                    (
                        url,
                        (headers or {}).get("Authorization", ""),
                        (json or {}).get("model") if isinstance(json, dict) else None,
                    )
                )
                r = mock.MagicMock(status_code=200)
                if "dashscope" in url:
                    r.json.return_value = {
                        "output": {
                            "choices": [
                                {
                                    "message": {
                                        "content": [
                                            {"image": f"data:image/png;base64,{b64_png}"}
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                else:
                    r.json.return_value = {"data": [{"b64_json": b64_png}]}
                return r

            return _post

        sdk_calls = []

        class _FakeOpenAI:
            def __init__(self, api_key=None, base_url=None, **_kw):
                self._api_key = api_key
                self._base_url = base_url
                self.chat = self
                self.completions = self

            def create(self, **kwargs):
                sdk_calls.append((self._api_key, self._base_url))
                msgs = str(kwargs.get("messages", ""))
                txt = (
                    '{"score": 7.5}'
                    if ("aesthetic" in msgs.lower() or "rating" in msgs.lower())
                    else '{"steps": []}'
                )
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content=txt), finish_reason="stop"
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI

        ev_stub = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev_stub.score = lambda im, **_k: {
            "overall_score": 0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60,
            "aesthetic_score": 0.60,
            "quality_available": True,
            "comparable_score": (
                0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60
            ),
        }

        base_env = {
            "OPENAI_API_KEY": "syn-oai-env",
            "ARK_API_KEY": "syn-ark-env",
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "OLD": "old-key",
            "NEW": "new-key",
        }

        with (
            mock.patch.dict("sys.modules", {"openai": fake_oai}),
            tempfile.TemporaryDirectory() as td,
        ):
            root = Path(td)
            in_p = str(root / "in.png")
            src.save(in_p)
            b_in = root / "b_in"
            b_in.mkdir()
            src.save(b_in / "i.png")

            # (a) Generated custom profile never inherits stale flat or nested runtime endpoints
            for tag, parent_mt, rt_yaml, child_ov in (
                (
                    "flat_cross",
                    "dashscope_image",
                    "  exec_editor:\n    enabled_editors: []\n"
                    "  custom_m1_editor:\n"
                    "    api_base: https://old.invalid/v1\n"
                    "    api_key_env: OLD\n",
                    {
                        "editor": {
                            "exec_editors": [
                                {
                                    "name": "retired",
                                    "model_type": "ark_image",
                                    "op_strengths": ["semantic_edit"],
                                    "api_config": {
                                        "model": "m1",
                                        "api_base": "https://new.invalid/v1",
                                        "api_key_env": "NEW",
                                    },
                                }
                            ],
                            "retired_editor": {"model": "m2"},
                            "custom_models": ["m1"],
                            "custom_edit": {
                                "provider": "ark_image",
                                "api_base": "https://new.invalid/v1",
                                "api_key_env": "NEW",
                            },
                        }
                    },
                ),
                (
                    "nested_cross",
                    "dashscope_image",
                    "  exec_editor:\n    enabled_editors: []\n"
                    "    custom_m1_editor:\n"
                    "      api_base: https://old.invalid/v1\n"
                    "      api_key_env: NEW\n",
                    {
                        "editor": {
                            "exec_editors": [
                                {
                                    "name": "retired",
                                    "model_type": "ark_image",
                                    "op_strengths": ["semantic_edit"],
                                    "api_config": {
                                        "model": "m1",
                                        "api_base": "https://new.invalid/v1",
                                        "api_key_env": "NEW",
                                    },
                                }
                            ],
                            "retired_editor": {"model": "m2"},
                            "custom_models": ["m1"],
                            "custom_edit": {
                                "provider": "ark_image",
                                "api_base": "https://new.invalid/v1",
                                "api_key_env": "NEW",
                            },
                        }
                    },
                ),
                (
                    "same_provider_empty_exec",
                    "ark_image",
                    "  exec_editor:\n    enabled_editors: []\n"
                    "  custom_m1_editor:\n"
                    "    api_base: https://old.invalid/v1\n"
                    "    api_key_env: OLD\n",
                    {
                        "editor": {
                            "exec_editors": [],
                            "custom_models": ["m1"],
                            "custom_edit": {
                                "provider": "ark_image",
                                "api_base": "https://new.invalid/v1",
                                "api_key_env": "NEW",
                            },
                        }
                    },
                ),
            ):
                p_f = root / f"p_v16_{tag}.yaml"
                p_f.write_text(
                    "max_edit_rounds: 1\n"
                    "evaluator: {}\n"
                    "memory:\n  preset: off\n"
                    "orchestration:\n  use_cascade_cache: false\n"
                    "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                    "editor:\n"
                    "  catalog: null\n"
                    "  exec_editors:\n"
                    "    - name: custom_m1\n"
                    f"      model_type: {parent_mt}\n"
                    "      op_strengths: [semantic_edit]\n"
                    + rt_yaml
                    + "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                    "  holistic_gears: [standard]\n  holistic_editors: [retired, custom_m1]\n",
                    encoding="utf-8",
                )
                import yaml as _yaml

                c_f = root / f"c_v16_{tag}.yaml"
                c_f.write_text(
                    f"extends: {p_f.name}\n" + _yaml.safe_dump(child_ov, sort_keys=False),
                    encoding="utf-8",
                )
                for mode, sp, sov, rov in (
                    ("yaml", str(c_f), None, None),
                    ("py", str(p_f), child_ov, None),
                    ("req", str(p_f), None, child_ov),
                ):
                    posts = []
                    with (
                        mock.patch.dict(
                            os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True
                        ),
                        mock.patch("requests.post", side_effect=_fake_post(posts)),
                        mock.patch(
                            "photoagent.agent.CombinedQualityEvaluator", return_value=ev_stub
                        ),
                        mock.patch.object(
                            VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                        ),
                    ):
                        PhotoAgentService(config_path=sp, config_overrides=sov).edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / f"v16_{tag}_{mode}.png"),
                                gear="standard",
                                config_overrides=rov,
                            )
                        )
                    self.assertGreaterEqual(len(posts), 1)
                    for url, auth, model_id in posts:
                        self.assertTrue(url.startswith("https://new.invalid/v1/"))
                        self.assertEqual(auth, "Bearer new-key")
                        self.assertEqual(model_id, "m1")

                # BatchRequest override parity
                posts = []
                with (
                    mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_stub),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=[]
                    ),
                ):
                    PhotoAgentService(config_path=str(p_f)).batch(
                        BatchRequest(
                            input_dir=str(b_in),
                            output_dir=str(root / f"v16_b_{tag}"),
                            instruction="brighten",
                            gear="standard",
                            config_overrides=child_ov,
                        )
                    )
                self.assertGreaterEqual(len(posts), 1)
                for url, auth, model_id in posts:
                    self.assertTrue(url.startswith("https://new.invalid/v1/"))
                    self.assertEqual(auth, "Bearer new-key")
                    self.assertEqual(model_id, "m1")

            # Standalone single-file orphaned custom_m1_editor skips colliding generated name
            standalone_ed = {
                "exec_editors": [],
                "exec_editor": {"enabled_editors": []},
                "custom_m1_editor": {"api_base": "https://old.invalid/v1", "api_key_env": "OLD"},
                "custom_models": ["m1"],
                "custom_edit": {
                    "provider": "ark_image",
                    "api_base": "https://new.invalid/v1",
                    "api_key_env": "NEW",
                },
            }
            expand_custom_editors(standalone_ed)
            self.assertEqual([r["name"] for r in standalone_ed["exec_editors"]], ["custom_m1_2"])

            # (b) Unified DashScope region resolution (whitespace & invalid regions)
            self.assertEqual(DashScopeImageEditor.resolve_region("intl "), "intl")
            self.assertEqual(DashScopeImageEditor.resolve_region("  "), "cn")
            with self.assertRaises(ValueError):
                DashScopeImageEditor.resolve_region("eu-typo")
            with mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "syn-ds-env"}, clear=True):
                bad_reg = EditorRegistry.from_config(
                    [
                        {
                            "name": "bad_ds",
                            "model_type": "dashscope_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {"region": "eu-typo", "api_key_env": "DASHSCOPE_API_KEY"},
                        }
                    ]
                )
                self.assertIsNone(bad_reg.get_adapter("bad_ds"))

            p_ds = root / "p_v16_ds_region.yaml"
            p_ds.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  exec_editors:\n"
                "    - name: retired\n"
                "      model_type: dashscope_image\n"
                "      op_strengths: [semantic_edit]\n"
                "      api_config:\n"
                "        model: m1\n"
                '        region: "intl "\n'
                "        api_key_env: DASHSCOPE_API_KEY\n"
                "  exec_editor:\n"
                "    enabled_editors: []\n"
                "  custom_models: [m1]\n"
                "  custom_edit:\n"
                "    provider: dashscope_image\n"
                "    region: intl\n"
                "    api_key_env: DASHSCOPE_API_KEY\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [retired, custom_m1]\n",
                encoding="utf-8",
            )
            posts = []
            with (
                mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                mock.patch("requests.post", side_effect=_fake_post(posts)),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_stub),
                mock.patch.object(VLMInstructionGenerator, "plan_atomic_steps", return_value=[]),
            ):
                PhotoAgentService(config_path=str(p_ds)).edit(
                    EditRequest(
                        input_path=in_p, output_path=str(root / "ds_reg.png"), gear="standard"
                    )
                )
            self.assertGreaterEqual(len(posts), 1)
            for url, auth, _ in posts:
                self.assertIn("dashscope-intl.aliyuncs.com", url)
                self.assertEqual(auth, "Bearer syn-ds-env")

            # (c) MCTS evaluates candidates with nonzero VLM rewards when CLIP is disabled
            api_cfg = load_agent_config_file("api")
            sim_eval_cfg = dict(api_cfg["evaluator"]["simple_evaluator"])
            self.assertFalse(sim_eval_cfg.get("use_clip", True))
            with mock.patch.dict(os.environ, base_env, clear=True):
                sim_eval = CombinedQualityEvaluator(sim_eval_cfg)
                sim_eval.set_reference("gently brighten shadows")
                self.assertIsNone(sim_eval.local_evaluator.instruction_features)

                cand1 = Image.new("RGB", (48, 48), (45, 85, 125))
                cand2 = Image.new("RGB", (48, 48), (55, 95, 135))
                cand_map = {"act1": cand1, "act2": cand2}
                fake_ed = mock.MagicMock()
                fake_ed.edit.side_effect = lambda _im, act: cand_map[act["prompt"]]
                acts = [
                    {"prompt": "act1", "description": "act1", "op_type": "semantic_edit"},
                    {"prompt": "act2", "description": "act2", "op_type": "semantic_edit"},
                ]
                for parallel_w in (1, 2):
                    sdk_calls.clear()
                    # Clear aesthetic cache so each mode exercises actual evaluator calls
                    sim_eval.local_evaluator._vlm_aesthetic._cache.clear()
                    searcher = ImprovedMCTSSearcher(
                        fake_ed,
                        sim_eval,
                        config={
                            "max_simulations": 2,
                            "max_depth": 1,
                            "parallel_sims": parallel_w,
                        },
                    )
                    plans = searcher.search_topk(MCTSNode(src), acts, K=2)
                    self.assertGreaterEqual(len(sdk_calls), 2)
                    self.assertGreaterEqual(len(plans), 1)
                    self.assertTrue(
                        all(
                            abs(p["metadata"]["mcts"]["average_reward"] - 0.75) < 1e-6
                            for p in plans
                        )
                    )

    def test_v17_mcts_borrowed_custom_and_strict_dashscope_region_validation(self):
        """v17 counterexamples: MCTS borrowed custom sim blocks & strict DashScope regions."""
        import base64
        import io

        import yaml as _yaml

        from photoagent.service import BatchRequest, EditRequest, PhotoAgentService
        from photoagent.sub_agents.editor_pools import expand_custom_editors
        from photoagent.sub_agents.editor_registry import EditorRegistry
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.hosted_image_editors import DashScopeImageEditor
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        src = Image.new("RGB", (48, 48), (35, 75, 115))
        cand = Image.new("RGB", (48, 48), (50, 90, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(log):
            def _post(url, headers=None, json=None, **_kw):
                log.append(
                    (
                        url,
                        (headers or {}).get("Authorization", ""),
                        (json or {}).get("model") if isinstance(json, dict) else None,
                    )
                )
                r = mock.MagicMock(status_code=200)
                if "dashscope" in url:
                    r.json.return_value = {
                        "output": {
                            "choices": [
                                {
                                    "message": {
                                        "content": [
                                            {"image": f"data:image/png;base64,{b64_png}"}
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                else:
                    r.json.return_value = {"data": [{"b64_json": b64_png}]}
                return r

            return _post

        class _FakeOpenAI:
            def __init__(self, **_kw):
                self.chat = self
                self.completions = self

            def create(self, **_kw):
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content='{"steps": []}'),
                            finish_reason="stop",
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI

        ev_mcts = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev_mcts.score = lambda im, **_k: {
            "overall_score": 0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60,
            "aesthetic_score": 0.60,
            "quality_available": True,
            "comparable_score": (
                0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60
            ),
        }

        base_env = {
            "OPENAI_API_KEY": "syn-oai-env",
            "ARK_API_KEY": "syn-ark-env",
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "OLD": "old-key",
            "NEW": "new-key",
        }
        one_step = [
            {
                "prompt": "gently brighten shadows",
                "description": "gently brighten shadows",
                "op_type": "semantic_edit",
                "metadata": {},
            }
        ]

        with (
            mock.patch.dict("sys.modules", {"openai": fake_oai}),
            tempfile.TemporaryDirectory() as td,
        ):
            root = Path(td)
            in_p = str(root / "in.png")
            src.save(in_p)
            b_in = root / "b_in"
            b_in.mkdir()
            src.save(b_in / "i.png")

            # (a) MCTS simulation borrowing a generated custom profile drops stale sim endpoints
            child_ov = {
                "use_mcts": True,
                "editor": {
                    "simple_editors": [],
                    "exec_editors": [],
                    "custom_models": ["m1"],
                    "custom_edit": {
                        "provider": "ark_image",
                        "api_base": "https://new.invalid/v1",
                        "api_key_env": "NEW",
                    },
                },
            }
            for tag, p_mcts, stale_key in (
                ("mcts_off_new", "false", "NEW"),
                ("mcts_on_old", "true", "OLD"),
            ):
                p_f = root / f"p_v17_sim_{tag}.yaml"
                p_f.write_text(
                    f"use_mcts: {p_mcts}\n"
                    "max_edit_rounds: 1\n"
                    "topk_mcts: 1\n"
                    "topk_simulation: 1\n"
                    "evaluator: {}\n"
                    "search:\n"
                    "  n_simulations: 1\n"
                    "  max_depth: 1\n"
                    "  allowed_cost_tiers: [free, cheap, medium, expensive]\n"
                    "memory:\n  preset: off\n"
                    "orchestration:\n  use_cascade_cache: false\n"
                    "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                    "editor:\n"
                    "  catalog: null\n"
                    "  simple_editors:\n"
                    "    - name: custom_m1\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  simple_editor:\n"
                    "    enabled_editors: [custom_m1]\n"
                    "    custom_m1_editor:\n"
                    "      api_base: https://old.invalid/v1\n"
                    f"      api_key_env: {stale_key}\n",
                    encoding="utf-8",
                )
                c_f = root / f"c_v17_sim_{tag}.yaml"
                c_f.write_text(
                    f"extends: {p_f.name}\n" + _yaml.safe_dump(child_ov, sort_keys=False),
                    encoding="utf-8",
                )
                for mode, sp, sov, rov in (
                    ("yaml", str(c_f), None, None),
                    ("py", str(p_f), child_ov, None),
                    ("req", str(p_f), None, child_ov),
                ):
                    posts = []
                    with (
                        mock.patch.dict(
                            os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True
                        ),
                        mock.patch("requests.post", side_effect=_fake_post(posts)),
                        mock.patch(
                            "photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts
                        ),
                        mock.patch.object(
                            VLMInstructionGenerator, "plan_atomic_steps", return_value=one_step
                        ),
                        mock.patch.object(
                            VLMInstructionGenerator,
                            "rank_actions",
                            lambda _s, _im, acts, **_kw: list(acts),
                        ),
                    ):
                        PhotoAgentService(config_path=sp, config_overrides=sov).edit(
                            EditRequest(
                                input_path=in_p,
                                output_path=str(root / f"sim_{tag}_{mode}.png"),
                                prompt="gently brighten shadows",
                                gear="none",
                                config_overrides=rov,
                            )
                        )
                    # Both simulation and execution requests must use new.invalid + new-key
                    self.assertGreaterEqual(len(posts), 2)
                    for url, auth, model_id in posts:
                        self.assertTrue(url.startswith("https://new.invalid/v1/"))
                        self.assertEqual(auth, "Bearer new-key")
                        self.assertEqual(model_id, "m1")

                # BatchRequest override parity
                posts = []
                with (
                    mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=one_step
                    ),
                    mock.patch.object(
                        VLMInstructionGenerator,
                        "rank_actions",
                        lambda _s, _im, acts, **_kw: list(acts),
                    ),
                ):
                    PhotoAgentService(config_path=str(p_f)).batch(
                        BatchRequest(
                            input_dir=str(b_in),
                            output_dir=str(root / f"sim_b_{tag}"),
                            instruction="gently brighten shadows",
                            gear="none",
                            config_overrides=child_ov,
                        )
                    )
                self.assertGreaterEqual(len(posts), 2)
                for url, auth, model_id in posts:
                    self.assertTrue(url.startswith("https://new.invalid/v1/"))
                    self.assertEqual(auth, "Bearer new-key")
                    self.assertEqual(model_id, "m1")

            # Standalone single-file config with orphaned simple_editor.custom_m1_editor skips name
            standalone_sim = {
                "exec_editors": [],
                "simple_editors": [],
                "simple_editor": {
                    "enabled_editors": ["custom_m1"],
                    "custom_m1_editor": {
                        "api_base": "https://old.invalid/v1",
                        "api_key_env": "NEW",
                    },
                },
                "custom_models": ["m1"],
                "custom_edit": {
                    "provider": "ark_image",
                    "api_base": "https://new.invalid/v1",
                    "api_key_env": "NEW",
                },
            }
            expand_custom_editors(standalone_sim)
            self.assertEqual([r["name"] for r in standalone_sim["exec_editors"]], ["custom_m1_2"])

            # (b) Invalid DashScope custom region raises ValueError immediately (never hangs)
            # (c) False-valued / non-string regions are rejected instead of defaulting to cn
            for bad_region in ("eu-typo", False, 0, [], {}, True, 1):
                with self.assertRaises(ValueError):
                    DashScopeImageEditor.resolve_region(bad_region)
                with self.assertRaises(ValueError):
                    expand_custom_editors(
                        {
                            "custom_models": ["m1"],
                            "custom_edit": {
                                "provider": "dashscope_image",
                                "region": bad_region,
                            },
                        }
                    )

            with mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "syn-ds-env"}, clear=True):
                for bad_region in (False, 0, [], {}):
                    reg = EditorRegistry.from_config(
                        [
                            {
                                "name": "ds_bad",
                                "model_type": "dashscope_image",
                                "op_strengths": ["semantic_edit"],
                                "api_config": {
                                    "region": bad_region,
                                    "api_key_env": "DASHSCOPE_API_KEY",
                                },
                            }
                        ]
                    )
                    self.assertIsNone(reg.get_adapter("ds_bad"))

            # End-to-end service check: invalid region fails closed with 0 HTTP across all entries
            p_ds_base = root / "p_v17_ds_base.yaml"
            p_ds_base.write_text(
                "max_edit_rounds: 1\n"
                "evaluator: {}\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n  catalog: null\n  exec_editors: []\n"
                "retouch:\n  enable: true\n  use_scene_recipes: false\n  style: none\n"
                "  holistic_gears: [standard]\n  holistic_editors: [custom_m1]\n",
                encoding="utf-8",
            )
            for bad_r in ("eu-typo", False):
                bad_ov = {
                    "editor": {
                        "custom_models": ["m1"],
                        "custom_edit": {"provider": "dashscope_image", "region": bad_r},
                    }
                }
                c_bad = root / f"c_v17_bad_{str(bad_r)}.yaml"
                c_bad.write_text(
                    f"extends: {p_ds_base.name}\n" + _yaml.safe_dump(bad_ov, sort_keys=False),
                    encoding="utf-8",
                )
                posts = []
                with (
                    mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts),
                ):
                    for sp, sov, rov in (
                        (str(c_bad), None, None),
                        (str(p_ds_base), bad_ov, None),
                        (str(p_ds_base), None, bad_ov),
                    ):
                        with self.assertRaises(ValueError):
                            PhotoAgentService(config_path=sp, config_overrides=sov).edit(
                                EditRequest(
                                    input_path=in_p,
                                    output_path=str(root / "bad_r.png"),
                                    gear="standard",
                                    config_overrides=rov,
                                )
                            )
                    b_res = PhotoAgentService(config_path=str(p_ds_base)).batch(
                        BatchRequest(
                            input_dir=str(b_in),
                            output_dir=str(root / "bad_b"),
                            instruction="brighten",
                            gear="standard",
                            config_overrides=bad_ov,
                        )
                    )
                    self.assertTrue(b_res.items and all(not it.success for it in b_res.items))
                self.assertEqual(posts, [])

    def test_v18_mcts_toggle_preservation_region_model_and_catalog_explicit_borrow(self):
        """v18 counterexamples: MCTS toggle gateway preservation, region/model, catalog borrow."""
        import base64
        import io

        import yaml as _yaml

        from photoagent.service import BatchRequest, EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        src = Image.new("RGB", (48, 48), (35, 75, 115))
        cand = Image.new("RGB", (48, 48), (50, 90, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(log):
            def _post(url, headers=None, json=None, **_kw):
                log.append(
                    (
                        url,
                        (headers or {}).get("Authorization", ""),
                        (json or {}).get("model") if isinstance(json, dict) else None,
                    )
                )
                r = mock.MagicMock(status_code=200)
                if "dashscope" in url:
                    r.json.return_value = {
                        "output": {
                            "choices": [
                                {
                                    "message": {
                                        "content": [
                                            {"image": f"data:image/png;base64,{b64_png}"}
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                else:
                    r.json.return_value = {"data": [{"b64_json": b64_png}]}
                return r

            return _post

        class _FakeOpenAI:
            def __init__(self, **_kw):
                self.chat = self
                self.completions = self

            def create(self, **_kw):
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content='{"steps": []}'),
                            finish_reason="stop",
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI

        ev_mcts = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev_mcts.score = lambda im, **_k: {
            "overall_score": 0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60,
            "aesthetic_score": 0.60,
            "quality_available": True,
            "comparable_score": (
                0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60
            ),
        }

        base_env = {
            "OPENAI_API_KEY": "syn-oai-env",
            "ARK_API_KEY": "syn-ark-env",
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "OLD": "old-key",
            "NEW": "new-key",
        }
        one_step = [
            {
                "prompt": "gently brighten shadows",
                "description": "gently brighten shadows",
                "op_type": "semantic_edit",
                "metadata": {},
            }
        ]

        def _run_all_4(root, td, b_in, in_p, p_f, child_ov, tag):
            c_f = root / f"c_v18_{tag}.yaml"
            c_f.write_text(
                f"extends: {p_f.name}\n" + _yaml.safe_dump(child_ov, sort_keys=False),
                encoding="utf-8",
            )
            results = {}
            for mode, sp, sov, rov in (
                ("yaml", str(c_f), None, None),
                ("py", str(p_f), child_ov, None),
                ("req", str(p_f), None, child_ov),
            ):
                posts = []
                with (
                    mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch(
                        "photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts
                    ),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=one_step
                    ),
                    mock.patch.object(
                        VLMInstructionGenerator,
                        "rank_actions",
                        lambda _s, _im, acts, **_kw: list(acts),
                    ),
                ):
                    PhotoAgentService(config_path=sp, config_overrides=sov).edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"o18_{tag}_{mode}.png"),
                            prompt="gently brighten shadows",
                            gear="none",
                            config_overrides=rov,
                        )
                    )
                results[mode] = posts
            b_posts = []
            with (
                mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                mock.patch("requests.post", side_effect=_fake_post(b_posts)),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts),
                mock.patch.object(
                    VLMInstructionGenerator, "plan_atomic_steps", return_value=one_step
                ),
                mock.patch.object(
                    VLMInstructionGenerator,
                    "rank_actions",
                    lambda _s, _im, acts, **_kw: list(acts),
                ),
            ):
                PhotoAgentService(config_path=str(p_f)).batch(
                    BatchRequest(
                        input_dir=str(b_in),
                        output_dir=str(root / f"b18_{tag}"),
                        instruction="gently brighten shadows",
                        gear="none",
                        config_overrides=child_ov,
                    )
                )
            results["batch"] = b_posts
            return results

        with (
            mock.patch.dict("sys.modules", {"openai": fake_oai}),
            tempfile.TemporaryDirectory() as td,
        ):
            root = Path(td)
            in_p = str(root / "in.png")
            src.save(in_p)
            b_in = root / "b_in"
            b_in.mkdir()
            src.save(b_in / "i.png")

            # (a) MCTS-only toggle preserves unchanged already-borrowed studio_editor gateway
            for p_mcts, c_mcts, min_calls in (
                (True, False, 1),
                (False, True, 2),
                (True, True, 2),
                (False, False, 1),
            ):
                p_tog = root / f"p_v18_tog_{p_mcts}_{c_mcts}.yaml"
                p_tog.write_text(
                    f"use_mcts: {'true' if p_mcts else 'false'}\n"
                    "max_edit_rounds: 1\n"
                    "topk_mcts: 1\n"
                    "topk_simulation: 1\n"
                    "evaluator: {}\n"
                    "search:\n"
                    "  n_simulations: 1\n"
                    "  max_depth: 1\n"
                    "  allowed_cost_tiers: [free, cheap, medium, expensive]\n"
                    "memory:\n  preset: off\n"
                    "orchestration:\n  use_cascade_cache: false\n"
                    "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                    "editor:\n"
                    "  catalog: null\n"
                    "  simple_editors: []\n"
                    "  simple_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: ark_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "      api_config:\n"
                    "        model: m1\n"
                    "        api_base: https://old.invalid/v1\n"
                    "        api_key_env: OLD\n"
                    "  exec_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "  studio_editor:\n"
                    "    api_base: https://new.invalid/v1\n"
                    "    api_key_env: NEW\n",
                    encoding="utf-8",
                )
                res_map = _run_all_4(
                    root, td, b_in, in_p, p_tog, {"use_mcts": c_mcts}, f"tog_{p_mcts}_{c_mcts}"
                )
                for mode, posts in res_map.items():
                    self.assertGreaterEqual(len(posts), min_calls, mode)
                    for url, auth, model_id in posts:
                        self.assertTrue(url.startswith("https://new.invalid/v1/"), (mode, url))
                        self.assertEqual(auth, "Bearer new-key")
                        self.assertEqual(model_id, "m1")

            # (b) Inherited region & model never overwrite replacement or mask invalid regions
            p_reg = root / "p_v18_reg.yaml"
            p_reg.write_text(
                "use_mcts: true\n"
                "max_edit_rounds: 1\n"
                "topk_mcts: 1\n"
                "topk_simulation: 1\n"
                "evaluator: {}\n"
                "search:\n"
                "  n_simulations: 1\n"
                "  max_depth: 1\n"
                "  allowed_cost_tiers: [free, cheap, medium, expensive]\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                "  catalog: null\n"
                "  simple_editors:\n"
                "    - name: studio\n"
                "      model_type: dashscope_image\n"
                "      op_strengths: [semantic_edit]\n"
                "  simple_editor:\n"
                "    enabled_editors: [studio]\n"
                "    studio_editor:\n"
                "      region: cn\n"
                "      model: retired\n",
                encoding="utf-8",
            )
            ov_intl = {
                "editor": {
                    "simple_editors": [],
                    "exec_editors": [
                        {
                            "name": "studio",
                            "model_type": "dashscope_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {
                                "model": "m1",
                                "region": "intl",
                                "api_key_env": "DASHSCOPE_API_KEY",
                            },
                        }
                    ],
                }
            }
            for mode, posts in _run_all_4(
                root, td, b_in, in_p, p_reg, ov_intl, "reg_intl"
            ).items():
                self.assertGreaterEqual(len(posts), 2, mode)
                for url, auth, model_id in posts:
                    self.assertIn("dashscope-intl.aliyuncs.com", url)
                    self.assertEqual(auth, "Bearer syn-ds-env")
                    self.assertEqual(model_id, "m1")

            # Invalid explicit regions must fail closed with 0 submissions in BOTH sim & exec
            for idx, bad_r in enumerate((False, 0, [], {}, "eu-typo")):
                ov_bad = {
                    "editor": {
                        "simple_editors": [],
                        "exec_editors": [
                            {
                                "name": "studio",
                                "model_type": "dashscope_image",
                                "op_strengths": ["semantic_edit"],
                                "api_config": {
                                    "model": "m1",
                                    "region": bad_r,
                                    "api_key_env": "DASHSCOPE_API_KEY",
                                },
                            }
                        ],
                    }
                }
                for mode, posts in _run_all_4(
                    root, td, b_in, in_p, p_reg, ov_bad, f"reg_bad_{idx}"
                ).items():
                    self.assertEqual(posts, [], (bad_r, mode))

            # (c) Deferred catalog borrowing for explicit replacement using provider defaults
            cat_exp = root / "cat_v18_exp.yaml"
            cat_exp.write_text(
                "simple_editors:\n"
                "  - name: studio\n"
                "    model_type: dashscope_image\n"
                "    op_strengths: [semantic_edit]\n"
                "simple_editor:\n"
                "  enabled_editors: [studio]\n"
                "  studio_editor:\n"
                "    api_base: https://old.invalid/v1\n"
                "    api_key_env: OLD\n",
                encoding="utf-8",
            )
            p_cexp = root / "p_v18_cexp.yaml"
            p_cexp.write_text(
                "use_mcts: true\n"
                "max_edit_rounds: 1\n"
                "topk_mcts: 1\n"
                "topk_simulation: 1\n"
                "evaluator: {}\n"
                "search:\n"
                "  n_simulations: 1\n"
                "  max_depth: 1\n"
                "  allowed_cost_tiers: [free, cheap, medium, expensive]\n"
                "memory:\n  preset: off\n"
                "orchestration:\n  use_cascade_cache: false\n"
                "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
                "editor:\n"
                f"  catalog: {cat_exp.name}\n",
                encoding="utf-8",
            )
            ov_cexp = {
                "editor": {
                    "simple_editors": [],
                    "exec_editors": [
                        {
                            "name": "studio",
                            "model_type": "dashscope_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {"model": "m1", "region": "intl"},
                        }
                    ],
                }
            }
            for mode, posts in _run_all_4(
                root, td, b_in, in_p, p_cexp, ov_cexp, "cat_exp"
            ).items():
                self.assertGreaterEqual(len(posts), 2, mode)
                for url, auth, model_id in posts:
                    self.assertIn("dashscope-intl.aliyuncs.com", url)
                    self.assertEqual(auth, "Bearer syn-ds-env")
                    self.assertEqual(model_id, "m1")

    def test_v19_inactive_sim_preservation_shadowed_generic_and_region_clears_url(self):
        """v19 counterexamples: inactive sim gateway preservation, shadowed editors, region."""
        import base64
        import io

        import yaml as _yaml

        from photoagent.service import BatchRequest, EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        src = Image.new("RGB", (48, 48), (35, 75, 115))
        cand = Image.new("RGB", (48, 48), (50, 90, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(log):
            def _post(url, headers=None, json=None, **_kw):
                log.append(
                    (
                        url,
                        (headers or {}).get("Authorization", ""),
                        (json or {}).get("model") if isinstance(json, dict) else None,
                    )
                )
                r = mock.MagicMock(status_code=200)
                if "dashscope" in url:
                    r.json.return_value = {
                        "output": {
                            "choices": [
                                {
                                    "message": {
                                        "content": [
                                            {"image": f"data:image/png;base64,{b64_png}"}
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                else:
                    r.json.return_value = {"data": [{"b64_json": b64_png}]}
                return r

            return _post

        class _FakeOpenAI:
            def __init__(self, **_kw):
                self.chat = self
                self.completions = self

            def create(self, **_kw):
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content='{"steps": []}'),
                            finish_reason="stop",
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI

        ev_mcts = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev_mcts.score = lambda im, **_k: {
            "overall_score": 0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60,
            "aesthetic_score": 0.60,
            "quality_available": True,
            "comparable_score": (
                0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60
            ),
        }

        base_env = {
            "OPENAI_API_KEY": "syn-oai-env",
            "ARK_API_KEY": "syn-ark-env",
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "OLD": "old-key",
            "NEW": "new-key",
            "SIM": "sim-key",
        }
        one_step = [
            {
                "prompt": "gently brighten shadows",
                "description": "gently brighten shadows",
                "op_type": "semantic_edit",
                "metadata": {},
            }
        ]

        def _run_all_4(root, td, b_in, in_p, p_f, child_ov, tag):
            c_f = root / f"c_v19_{tag}.yaml"
            c_f.write_text(
                f"extends: {p_f.name}\n" + _yaml.safe_dump(child_ov, sort_keys=False),
                encoding="utf-8",
            )
            results = {}
            for mode, sp, sov, rov in (
                ("yaml", str(c_f), None, None),
                ("py", str(p_f), child_ov, None),
                ("req", str(p_f), None, child_ov),
            ):
                posts = []
                with (
                    mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch(
                        "photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts
                    ),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=one_step
                    ),
                    mock.patch.object(
                        VLMInstructionGenerator,
                        "rank_actions",
                        lambda _s, _im, acts, **_kw: list(acts),
                    ),
                ):
                    PhotoAgentService(config_path=sp, config_overrides=sov).edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"o19_{tag}_{mode}.png"),
                            prompt="gently brighten shadows",
                            gear="none",
                            config_overrides=rov,
                        )
                    )
                results[mode] = posts
            b_posts = []
            with (
                mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                mock.patch("requests.post", side_effect=_fake_post(b_posts)),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts),
                mock.patch.object(
                    VLMInstructionGenerator, "plan_atomic_steps", return_value=one_step
                ),
                mock.patch.object(
                    VLMInstructionGenerator,
                    "rank_actions",
                    lambda _s, _im, acts, **_kw: list(acts),
                ),
            ):
                PhotoAgentService(config_path=str(p_f)).batch(
                    BatchRequest(
                        input_dir=str(b_in),
                        output_dir=str(root / f"b19_{tag}"),
                        instruction="gently brighten shadows",
                        gear="none",
                        config_overrides=child_ov,
                    )
                )
            results["batch"] = b_posts
            return results

        hdr = (
            "max_edit_rounds: 1\n"
            "topk_mcts: 1\n"
            "topk_simulation: 1\n"
            "evaluator: {}\n"
            "search:\n"
            "  n_simulations: 1\n"
            "  max_depth: 1\n"
            "  allowed_cost_tiers: [free, cheap, medium, expensive]\n"
            "memory:\n  preset: off\n"
            "orchestration:\n  use_cascade_cache: false\n"
            "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
        )

        with (
            mock.patch.dict("sys.modules", {"openai": fake_oai}),
            tempfile.TemporaryDirectory() as td,
        ):
            root = Path(td)
            in_p = str(root / "in.png")
            src.save(in_p)
            b_in = root / "b_in"
            b_in.mkdir()
            src.save(b_in / "i.png")

            # (a) v19 §2: Simulation-only edits never redirect unchanged execution gateway
            # (both inline parent and external catalog; repeated sim row, whitelist on empty,
            # shadowed generic editors, and active-MCTS sim endpoint override)
            ed_sim_row = (
                "simple_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: sim1\n"
                "exec_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: m1\n"
                "      api_base: https://old.invalid/v1\n"
                "      api_key_env: OLD\n"
                "exec_editor:\n"
                "  enabled_editors: [studio]\n"
                "studio_editor:\n"
                "  api_base: https://new.invalid/v1\n"
                "  api_key_env: NEW\n"
            )
            ed_sim_empty = (
                "simple_editors: []\n"
                "exec_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: m1\n"
                "      api_base: https://old.invalid/v1\n"
                "      api_key_env: OLD\n"
                "exec_editor:\n"
                "  enabled_editors: [studio]\n"
                "studio_editor:\n"
                "  api_base: https://new.invalid/v1\n"
                "  api_key_env: NEW\n"
            )
            cat_rep = root / "cat_v19_rep.yaml"
            cat_rep.write_text(ed_sim_row, encoding="utf-8")
            cat_emp = root / "cat_v19_emp.yaml"
            cat_emp.write_text(ed_sim_empty, encoding="utf-8")

            p_inl_rep = root / "p_v19_inl_rep.yaml"
            p_inl_rep.write_text(
                "use_mcts: false\n"
                + hdr
                + "editor:\n  catalog: null\n"
                + "\n".join("  " + ln for ln in ed_sim_row.splitlines())
                + "\n",
                encoding="utf-8",
            )
            p_cat_rep = root / "p_v19_cat_rep.yaml"
            p_cat_rep.write_text(
                "use_mcts: false\n" + hdr + f"editor:\n  catalog: {cat_rep.name}\n",
                encoding="utf-8",
            )
            p_inl_emp = root / "p_v19_inl_emp.yaml"
            p_inl_emp.write_text(
                "use_mcts: false\n"
                + hdr
                + "editor:\n  catalog: null\n"
                + "\n".join("  " + ln for ln in ed_sim_empty.splitlines())
                + "\n",
                encoding="utf-8",
            )
            p_cat_emp = root / "p_v19_cat_emp.yaml"
            p_cat_emp.write_text(
                "use_mcts: false\n" + hdr + f"editor:\n  catalog: {cat_emp.name}\n",
                encoding="utf-8",
            )

            ov_repeat = {
                "editor": {
                    "simple_editors": [
                        {
                            "name": "studio",
                            "model_type": "ark_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {"model": "sim1"},
                        }
                    ]
                }
            }
            ov_whitelist = {"editor": {"simple_editor": {"enabled_editors": ["studio"]}}}
            ov_shadow_gen = {
                "editor": {
                    "editors": [
                        {
                            "name": "studio",
                            "model_type": "ark_image",
                            "op_strengths": ["semantic_edit"],
                        }
                    ]
                }
            }
            for tag, pf, ov in (
                ("inl_rep", p_inl_rep, ov_repeat),
                ("cat_rep", p_cat_rep, ov_repeat),
                ("inl_wl", p_inl_emp, ov_whitelist),
                ("cat_wl", p_cat_emp, ov_whitelist),
                ("inl_sh", p_inl_rep, ov_shadow_gen),
                ("cat_sh", p_cat_rep, ov_shadow_gen),
            ):
                for mode, posts in _run_all_4(root, td, b_in, in_p, pf, ov, tag).items():
                    self.assertGreaterEqual(len(posts), 1, (tag, mode))
                    for url, auth, model_id in posts:
                        self.assertTrue(url.startswith("https://new.invalid/v1/"), (tag, mode, url))
                        self.assertEqual(auth, "Bearer new-key", (tag, mode))
                        self.assertEqual(model_id, "m1", (tag, mode))

            # Active-MCTS sim-only override: sim uses sim.invalid, exec keeps new.invalid
            ov_active_sim = {
                "use_mcts": True,
                "editor": {
                    "simple_editor": {"enabled_editors": ["studio"]},
                    "simple_editors": [
                        {
                            "name": "studio",
                            "model_type": "ark_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {
                                "model": "sim2",
                                "api_base": "https://sim.invalid/v1",
                                "api_key_env": "SIM",
                            },
                        }
                    ],
                },
            }
            for tag, pf in (("inl_act_sim", p_inl_rep), ("cat_act_sim", p_cat_rep)):
                for mode, posts in _run_all_4(root, td, b_in, in_p, pf, ov_active_sim, tag).items():
                    self.assertGreaterEqual(len(posts), 2, (tag, mode))
                    self.assertTrue(
                        any(
                            u.startswith("https://sim.invalid/v1/")
                            and a == "Bearer sim-key"
                            and m == "sim2"
                            for u, a, m in posts
                        ),
                        (tag, mode, posts),
                    )
                    self.assertTrue(
                        any(
                            u.startswith("https://new.invalid/v1/")
                            and a == "Bearer new-key"
                            and m == "m1"
                            for u, a, m in posts
                        ),
                        (tag, mode, posts),
                    )
                    self.assertFalse(any("old.invalid" in u for u, _, _ in posts), (tag, mode))

            # (b) v19 §3: Ignored generic editors row never suppresses borrowed-row sanitization
            for rt_tag, rt_yaml in (
                ("regmod", "      region: cn\n      model: retired\n"),
                ("oldgw", "      api_base: https://old.invalid/v1\n      api_key_env: OLD\n"),
            ):
                p_gen = root / f"p_v19_gen_{rt_tag}.yaml"
                p_gen.write_text(
                    "use_mcts: true\n"
                    + hdr
                    + "editor:\n"
                    "  catalog: null\n"
                    "  simple_editors: []\n"
                    "  simple_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    studio_editor:\n"
                    + rt_yaml
                    + "  exec_editors:\n"
                    "    - name: studio\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "      api_config:\n"
                    "        model: prior\n",
                    encoding="utf-8",
                )
                ov_gen_intl = {
                    "editor": {
                        "editors": [
                            {
                                "name": "studio",
                                "model_type": "dashscope_image",
                                "op_strengths": ["semantic_edit"],
                            }
                        ],
                        "exec_editors": [
                            {
                                "name": "studio",
                                "model_type": "dashscope_image",
                                "op_strengths": ["semantic_edit"],
                                "api_config": {"model": "m1", "region": "intl"},
                            }
                        ],
                    }
                }
                for mode, posts in _run_all_4(
                    root, td, b_in, in_p, p_gen, ov_gen_intl, f"gen_{rt_tag}_intl"
                ).items():
                    self.assertGreaterEqual(len(posts), 2, (rt_tag, mode))
                    for url, auth, model_id in posts:
                        self.assertIn("dashscope-intl.aliyuncs.com", url, (rt_tag, mode, url))
                        self.assertEqual(auth, "Bearer syn-ds-env", (rt_tag, mode))
                        self.assertEqual(model_id, "m1", (rt_tag, mode))

            p_gen_bad = root / "p_v19_gen_regmod.yaml"
            for idx, bad_r in enumerate((False, 0, [], {}, "eu-typo")):
                ov_gen_bad = {
                    "editor": {
                        "editors": [
                            {
                                "name": "studio",
                                "model_type": "dashscope_image",
                                "op_strengths": ["semantic_edit"],
                            }
                        ],
                        "exec_editors": [
                            {
                                "name": "studio",
                                "model_type": "dashscope_image",
                                "op_strengths": ["semantic_edit"],
                                "api_config": {"model": "m1", "region": bad_r},
                            }
                        ],
                    }
                }
                for mode, posts in _run_all_4(
                    root, td, b_in, in_p, p_gen_bad, ov_gen_bad, f"gen_bad_{idx}"
                ).items():
                    self.assertEqual(posts, [], (bad_r, mode))

            # (c) v19 §4: Explicit region override clears inherited URL aliases (api_base/base_url)
            for url_key in ("api_base", "base_url"):
                p_url = root / f"p_v19_url_{url_key}.yaml"
                p_url.write_text(
                    "use_mcts: true\n"
                    + hdr
                    + "editor:\n"
                    "  catalog: null\n"
                    "  simple_editors:\n"
                    "    - name: studio\n"
                    "      model_type: dashscope_image\n"
                    "      op_strengths: [semantic_edit]\n"
                    "  simple_editor:\n"
                    "    enabled_editors: [studio]\n"
                    "    studio_editor:\n"
                    f"      {url_key}: https://dashscope.aliyuncs.com\n",
                    encoding="utf-8",
                )
                ov_reg_url = {
                    "editor": {
                        "simple_editors": [],
                        "simple_editor": {"studio_editor": {"region": "intl"}},
                        "exec_editors": [
                            {
                                "name": "studio",
                                "model_type": "dashscope_image",
                                "op_strengths": ["semantic_edit"],
                                "api_config": {"model": "m1", "region": "intl"},
                            }
                        ],
                    }
                }
                for mode, posts in _run_all_4(
                    root, td, b_in, in_p, p_url, ov_reg_url, f"reg_{url_key}"
                ).items():
                    self.assertGreaterEqual(len(posts), 2, (url_key, mode))
                    for url, auth, model_id in posts:
                        self.assertIn("dashscope-intl.aliyuncs.com", url, (url_key, mode, url))
                        self.assertEqual(auth, "Bearer syn-ds-env", (url_key, mode))
                        self.assertEqual(model_id, "m1", (url_key, mode))

    def test_v20_cross_provider_flat_strip_multilevel_catalog_shadowed_and_repeated_borrow(self):
        """v20 counterexamples: cross-provider isolation, 3-level flat precedence, catalog
        nested preservation, shadowed generic catalog lists, and repeated borrowed rows."""
        import base64
        import io

        import yaml as _yaml

        from photoagent.service import BatchRequest, EditRequest, PhotoAgentService
        from photoagent.sub_agents.evaluation import CombinedQualityEvaluator
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        src = Image.new("RGB", (48, 48), (35, 75, 115))
        cand = Image.new("RGB", (48, 48), (50, 90, 130))
        buf = io.BytesIO()
        cand.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        def _fake_post(log):
            def _post(url, headers=None, json=None, **_kw):
                log.append(
                    (
                        url,
                        (headers or {}).get("Authorization", ""),
                        (json or {}).get("model") if isinstance(json, dict) else None,
                    )
                )
                r = mock.MagicMock(status_code=200)
                if "dashscope" in url:
                    r.json.return_value = {
                        "output": {
                            "choices": [
                                {
                                    "message": {
                                        "content": [
                                            {"image": f"data:image/png;base64,{b64_png}"}
                                        ]
                                    }
                                }
                            ]
                        }
                    }
                else:
                    r.json.return_value = {"data": [{"b64_json": b64_png}]}
                return r

            return _post

        class _FakeOpenAI:
            def __init__(self, **_kw):
                self.chat = self
                self.completions = self

            def create(self, **_kw):
                return mock.MagicMock(
                    choices=[
                        mock.MagicMock(
                            message=mock.MagicMock(content='{"steps": []}'),
                            finish_reason="stop",
                        )
                    ],
                    usage=mock.MagicMock(prompt_tokens=1, completion_tokens=1),
                )

        fake_oai = mock.MagicMock()
        fake_oai.OpenAI.side_effect = _FakeOpenAI

        ev_mcts = CombinedQualityEvaluator(
            {
                "use_clip": False,
                "use_aesthetic": False,
                "use_imagereward": False,
                "use_brisque": False,
                "ugc": {"enabled": False},
                "pairwise": {"enable": False},
                "realism": {"enable": False},
                "preference": {"enable": False},
                "style_consistency": {"enable": False},
            }
        )
        ev_mcts.score = lambda im, **_k: {
            "overall_score": 0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60,
            "aesthetic_score": 0.60,
            "quality_available": True,
            "comparable_score": (
                0.50 if im.convert("RGB").tobytes() == src.tobytes() else 0.60
            ),
        }

        base_env = {
            "OPENAI_API_KEY": "syn-oai-env",
            "ARK_API_KEY": "syn-ark-env",
            "DASHSCOPE_API_KEY": "syn-ds-env",
            "OLD": "old-key",
            "NEW": "new-key",
            "THIRD": "third-key",
            "SIM": "sim-key",
        }
        one_step = [
            {
                "prompt": "gently brighten shadows",
                "description": "gently brighten shadows",
                "op_type": "semantic_edit",
                "metadata": {},
            }
        ]

        def _run_all_4(root, td, b_in, in_p, p_f, child_ov, tag):
            c_f = root / f"c_v20_{tag}.yaml"
            c_f.write_text(
                f"extends: {p_f.name}\n" + _yaml.safe_dump(child_ov, sort_keys=False),
                encoding="utf-8",
            )
            results = {}
            for mode, sp, sov, rov in (
                ("yaml", str(c_f), None, None),
                ("py", str(p_f), child_ov, None),
                ("req", str(p_f), None, child_ov),
            ):
                posts = []
                with (
                    mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                    mock.patch("requests.post", side_effect=_fake_post(posts)),
                    mock.patch(
                        "photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts
                    ),
                    mock.patch.object(
                        VLMInstructionGenerator, "plan_atomic_steps", return_value=one_step
                    ),
                    mock.patch.object(
                        VLMInstructionGenerator,
                        "rank_actions",
                        lambda _s, _im, acts, **_kw: list(acts),
                    ),
                ):
                    PhotoAgentService(config_path=sp, config_overrides=sov).edit(
                        EditRequest(
                            input_path=in_p,
                            output_path=str(root / f"o20_{tag}_{mode}.png"),
                            prompt="gently brighten shadows",
                            gear="none",
                            config_overrides=rov,
                        )
                    )
                results[mode] = posts
            b_posts = []
            with (
                mock.patch.dict(os.environ, {**base_env, "PHOTOAGENT_HOME": td}, clear=True),
                mock.patch("requests.post", side_effect=_fake_post(b_posts)),
                mock.patch("photoagent.agent.CombinedQualityEvaluator", return_value=ev_mcts),
                mock.patch.object(
                    VLMInstructionGenerator, "plan_atomic_steps", return_value=one_step
                ),
                mock.patch.object(
                    VLMInstructionGenerator,
                    "rank_actions",
                    lambda _s, _im, acts, **_kw: list(acts),
                ),
            ):
                PhotoAgentService(config_path=str(p_f)).batch(
                    BatchRequest(
                        input_dir=str(b_in),
                        output_dir=str(root / f"b20_{tag}"),
                        instruction="gently brighten shadows",
                        gear="none",
                        config_overrides=child_ov,
                    )
                )
            results["batch"] = b_posts
            return results

        hdr = (
            "max_edit_rounds: 1\n"
            "topk_mcts: 1\n"
            "topk_simulation: 1\n"
            "evaluator: {}\n"
            "search:\n"
            "  n_simulations: 1\n"
            "  max_depth: 1\n"
            "  allowed_cost_tiers: [free, cheap, medium, expensive]\n"
            "memory:\n  preset: off\n"
            "orchestration:\n  use_cascade_cache: false\n"
            "perceiver:\n  provider: openai\n  api_key: syn-oai-env\n"
        )

        with (
            mock.patch.dict("sys.modules", {"openai": fake_oai}),
            tempfile.TemporaryDirectory() as td,
        ):
            root = Path(td)
            in_p = str(root / "in.png")
            src.save(in_p)
            b_in = root / "b_in"
            b_in.mkdir()
            src.save(b_in / "i.png")

            # (a) v20 §2: Cross-provider flat credential never leaks DashScope -> Ark
            ed_xprov = (
                "exec_editors:\n"
                "  - name: studio\n"
                "    model_type: dashscope_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: ds1\n"
                "simple_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: sim1\n"
                "studio_editor:\n"
                "  api_key: ds-only-lit\n"
            )
            cat_xp = root / "cat_v20_xp.yaml"
            cat_xp.write_text(ed_xprov, encoding="utf-8")
            p_xp_inl = root / "p_v20_xp_inl.yaml"
            p_xp_inl.write_text(
                "use_mcts: false\n"
                + hdr
                + "editor:\n  catalog: null\n"
                + "\n".join("  " + ln for ln in ed_xprov.splitlines())
                + "\n",
                encoding="utf-8",
            )
            p_xp_cat = root / "p_v20_xp_cat.yaml"
            p_xp_cat.write_text(
                "use_mcts: false\n" + hdr + f"editor:\n  catalog: {cat_xp.name}\n",
                encoding="utf-8",
            )
            ov_xp_child = {
                "use_mcts": True,
                "editor": {
                    "exec_editors": [
                        {
                            "name": "studio",
                            "model_type": "dashscope_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {"model": "ds2", "region": "intl"},
                        }
                    ]
                },
            }
            for tag, pf in (("xp_inl", p_xp_inl), ("xp_cat", p_xp_cat)):
                for mode, posts in _run_all_4(root, td, b_in, in_p, pf, ov_xp_child, tag).items():
                    self.assertGreaterEqual(len(posts), 2, (tag, mode))
                    self.assertFalse(
                        any(a == "Bearer ds-only-lit" for _, a, _ in posts), (tag, mode, posts)
                    )
                    self.assertTrue(
                        any(
                            "volces.com" in u and a == "Bearer syn-ark-env" and m == "sim1"
                            for u, a, m in posts
                        ),
                        (tag, mode, posts),
                    )
                    self.assertTrue(
                        any(
                            "dashscope-intl.aliyuncs.com" in u
                            and a == "Bearer syn-ds-env"
                            and m == "ds2"
                            for u, a, m in posts
                        ),
                        (tag, mode, posts),
                    )

            # (b) v20 §3: 3-level chain keeps flat precedence so final region override wins
            ed_3lvl = (
                "exec_editors:\n"
                "  - name: studio\n"
                "    model_type: dashscope_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: m1\n"
                "simple_editors:\n"
                "  - name: studio\n"
                "    model_type: dashscope_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: s1\n"
            )
            cat_3lvl = root / "cat_v20_3lvl.yaml"
            cat_3lvl.write_text(ed_3lvl, encoding="utf-8")
            p_3_inl = root / "p_v20_3_inl.yaml"
            p_3_inl.write_text(
                "use_mcts: false\n"
                + hdr
                + "editor:\n  catalog: null\n"
                + "\n".join("  " + ln for ln in ed_3lvl.splitlines())
                + "\n  studio_editor:\n"
                "    api_base: https://old.invalid/v1\n"
                "    api_key_env: OLD\n",
                encoding="utf-8",
            )
            p_3_cat = root / "p_v20_3_cat.yaml"
            p_3_cat.write_text(
                "use_mcts: false\n"
                + hdr
                + f"editor:\n  catalog: {cat_3lvl.name}\n"
                "  studio_editor:\n"
                "    api_base: https://old.invalid/v1\n"
                "    api_key_env: OLD\n",
                encoding="utf-8",
            )
            inter_ov = {
                "editor": {
                    "simple_editors": [
                        {
                            "name": "studio",
                            "model_type": "dashscope_image",
                            "op_strengths": ["semantic_edit"],
                            "api_config": {"model": "s2", "region": "cn"},
                        }
                    ]
                }
            }
            for tag, pf in (("3inl", p_3_inl), ("3cat", p_3_cat)):
                inter_f = root / f"inter_v20_{tag}.yaml"
                inter_f.write_text(
                    f"extends: {pf.name}\n" + _yaml.safe_dump(inter_ov, sort_keys=False),
                    encoding="utf-8",
                )
                ov_intl = {"editor": {"studio_editor": {"region": "intl"}}}
                for mode, posts in _run_all_4(
                    root, td, b_in, in_p, inter_f, ov_intl, f"{tag}_intl"
                ).items():
                    self.assertGreaterEqual(len(posts), 1, (tag, mode))
                    for url, auth, model_id in posts:
                        self.assertIn("dashscope-intl.aliyuncs.com", url, (tag, mode, url))
                        self.assertEqual(auth, "Bearer syn-ds-env", (tag, mode))
                        self.assertEqual(model_id, "m1", (tag, mode))
                for idx, bad_r in enumerate((False, 0, [], {}, "eu-typo")):
                    ov_bad = {"editor": {"studio_editor": {"region": bad_r}}}
                    for mode, posts in _run_all_4(
                        root, td, b_in, in_p, inter_f, ov_bad, f"{tag}_bad_{idx}"
                    ).items():
                        self.assertEqual(posts, [], (tag, bad_r, mode))

            # (c) v20 §4: Catalog runtime-block preservation (both variants, active/inactive MCTS)
            cat_v4_1 = root / "cat_v20_v4_1.yaml"
            cat_v4_1.write_text(
                "exec_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: m1\n"
                "      api_base: https://old.invalid/v1\n"
                "      api_key_env: OLD\n"
                "simple_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: s1\n"
                "exec_editor:\n"
                "  enabled_editors: [studio]\n"
                "  studio_editor:\n"
                "    model: m_nested\n"
                "studio_editor:\n"
                "  api_base: https://new.invalid/v1\n"
                "  api_key_env: NEW\n",
                encoding="utf-8",
            )
            cat_v4_2 = root / "cat_v20_v4_2.yaml"
            cat_v4_2.write_text(
                "exec_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: m1\n"
                "      api_base: https://old.invalid/v1\n"
                "      api_key_env: OLD\n"
                "simple_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: s1\n"
                "exec_editor:\n"
                "  enabled_editors: [studio]\n"
                "  studio_editor:\n"
                "    api_base: https://third.invalid/v1\n"
                "    api_key_env: THIRD\n",
                encoding="utf-8",
            )
            for use_m in (False, True):
                p_v4_1 = root / f"p_v20_v4_1_{use_m}.yaml"
                p_v4_1.write_text(
                    f"use_mcts: {'true' if use_m else 'false'}\n"
                    + hdr
                    + f"editor:\n  catalog: {cat_v4_1.name}\n",
                    encoding="utf-8",
                )
                p_v4_2 = root / f"p_v20_v4_2_{use_m}.yaml"
                p_v4_2.write_text(
                    f"use_mcts: {'true' if use_m else 'false'}\n"
                    + hdr
                    + f"editor:\n  catalog: {cat_v4_2.name}\n"
                    "  studio_editor:\n"
                    "    api_base: https://new.invalid/v1\n"
                    "    api_key_env: NEW\n",
                    encoding="utf-8",
                )
                ov_sim_rep = {
                    "editor": {
                        "simple_editors": [
                            {
                                "name": "studio",
                                "model_type": "ark_image",
                                "op_strengths": ["semantic_edit"],
                                "api_config": {
                                    "model": "s2",
                                    "api_base": "https://sim.invalid/v1",
                                    "api_key_env": "SIM",
                                },
                            }
                        ]
                    }
                }
                for mode, posts in _run_all_4(
                    root, td, b_in, in_p, p_v4_1, ov_sim_rep, f"v4_1_{use_m}"
                ).items():
                    self.assertTrue(
                        any(
                            u.startswith("https://new.invalid/v1/")
                            and a == "Bearer new-key"
                            and m == "m_nested"
                            for u, a, m in posts
                        ),
                        (use_m, mode, posts),
                    )
                    self.assertFalse(any("old.invalid" in u for u, _, _ in posts), (use_m, mode))
                for mode, posts in _run_all_4(
                    root, td, b_in, in_p, p_v4_2, ov_sim_rep, f"v4_2_{use_m}"
                ).items():
                    self.assertTrue(
                        any(
                            u.startswith("https://third.invalid/v1/")
                            and a == "Bearer third-key"
                            and m == "m1"
                            for u, a, m in posts
                        ),
                        (use_m, mode, posts),
                    )
                    self.assertFalse(any("old.invalid" in u for u, _, _ in posts), (use_m, mode))

            # (d) v20 §5: Shadowed generic editors list never redirects catalog execution
            cat_v5 = root / "cat_v20_v5.yaml"
            cat_v5.write_text(
                "exec_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: m1\n"
                "      api_base: https://old.invalid/v1\n"
                "      api_key_env: OLD\n"
                "simple_editors:\n"
                "  - name: studio\n"
                "    model_type: ark_image\n"
                "    op_strengths: [semantic_edit]\n"
                "    api_config:\n"
                "      model: s1\n"
                "exec_editor:\n"
                "  enabled_editors: [studio]\n",
                encoding="utf-8",
            )
            for use_m in (False, True):
                p_v5 = root / f"p_v20_v5_{use_m}.yaml"
                p_v5.write_text(
                    f"use_mcts: {'true' if use_m else 'false'}\n"
                    + hdr
                    + f"editor:\n  catalog: {cat_v5.name}\n"
                    "  studio_editor:\n"
                    "    api_base: https://new.invalid/v1\n"
                    "    api_key_env: NEW\n",
                    encoding="utf-8",
                )
                for g_tag, g_list in (
                    ("empty", []),
                    (
                        "nonempty",
                        [
                            {
                                "name": "studio",
                                "model_type": "ark_image",
                                "op_strengths": ["semantic_edit"],
                            }
                        ],
                    ),
                ):
                    for mode, posts in _run_all_4(
                        root, td, b_in, in_p, p_v5, {"editor": {"editors": g_list}},
                        f"v5_{use_m}_{g_tag}",
                    ).items():
                        self.assertGreaterEqual(len(posts), 1, (use_m, g_tag, mode))
                        for url, auth, _ in posts:
                            self.assertTrue(
                                url.startswith("https://new.invalid/v1/"),
                                (use_m, g_tag, mode, url),
                            )
                            self.assertEqual(auth, "Bearer new-key", (use_m, g_tag, mode))

            # (e) v20 §6: Repeated borrowed execution profile sanitizes BOTH sim and exec
            for idx, req_reg in enumerate(("intl", False, 0, [], {}, "eu-typo")):
                p_v6 = root / f"p_v20_v6_{idx}.yaml"
                exec_row = {
                    "name": "studio",
                    "model_type": "dashscope_image",
                    "op_strengths": ["semantic_edit"],
                    "api_config": {"model": "m1", "region": req_reg},
                }
                p_v6_doc = {
                    "use_mcts": True,
                    "max_edit_rounds": 1,
                    "topk_mcts": 1,
                    "topk_simulation": 1,
                    "evaluator": {},
                    "search": {
                        "n_simulations": 1,
                        "max_depth": 1,
                        "allowed_cost_tiers": ["free", "cheap", "medium", "expensive"],
                    },
                    "memory": {"preset": "off"},
                    "orchestration": {"use_cascade_cache": False},
                    "perceiver": {"provider": "openai", "api_key": "syn-oai-env"},
                    "editor": {
                        "catalog": None,
                        "simple_editors": [],
                        "simple_editor": {"enabled_editors": ["studio"]},
                        "exec_editors": [exec_row],
                        "studio_editor": {
                            "api_base": "https://old.invalid/v1",
                            "api_key_env": "OLD",
                        },
                    },
                }
                p_v6.write_text(_yaml.safe_dump(p_v6_doc, sort_keys=False), encoding="utf-8")
                ov_v6 = {"editor": {"exec_editors": [exec_row]}}
                for mode, posts in _run_all_4(
                    root, td, b_in, in_p, p_v6, ov_v6, f"v6_{idx}"
                ).items():
                    if req_reg == "intl":
                        self.assertGreaterEqual(len(posts), 2, (mode, posts))
                        for url, auth, model_id in posts:
                            self.assertIn("dashscope-intl.aliyuncs.com", url, (mode, url))
                            self.assertEqual(auth, "Bearer syn-ds-env", mode)
                            self.assertEqual(model_id, "m1", mode)
                    else:
                        self.assertEqual(posts, [], (req_reg, mode, posts))


if __name__ == "__main__":
    unittest.main()
