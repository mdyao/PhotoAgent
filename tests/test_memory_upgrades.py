"""Regression tests for Tier 1 memory fixes and Tier 2 UserPreferenceMemory."""

from __future__ import annotations

import importlib
import io
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from PIL import Image

from photoagent.agent import SimpleImageEditingAgent
from photoagent.cli import main as cli_main
from photoagent.sub_agents.instruction import VLMInstructionGenerator
from photoagent.sub_agents.instruction_strategy import (
    get_strategy_guidance,
    update_strategy_library,
)
from photoagent.sub_agents.memory import (
    ArchetypeMemory,
    EpisodicMemory,
    _qp_embedding_vector,
    _quality_profile_similarity,
)
from photoagent.sub_agents.memory_config import apply_memory_preset, memory_store_paths
from photoagent.sub_agents.model_performance_memory import (
    ModelPerformanceMemory,
    canonical_op_type,
)
from photoagent.sub_agents.user_preference_memory import UserPreferenceMemory

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestTier1CoreMemoryFixes(unittest.TestCase):
    def test_episodic_similarity_and_faiss_vector_ignore_non_numeric_and_none(self):
        qp_a = {
            "initial_overall": 0.55,
            "initial_aesthetic": 0.42,
            "initial_clip": None,
            "weakest_dimension": "aesthetic",
        }
        qp_b = {
            "initial_overall": 0.58,
            "initial_aesthetic": 0.45,
            "initial_clip": 0.61,
            "weakest_dimension": "clip",
        }
        sim = _quality_profile_similarity(qp_a, qp_b)
        self.assertGreater(sim, 0.9)
        self.assertLessEqual(sim, 1.0)

        vec = _qp_embedding_vector(qp_a)
        self.assertEqual(len(vec), 5)
        self.assertTrue(all(isinstance(float(x), float) and float(x) == float(x) for x in vec))

        with tempfile.TemporaryDirectory() as td:
            ep = EpisodicMemory(os.path.join(td, "ep.json"))
            ep.record_episode(
                {
                    "image_category": "portrait",
                    "scene_description": "portrait in warm indoor cafe",
                    "quality_profile": qp_a,
                    "initial_score": 0.55,
                    "final_score": 0.68,
                    "total_improvement": 0.13,
                    "successful_instructions": [{"instruction": "Lift face shadows gently"}],
                }
            )
            hits = ep.retrieve_similar(
                "portrait",
                0.57,
                quality_profile=qp_b,
                scene_description="portrait in cafe",
                top_k=2,
            )
            self.assertEqual(len(hits), 1)

    def test_archetype_persists_counter_blocks_cross_scene_and_filters_negative_recipes(self):
        with tempfile.TemporaryDirectory() as td:
            ep_path = os.path.join(td, "ep.json")
            arch_path = os.path.join(td, "arch.json")
            ep = EpisodicMemory(ep_path)
            for _ in range(5):
                ep.record_episode(
                    {
                        "image_category": "portrait",
                        "scene_description": "studio portrait woman",
                        "initial_score": 0.55,
                        "total_improvement": -0.05,
                        "quality_profile": {"initial_overall": 0.55},
                        "successful_instructions": [
                            {"instruction": "Aggressive neon cast"}
                        ],
                    }
                )
            ep.save()

            # Cold-start builds initially, then subsequent runs persist _episodes_since_rebuild
            a1 = ArchetypeMemory(arch_path, rebuild_interval=2)
            a1.rebuild(ep.snapshot_episodes())
            a1.save()
            a1.maybe_rebuild(ep)
            a2 = ArchetypeMemory(arch_path, rebuild_interval=2)
            self.assertEqual(a2._episodes_since_rebuild, 1)
            rebuilt = a2.maybe_rebuild(ep)
            self.assertTrue(rebuilt)
            self.assertGreaterEqual(len(a2.archetypes), 1)
            # Negative-gain recipes must never appear in best_recipes
            for arch in a2.archetypes:
                for rec in arch.get("best_recipes") or []:
                    self.assertGreater(rec.get("avg_gain", 0), 0.0)

            # Concrete cross-scene mismatch (landscape -> portrait) must be blocked
            self.assertIsNone(
                a2.find_matching_archetype(
                    "landscape",
                    0.55,
                    scene_description="mountain sunset lake",
                )
            )

    def test_model_perf_op_alias_raw_attempts_rollback_and_clear_in_memory(self):
        self.assertEqual(canonical_op_type("composition"), "layout_adjust")
        self.assertEqual(canonical_op_type("framing"), "layout_adjust")
        self.assertEqual(canonical_op_type("tone"), "color_grade")

        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "mp.json")
            mp = ModelPerformanceMemory(save_path=path)
            # Record 3 successes under "composition" -> must unlock history under "layout_adjust"
            for _ in range(3):
                mp.record("geom_crop", "composition", "urban", 0.08, True)
            mp.save()

            rate = mp.get_success_rate("geom_crop", "layout_adjust", "urban")
            self.assertGreater(rate, 0.85)

            # Rollback reverses a falsely credited accepted round
            before_succ = mp._data["geom_crop"]["layout_adjust"]["urban"]["successes"]
            mp.record_rollback("geom_crop", "composition", "urban", 0.08)
            after_succ = mp._data["geom_crop"]["layout_adjust"]["urban"]["successes"]
            self.assertLess(after_succ, before_succ)
            mp.save()

            # Reloaded from disk preserves raw_attempts & rollback
            mp2 = ModelPerformanceMemory(save_path=path)
            self.assertLess(
                mp2._data["geom_crop"]["layout_adjust"]["urban"]["successes"],
                before_succ,
            )

            mp2.clear_in_memory()
            self.assertEqual(
                mp2.get_success_rate("geom_crop", "layout_adjust", "urban"),
                0.5,
            )

    def test_visual_reflection_dedup_and_max_images(self):
        img_orig = Image.new("RGB", (32, 32), (20, 30, 40))
        img_r1 = Image.new("RGB", (32, 32), (80, 90, 100))
        img_r2 = Image.new("RGB", (32, 32), (140, 150, 160))

        # Round 2 immediately after Round 1: history[-1]["image_after"] == current_image
        hist = [{"image_before": img_orig, "image_after": img_r1.copy()}]
        imgs = VLMInstructionGenerator._select_visual_reflection_images(
            hist, img_r1, max_visual_images=3
        )
        self.assertEqual(len(imgs), 2)
        self.assertEqual(imgs[0].getpixel((0, 0)), (20, 30, 40))
        self.assertEqual(imgs[1].getpixel((0, 0)), (80, 90, 100))

        # max_visual_images=0 disables visual reflection completely
        imgs_zero = VLMInstructionGenerator._select_visual_reflection_images(
            hist, img_r1, max_visual_images=0
        )
        self.assertEqual(len(imgs_zero), 1)
        self.assertIs(imgs_zero[0], img_r1)

        # max_visual_images=1 caps history count strictly to 1
        hist2 = [
            {"image_before": img_orig, "image_after": img_r1},
            {"image_before": img_r1, "image_after": img_r2},
        ]
        imgs_one = VLMInstructionGenerator._select_visual_reflection_images(
            hist2, img_r2, max_visual_images=1
        )
        self.assertEqual(len(imgs_one), 2)
        self.assertEqual(imgs_one[0].getpixel((0, 0)), (80, 90, 100))
        self.assertEqual(imgs_one[1].getpixel((0, 0)), (140, 150, 160))

    def test_strategy_beta_smoothing_and_prompt_injection(self):
        strategies: dict = {}
        update_strategy_library(
            strategies, "color_grade", "Warm slightly", True, 0.05, initial_overall=0.4
        )
        # Single sample must NOT trigger 100% guidance
        self.assertIsNone(get_strategy_guidance(strategies, "color_grade"))

        update_strategy_library(
            strategies, "color_grade", "Warm slightly more", True, 0.06, initial_overall=0.4
        )
        g = get_strategy_guidance(strategies, "color_grade")
        self.assertIsNotNone(g)
        self.assertIn("75.0%", g)
        self.assertNotIn("100.0%", g)

        gen = VLMInstructionGenerator.__new__(VLMInstructionGenerator)
        fast_prompt = VLMInstructionGenerator._build_atomic_plan_prompt(
            gen,
            user_prompt="beautify",
            perceiver_hint=None,
            strategy_library={
                "single_sample": {"success_count": 1, "fail_count": 0, "success_rate": 1.0},
                "color_grade": {"success_count": 2, "fail_count": 0, "success_rate": 1.0},
            },
            user_preference_guidance="Keep portrait skin natural without heavy smoothing.",
        )
        self.assertNotIn("single_sample", fast_prompt)
        self.assertIn("color_grade(75%)", fast_prompt)
        self.assertIn("User taste preferences:", fast_prompt)
        self.assertIn("Keep portrait skin natural", fast_prompt)

    def test_agent_multistep_attribution_and_preset_off_clear(self):
        ag = object.__new__(SimpleImageEditingAgent)
        ag.config = {"memory": {"preset": "off"}}
        ag.model_perf_memory = ModelPerformanceMemory()
        ag.planner = mock.MagicMock()
        ag.planner._extract_operation_type = (
            lambda p: "composition" if "crop" in p else "color_grade"
        )
        ag.evaluator = None
        ag.simple_evaluator = None
        ag.mcts_searcher = None

        a1 = {"prompt": "crop edges cleanly", "metadata": {"editor_tool": "geom_crop"}}
        a2 = {"prompt": "warm color grade", "metadata": {"editor_tool": "flux2"}}
        recs = ag._record_model_perf_for_actions(
            [a1, a2],
            fallback_editor="flux2",
            fallback_op="color_grade",
            img_cat="urban",
            real_gain=0.10,
            success=True,
        )
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0][0], "geom_crop")
        self.assertAlmostEqual(recs[0][3], 0.05)
        self.assertEqual(recs[1][0], "flux2")
        self.assertAlmostEqual(recs[1][3], 0.05)

        ag.clear_session()
        self.assertEqual(ag.model_perf_memory._data, {})

    def test_studio_action_memory_allows_complementary_and_not_selected(self):
        studio_dir = str(REPO_ROOT / "studio")
        if studio_dir not in sys.path:
            sys.path.insert(0, studio_dir)
        from research.prompts_and_memory import COLOR, CROP, ActionMemory, ActionSpec

        mem = ActionMemory()
        act_exp = ActionSpec("a1", "color_tone", COLOR, "Adjust exposure", {"exposure": 0.2})
        act_warm = ActionSpec("a2", "color_tone", COLOR, "Warm balance", {"warmth": 12})
        act_rev_exp = ActionSpec("a3", "color_tone", COLOR, "Darken", {"exposure": -0.2})
        act_crop1 = ActionSpec("c1", "recompose", CROP, "Crop 1", {"keep_ratio": 0.9})
        act_crop2 = ActionSpec("c2", "recompose", CROP, "Crop 2", {"keep_ratio": 0.85})
        act_sat = ActionSpec("s1", "color_tone", COLOR, "Boost sat", {"saturation": 10})
        act_sat_more = ActionSpec("s2", "color_tone", COLOR, "Boost sat more", {"saturation": 16})

        mem.record(1, act_exp, 0.5, 0.6, accepted=True, notes="accepted", outcome="accepted")
        # Complementary color_tone param (warmth) MUST be allowed after exposure
        self.assertFalse(mem.has_conflict(act_warm))
        # Reversing exposure MUST be blocked
        self.assertTrue(mem.has_conflict(act_rev_exp))

        # Non-winning positive candidate ("not_selected") must NOT block future rounds
        mem.record(
            1, act_sat, 0.5, 0.57, accepted=False, notes="not selected", outcome="not_selected"
        )
        self.assertFalse(mem.has_conflict(act_sat))
        self.assertFalse(mem.has_conflict(act_sat_more))

        # Rejected direction MUST block same direction at stronger strength
        act_clar = ActionSpec("cl1", "content_enhance", COLOR, "Clarity", {"clarity": 10})
        act_clar2 = ActionSpec("cl2", "content_enhance", COLOR, "Clarity+", {"clarity": 18})
        mem.record(1, act_clar, 0.5, 0.48, accepted=False, notes="reverted", outcome="rejected")
        self.assertTrue(mem.has_conflict(act_clar2))

        # Single-use family (recompose) stays capped at 1
        mem.record(2, act_crop1, 0.6, 0.65, accepted=True, notes="accepted", outcome="accepted")
        self.assertTrue(mem.has_conflict(act_crop2))


class TestTier2UserPreferenceMemoryAndStudioAPI(unittest.TestCase):
    def test_user_preference_core_cli_and_bounded_bonus(self):
        with tempfile.TemporaryDirectory() as td:
            pref_path = os.path.join(td, "user_preferences.json")
            upm = UserPreferenceMemory(pref_path)
            upm.record_feedback(
                "star",
                scene="portrait",
                style="fresh_japanese",
                lut="fuji_clean",
                gear="light",
                editor="flux3_klein",
                adjustments={"temperature": -12, "contrast": -8},
                rejected_siblings=[{"style": "warm_film", "editor": "klein4b"}],
            )
            upm.record_feedback(
                "export",
                scene="portrait",
                style="fresh_japanese",
                lut="fuji_clean",
                editor="flux3_klein",
            )
            note = upm.add_note("Keep portrait skin natural", scene="portrait")
            self.assertIsNotNone(note)
            self.assertTrue(os.path.isfile(pref_path))
            mode = stat.S_IMODE(os.stat(pref_path).st_mode)
            self.assertEqual(mode, 0o600)

            # Reload from disk and verify guidance + bounded tie-breaker
            upm2 = UserPreferenceMemory(pref_path)
            guidance = upm2.format_for_planner(scene="portrait")
            self.assertIn("fresh_japanese", guidance)
            self.assertIn("Keep portrait skin natural", guidance)

            bonus_pos = upm2.candidate_bonus(
                scene="portrait", style="fresh_japanese", lut="fuji_clean", editor="flux3_klein"
            )
            bonus_neg = upm2.candidate_bonus(
                scene="portrait", style="warm_film", editor="klein4b"
            )
            self.assertGreater(bonus_pos, 0.0)
            self.assertLessEqual(bonus_pos, 0.03)
            self.assertLess(bonus_neg, 0.0)
            self.assertGreaterEqual(bonus_neg, -0.03)

            # Pausing disables guidance and zeros tie-breaker
            upm2.set_enabled(False)
            self.assertEqual(upm2.format_for_planner(scene="portrait"), "")
            self.assertEqual(
                upm2.candidate_bonus(scene="portrait", style="fresh_japanese"), 0.0
            )
            upm2.set_enabled(True)
            self.assertTrue(upm2.remove_note(note["id"]))
            upm2.reset()
            self.assertEqual(upm2.snapshot()["total_feedback"], 0)

            # Preset memory_store_paths includes user_preferences in learning, excludes in off
            cfg_on = {"memory": {"preset": "learning"}}
            apply_memory_preset(cfg_on)
            self.assertTrue(
                any(p.endswith("user_preferences.json") for p in memory_store_paths(cfg_on, td))
            )
            cfg_off = {"memory": {"preset": "off"}}
            apply_memory_preset(cfg_off)
            self.assertEqual(memory_store_paths(cfg_off, td), [])

            # CLI `photoagent memory prefer` end-to-end
            with mock.patch.dict(os.environ, {"PHOTOAGENT_HOME": td}):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = cli_main(
                        ["memory", "prefer", "Prefer airy cool highlights", "--scene", "portrait"]
                    )
                self.assertEqual(rc, 0)
                self.assertIn("Added preference rule", buf.getvalue())

                buf2 = io.StringIO()
                with mock.patch("sys.stdout", buf2):
                    rc2 = cli_main(["memory", "prefer", "--list", "--scene", "portrait"])
                self.assertEqual(rc2, 0)
                self.assertIn("Prefer airy cool highlights", buf2.getvalue())

    def test_studio_preferences_api_and_auto_capture(self):
        with tempfile.TemporaryDirectory() as td:
            studio_home = Path(td) / "studio_home"
            env_patch = {
                "PHOTOAGENT_STUDIO_HOME": str(studio_home),
                "PHOTOAGENT_REQUIRE_AUTH": "0",
                "PHOTOAGENT_WEB_HOST": "127.0.0.1",
            }
            with mock.patch.dict(os.environ, env_patch, clear=False):
                for mod_name in ("server", "photoagent_engine", "switch_hub"):
                    sys.modules.pop(mod_name, None)
                studio_dir = str(REPO_ROOT / "studio")
                if studio_dir not in sys.path:
                    sys.path.insert(0, studio_dir)
                import server as studio_server

                importlib.reload(studio_server)
                studio_server.init_db()

                httpd = studio_server.ThreadingHTTPServer(
                    ("127.0.0.1", 0), studio_server.PhotoAgentHandler
                )
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    base = f"http://127.0.0.1:{port}"

                    def _req(method: str, path: str, body: dict | None = None):
                        data = json.dumps(body).encode("utf-8") if body is not None else None
                        headers = {"Content-Type": "application/json"} if data is not None else {}
                        r = urllib.request.Request(
                            f"{base}{path}", data=data, headers=headers, method=method
                        )
                        with urllib.request.urlopen(r, timeout=5) as resp:
                            return resp.status, json.loads(resp.read().decode("utf-8"))

                    st, data = _req("GET", "/api/preferences")
                    self.assertEqual(st, 200)
                    self.assertTrue(data["preferences"]["enabled"])

                    st, created = _req(
                        "POST",
                        "/api/preferences/notes",
                        {"text": "Keep night sky noise-free", "scene": "night"},
                    )
                    self.assertEqual(st, 201)
                    nid = created["note"]["id"]

                    # Create a project + two sibling edited nodes, then star one via /canvas/ops
                    st, proj_resp = _req("POST", "/api/projects", {"name": "Pref Test"})
                    self.assertIn(st, (200, 201))
                    pid = proj_resp["project"]["id"]
                    raw_buf = io.BytesIO()
                    Image.new("RGB", (48, 48), (90, 110, 130)).save(raw_buf, format="PNG")
                    ast = studio_server.save_asset(pid, raw_buf.getvalue(), "a.png")

                    ops_add = [
                        {
                            "op": "add_node",
                            "node": {
                                "id": "node_cand_a",
                                "type": "edit",
                                "title": "Cand A",
                                "x": 100,
                                "y": 100,
                                "asset_id": ast["id"],
                                "parent_id": "node_root",
                                "meta": {
                                    "scene_category": "night",
                                    "style": "moody_night",
                                    "editor": "flux3_klein",
                                },
                            },
                        },
                        {
                            "op": "add_node",
                            "node": {
                                "id": "node_cand_b",
                                "type": "edit",
                                "title": "Cand B",
                                "x": 450,
                                "y": 100,
                                "asset_id": ast["id"],
                                "parent_id": "node_root",
                                "meta": {
                                    "scene_category": "night",
                                    "style": "warm_film",
                                    "editor": "klein4b",
                                },
                            },
                        },
                    ]
                    st, _ = _req("POST", f"/api/projects/{pid}/canvas/ops", {"ops": ops_add})
                    self.assertEqual(st, 200)

                    # Starring Cand A learns positive moody_night + negative sibling warm_film
                    st, _ = _req(
                        "POST",
                        f"/api/projects/{pid}/canvas/ops",
                        {"ops": [{"op": "star_nodes", "stars": {"node_cand_a": True}}]},
                    )
                    self.assertEqual(st, 200)

                    # Exporting Cand A auto-records export signal
                    exp_req = urllib.request.Request(
                        f"{base}/api/export/zip",
                        data=json.dumps({"project_id": pid, "node_ids": ["node_cand_a"]}).encode(
                            "utf-8"
                        ),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(exp_req, timeout=5) as exp_resp:
                        self.assertEqual(exp_resp.status, 200)
                        self.assertGreater(len(exp_resp.read()), 50)

                    st, pref_after = _req("GET", "/api/preferences?scene=night")
                    self.assertEqual(st, 200)
                    self.assertGreaterEqual(pref_after["preferences"]["total_feedback"], 2)
                    night_prof = pref_after["preferences"]["scenes"]["night"]
                    self.assertIn("moody_night", night_prof["preferred_styles"])
                    self.assertIn("warm_film", night_prof["avoided_styles"])
                    self.assertIn("Keep night sky noise-free", pref_after["guidance"])

                    # Toggle, delete note, and reset
                    st, tog = _req("POST", "/api/preferences/toggle", {"enabled": False})
                    self.assertEqual(st, 200)
                    self.assertFalse(tog["preferences"]["enabled"])

                    st, del_r = _req("DELETE", f"/api/preferences/notes/{nid}")
                    self.assertEqual(st, 200)
                    self.assertTrue(del_r["removed"])

                    st, rst = _req("POST", "/api/preferences/reset", {"keep_notes": False})
                    self.assertEqual(st, 200)
                    self.assertEqual(rst["preferences"]["total_feedback"], 0)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    t.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
