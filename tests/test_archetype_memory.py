"""ArchetypeMemory rebuild / match / compact guidance / editor boosts."""

import os
import tempfile
import unittest

from photoagent.sub_agents.memory import ArchetypeMemory


def _fake_episode(
    *,
    category: str = "urban",
    initial_overall: float = 0.55,
    improvement: float = 0.04,
    instructions=None,
    editors=None,
    scene: str = "night street lamp trees",
):
    instrs = instructions or [
        "Crop to improve framing",
        "Enhance streetlight glow gently",
    ]
    eds = editors or [None] * len(instrs)
    traj = []
    for t, ed in zip(instrs, eds):
        step = {"instruction": t, "accepted": True}
        if ed:
            step["editor_tool"] = ed
        traj.append(step)
    return {
        "image_category": category,
        "initial_score": initial_overall,
        "total_improvement": improvement,
        "scene_description": scene,
        "quality_profile": {
            "initial_overall": initial_overall,
            "initial_aesthetic": 0.45,
            "initial_clip": 0.6,
        },
        "edit_trajectory": traj,
        "successful_instructions": [
            {"instruction": t, **({"editor_tool": ed} if ed else {})}
            for t, ed in zip(instrs, eds)
        ],
    }


class TestArchetypeMemory(unittest.TestCase):
    def test_rebuild_match_and_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "archetype_memory.json")
            mem = ArchetypeMemory(path, rebuild_interval=30)
            episodes = [
                _fake_episode(improvement=0.05),
                _fake_episode(improvement=0.03),
                _fake_episode(improvement=0.06),
                _fake_episode(
                    improvement=-0.02,
                    instructions=["Over-saturate sky aggressively"],
                ),
                _fake_episode(improvement=0.04),
            ]
            mem.rebuild(episodes)
            self.assertGreaterEqual(len(mem.archetypes), 1)
            label = mem.archetypes[0].get("label", "")
            for stop in ("the", "with", "and"):
                self.assertNotIn(f" {stop} ", f" {label} ")
                self.assertFalse(label.startswith(f"{stop},"))

            matched = mem.find_matching_archetype(
                "urban",
                0.55,
                quality_profile={
                    "initial_overall": 0.55,
                    "initial_aesthetic": 0.45,
                    "initial_clip": 0.6,
                },
                scene_description="night street lamp trees",
            )
            self.assertIsNotNone(matched)
            text = mem.build_guidance_text(matched)
            self.assertIn("Archetype", text)
            self.assertTrue(
                "Best editing recipes" in text or "Avoid" in text
            )
            compact = mem.build_compact_guidance_text(matched)
            self.assertTrue(compact)
            self.assertLessEqual(len(compact), 320)
            self.assertIn("Archetype", compact)

            boosts = mem.infer_editor_boosts(matched)
            self.assertIn("geom_crop", boosts)

            mem.save()
            self.assertTrue(os.path.isfile(path))

            mem2 = ArchetypeMemory(path, rebuild_interval=30)
            self.assertGreaterEqual(len(mem2.archetypes), 1)

    def test_stopwords_filtered_and_general_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = ArchetypeMemory(os.path.join(tmp, "a.json"))
            episodes = []
            for _ in range(3):
                episodes.append(
                    _fake_episode(
                        category="general",
                        scene="the cat with the and dog in the room",
                        instructions=["Remove clutter near subject"],
                        editors=["nano_banana_2"],
                    )
                )
            for _ in range(3):
                episodes.append(
                    _fake_episode(
                        category="general",
                        scene="the night street with neon and cars",
                        instructions=["Crop to improve framing"],
                        editors=["geom_crop"],
                    )
                )
            mem.rebuild(episodes)
            self.assertGreaterEqual(len(mem.archetypes), 1)
            keys = {a.get("group_key") for a in mem.archetypes}
            # general should split into coarse buckets (portrait/indoor vs night/street)
            self.assertTrue(
                any(
                    "portrait" in k or "indoor" in k or "night" in k or "street" in k for k in keys
                ),
                keys,
            )
            for a in mem.archetypes:
                label = a.get("label", "")
                kws = a.get("scene_keywords") or []
                self.assertNotIn("the", kws)
                self.assertNotIn("with", kws)
                self.assertNotIn("and", kws)
                self.assertNotRegex(label, r"\bthe\b")

    def test_infer_boosts_prefer_real_editors(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = ArchetypeMemory(os.path.join(tmp, "b.json"))
            episodes = [
                _fake_episode(
                    improvement=0.08,
                    instructions=["Remove the dark car", "Enhance blue hour tones"],
                    editors=["nano_banana_2", "flux2"],
                )
                for _ in range(5)
            ]
            mem.rebuild(episodes)
            matched = mem.find_matching_archetype(
                "urban",
                0.55,
                scene_description="night street lamp trees",
            )
            self.assertIsNotNone(matched)
            boosts = mem.infer_editor_boosts(matched)
            self.assertIn("nano_banana_2", boosts)
            # empiric path should dominate keyword geom_crop monopoly
            self.assertGreaterEqual(
                boosts.get("nano_banana_2", 0), boosts.get("geom_crop", 0)
            )

    def test_no_match_pure_general_without_keywords(self):
        with tempfile.TemporaryDirectory() as tmp:
            mem = ArchetypeMemory(os.path.join(tmp, "c.json"))
            mem.archetypes = [
                {
                    "label": "medium_general (blah)",
                    "group_key": "medium_quality_general",
                    "count": 120,
                    "centroid_quality": {"initial_overall": 0.55},
                    "scene_keywords": [],
                    "best_recipes": [],
                    "worst_recipes": [],
                    "avg_improvement": 0.01,
                }
            ]
            self.assertIsNone(
                mem.find_matching_archetype("general", 0.55, scene_description="")
            )

    def test_split_group_key_and_no_false_substring(self):
        tier, cat = ArchetypeMemory._split_group_key("medium_quality_urban_night")
        self.assertEqual(tier, "medium_quality")
        self.assertEqual(cat, "urban_night")

        with tempfile.TemporaryDirectory() as tmp:
            mem = ArchetypeMemory(os.path.join(tmp, "a.json"))
            mem.archetypes = [
                {
                    "label": "x",
                    "group_key": "medium_quality_urban",
                    "count": 5,
                    "centroid_quality": {"initial_overall": 0.55},
                    "best_recipes": [],
                    "worst_recipes": [],
                    "avg_improvement": 0.01,
                }
            ]
            # category "ban" must not match via substring of "urban"
            self.assertIsNone(mem.find_matching_archetype("ban", 0.55))
            self.assertIsNotNone(mem.find_matching_archetype("urban", 0.55))

    def test_no_match_when_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty_arch.json")
            mem = ArchetypeMemory(path, rebuild_interval=30)
            self.assertIsNone(
                mem.find_matching_archetype("general", 0.5)
            )
            self.assertEqual(mem.build_guidance_text({}), "")
            self.assertEqual(mem.build_compact_guidance_text({}), "")
            self.assertEqual(mem.infer_editor_boosts({}), {})

    def test_ensure_fresh_rebuilds_stopword_labels(self):
        class _FakeEpisodic:
            def __init__(self, eps):
                self._eps = eps

            def snapshot_episodes(self):
                return list(self._eps)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "stale.json")
            mem = ArchetypeMemory(path)
            mem.archetypes = [
                {
                    "label": "medium_general (the, with, and)",
                    "group_key": "medium_quality_general",
                    "count": 120,
                    "scene_keywords": ["the", "with", "and"],
                    "centroid_quality": {"initial_overall": 0.55},
                    "best_recipes": [],
                    "worst_recipes": [],
                    "avg_improvement": 0.01,
                }
            ]
            mem._schema_version = 1
            mem.save()
            self.assertTrue(mem.labels_look_stale())
            self.assertTrue(mem.needs_full_rebuild())

            episodes = [
                _fake_episode(
                    category="general",
                    scene="night street neon lamps",
                    editors=["nano_banana_2"],
                )
                for _ in range(5)
            ]
            self.assertTrue(mem.ensure_fresh(_FakeEpisodic(episodes)))
            self.assertEqual(mem._schema_version, ArchetypeMemory._SCHEMA_VERSION)
            self.assertFalse(mem.labels_look_stale())
            for a in mem.archetypes:
                self.assertNotIn("the", a.get("scene_keywords") or [])
                self.assertNotRegex(a.get("label", ""), r"\bthe\b")

    def test_fast_prompt_includes_archetype_hint(self):
        from photoagent.sub_agents.instruction import VLMInstructionGenerator

        gen = VLMInstructionGenerator.__new__(VLMInstructionGenerator)
        prompt = VLMInstructionGenerator._build_atomic_plan_prompt(
            gen,
            user_prompt="beautify",
            perceiver_hint=None,
            archetype_guidance=(
                "Archetype (medium urban): Prefer: Crop framing -> Soft light. "
                + ("x" * 400)
            ),
        )
        self.assertIn("Archetype hint:", prompt)
        # truncated in fast prompt
        for line in prompt.splitlines():
            if line.startswith("Archetype hint:"):
                self.assertLessEqual(len(line), len("Archetype hint: ") + 320)


if __name__ == "__main__":
    unittest.main()
