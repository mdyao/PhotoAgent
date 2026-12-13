"""Bold/vivid candidate ranking and empty-plan content force."""

import unittest
from unittest.mock import MagicMock

from PIL import Image

from photoagent.agent import SimpleImageEditingAgent
from photoagent.sub_agents.search import MCTSNode


def _cand(action, mean_score, detail=None):
    child = MagicMock()
    return (child, action, mean_score, None, [mean_score], detail or {"overall_score": mean_score})


class TestGearCandidateRanking(unittest.TestCase):
    def setUp(self):
        self.agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
        self.agent._session_gear = "bold"
        self.agent._session_accepted_content = False
        self.agent._judge_vote_weight = 0.0

    def test_bold_prefers_weaker_non_crop_over_crop(self):
        crop = {
            "instruction_type": "composition",
            "operation_type": "layout_adjust",
            "description": "Crop to tighten composition",
            "metadata": {"selected_editor": "geom_crop"},
        }
        remove = {
            "instruction_type": "object_remove",
            "operation_type": "object_remove",
            "description": "Remove the pedestrians on the right",
            "metadata": {"selected_editor": "layered"},
        }
        ranked = self.agent._rank_candidates_for_gear(
            [_cand(crop, 0.90), _cand(remove, 0.55)]
        )
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0][1]["instruction_type"], "object_remove")

    def test_bold_structural_boost_over_look(self):
        remove = {
            "instruction_type": "object_remove",
            "description": "Remove pedestrians",
            "metadata": {"selected_editor": "layered"},
        }
        look = {
            "instruction_type": "illumination_change",
            "description": "Enhance rim light",
            "metadata": {"selected_editor": "flux2"},
        }
        ranked = self.agent._rank_candidates_for_gear(
            [_cand(look, 0.58), _cand(remove, 0.55)]
        )
        # 未接受内容前：有结构候选则只保留结构池
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0][1]["instruction_type"], "object_remove")

    def test_remove_mislabel_not_crop_and_is_structural(self):
        mis = {
            "instruction_type": "composition",
            "operation_type": "composition",
            "description": "Remove the utility pole and power lines in the background",
            "metadata": {"preferred_editor": "geom_crop"},
        }
        self.assertFalse(self.agent._action_is_crop(mis))
        self.assertTrue(self.agent._action_is_structural(mis))
        self.assertTrue(self.agent._retarget_remove_mislabel(mis))
        self.assertEqual(mis["instruction_type"], "object_remove")
        self.assertEqual(mis["metadata"]["preferred_editor"], "nano_banana_2")

    def test_bold_ranks_remove_mislabel_over_look(self):
        mis = {
            "instruction_type": "composition",
            "description": "Remove the traffic cone on the right",
            "metadata": {"preferred_editor": "geom_crop"},
        }
        look = {
            "instruction_type": "illumination_change",
            "description": "Enhance cinematic rim lighting",
            "metadata": {"selected_editor": "flux"},
        }
        ranked = self.agent._rank_candidates_for_gear(
            [_cand(look, 0.9), _cand(mis, 0.5)]
        )
        self.assertEqual(len(ranked), 1)
        self.assertTrue(
            self.agent._is_remove_intent_prompt(ranked[0][1]["description"])
        )

    def test_bold_soft_accept_rejects_look_before_content(self):
        action = {
            "instruction_type": "illumination_change",
            "description": "Enhance rim light",
        }
        ok, _ = self.agent._gear_soft_accept(
            gain_ok=False,
            gain_reason="overall 主准入未满足",
            deltas={"overall_score": 0.05},
            cand_detail={"dino_cos_score": 0.9},
            action=action,
        )
        self.assertFalse(ok)

    def test_identity_breaking_pose_detected(self):
        self.assertTrue(
            self.agent._is_identity_breaking_pose_prompt(
                "Adjust pose with a more expressive facial expression"
            )
        )
        self.assertTrue(
            self.agent._is_identity_breaking_pose_prompt(
                "Turn her around to face the camera"
            )
        )
        self.assertFalse(
            self.agent._is_identity_breaking_pose_prompt(
                "Adjust limbs/stance; back-to-camera stays back-to-camera"
            )
        )

    def test_invent_people_detected(self):
        self.assertTrue(
            self.agent._is_invent_people_prompt("Add distant figures on the rocks")
        )
        self.assertFalse(
            self.agent._is_invent_people_prompt("Remove distant figures on the rocks")
        )
        self.assertFalse(
            self.agent._is_invent_people_prompt("Add a subtle bird in flight")
        )

    def test_bold_allows_crop_when_only_crop(self):
        crop = {
            "instruction_type": "composition",
            "description": "Crop tighter",
            "metadata": {"selected_editor": "geom_crop"},
        }
        ranked = self.agent._rank_candidates_for_gear([_cand(crop, 0.7)])
        self.assertEqual(len(ranked), 1)
        self.assertTrue(self.agent._action_is_crop(ranked[0][1]))

    def test_bold_soft_accept_near_zero_remove(self):
        action = {
            "instruction_type": "object_remove",
            "operation_type": "object_remove",
            "description": "Remove pedestrians on the right",
        }
        ok, reason = self.agent._gear_soft_accept(
            gain_ok=False,
            gain_reason="overall 主准入未满足",
            deltas={"overall_score": -0.002},
            cand_detail={"dino_cos_score": 0.85},
            action=action,
        )
        self.assertTrue(ok)
        self.assertIn("soft_accept", reason)

    def test_bold_soft_accept_rejects_near_zero_pose(self):
        action = {
            "instruction_type": "semantic_edit",
            "operation_type": "semantic_edit",
            "description": (
                "Adjust the main subject's pose or gesture to feel more dynamic"
            ),
        }
        ok, _ = self.agent._gear_soft_accept(
            gain_ok=False,
            gain_reason="overall 主准入未满足",
            deltas={"overall_score": 0.0},
            cand_detail={"dino_cos_score": 0.95},
            action=action,
        )
        self.assertFalse(ok)

    def test_bold_soft_accept_rejects_motion_blur(self):
        action = {
            "instruction_type": "semantic_edit",
            "operation_type": "semantic_edit",
            "description": "Add subtle motion blur to the sleeve to enhance dynamism",
        }
        ok, _ = self.agent._gear_soft_accept(
            gain_ok=False,
            gain_reason="overall 主准入未满足",
            deltas={"overall_score": 0.05},
            cand_detail={"dino_cos_score": 0.9},
            action=action,
        )
        self.assertFalse(ok)

    def test_bold_soft_accept_blocks_second_pose(self):
        self.agent._session_accepted_pose = True
        action = {
            "instruction_type": "semantic_edit",
            "description": "Adjust the main subject's pose to feel more dynamic",
        }
        ok, _ = self.agent._gear_soft_accept(
            gain_ok=False,
            gain_reason="overall 主准入未满足",
            deltas={"overall_score": 0.05},
            cand_detail={"dino_cos_score": 0.9},
            action=action,
        )
        self.assertFalse(ok)

    def test_motion_blur_not_structural(self):
        action = {
            "instruction_type": "semantic_edit",
            "description": "Add subtle motion blur to the hair",
        }
        self.assertFalse(self.agent._action_is_structural(action))
        pose = {
            "instruction_type": "semantic_edit",
            "description": "Adjust the main subject's pose to feel more dynamic",
        }
        self.assertTrue(self.agent._action_is_structural(pose))

    def test_bold_soft_accept_still_blocks_crop(self):
        action = {
            "instruction_type": "composition",
            "operation_type": "layout_adjust",
            "description": "Crop tighter",
        }
        ok, _ = self.agent._gear_soft_accept(
            gain_ok=False,
            gain_reason="overall 主准入未满足",
            deltas={"overall_score": 0.05},
            cand_detail={"dino_cos_score": 0.9},
            action=action,
        )
        self.assertFalse(ok)

    def test_bold_allows_crop_after_content_accepted(self):
        self.agent._session_accepted_content = True
        crop = {
            "instruction_type": "composition",
            "description": "Crop tighter",
            "metadata": {"selected_editor": "geom_crop"},
        }
        remove = {
            "instruction_type": "object_remove",
            "description": "Remove clutter",
            "metadata": {"selected_editor": "layered"},
        }
        ranked = self.agent._rank_candidates_for_gear(
            [_cand(crop, 0.90), _cand(remove, 0.55)]
        )
        self.assertEqual(ranked[0][1]["instruction_type"], "composition")

    def test_vivid_penalizes_crop_but_keeps_both(self):
        self.agent._session_gear = "vivid"
        self.agent._session_accepted_content = False
        crop = {
            "instruction_type": "composition",
            "description": "Crop tighter",
            "metadata": {"selected_editor": "geom_crop"},
        }
        remove = {
            "instruction_type": "object_remove",
            "description": "Remove clutter",
            "metadata": {"selected_editor": "layered"},
        }
        ranked = self.agent._rank_candidates_for_gear(
            [_cand(crop, 0.57), _cand(remove, 0.55)]
        )
        # vivid 未接受内容前结构池只留 remove
        self.assertEqual(ranked[0][1]["instruction_type"], "object_remove")

    def test_vivid_rejects_pose_soft_accept(self):
        self.agent._session_gear = "vivid"
        action = {
            "instruction_type": "semantic_edit",
            "description": (
                "Adjust the main subject's pose or gesture to feel more dynamic"
            ),
        }
        ok, _ = self.agent._gear_soft_accept(
            gain_ok=False,
            gain_reason="overall 主准入未满足",
            deltas={"overall_score": 0.05},
            cand_detail={"dino_cos_score": 0.9},
            action=action,
        )
        self.assertFalse(ok)

    def test_facing_lock_pose_not_remove_intent(self):
        prompt = (
            "If a clear human main subject is already visible, adjust only their "
            "limbs/stance; back-to-camera stays back-to-camera"
        )
        self.assertFalse(self.agent._is_remove_intent_prompt(prompt))
        mis = {
            "instruction_type": "object_remove",
            "description": prompt,
            "metadata": {},
        }
        self.agent._retarget_remove_mislabel(mis)
        self.assertEqual(mis["instruction_type"], "semantic_edit")

    def test_standard_unchanged_picks_highest(self):
        self.agent._session_gear = "standard"
        crop = {
            "instruction_type": "composition",
            "description": "Crop tighter",
            "metadata": {"selected_editor": "geom_crop"},
        }
        remove = {
            "instruction_type": "object_remove",
            "description": "Remove clutter",
            "metadata": {"selected_editor": "layered"},
        }
        ranked = self.agent._rank_candidates_for_gear(
            [_cand(crop, 0.90), _cand(remove, 0.55)]
        )
        self.assertEqual(ranked[0][1]["instruction_type"], "composition")

    def test_force_content_plan_skips_crop(self):
        img = Image.new("RGB", (32, 32), color=(10, 20, 30))
        actions = [
            {
                "instruction_type": "composition",
                "description": "Crop",
                "metadata": {"selected_editor": "geom_crop"},
            },
            {
                "instruction_type": "object_remove",
                "description": "Remove people",
                "metadata": {"selected_editor": "layered"},
            },
            {
                "instruction_type": "illumination_change",
                "description": "Add rim light",
                "metadata": {"selected_editor": "flux2"},
            },
        ]
        nodes = self.agent._force_content_plan_nodes(img, actions, top_k=2)
        self.assertEqual(len(nodes), 2)
        self.assertTrue(all(isinstance(n, MCTSNode) for n in nodes))
        types = [n.action["instruction_type"] for n in nodes]
        self.assertNotIn("composition", types)
        self.assertEqual(types[0], "object_remove")

    def test_force_content_plan_empty_when_only_crop(self):
        img = Image.new("RGB", (32, 32), color=(10, 20, 30))
        actions = [
            {
                "instruction_type": "composition",
                "description": "Crop",
                "metadata": {"selected_editor": "geom_crop"},
            },
        ]
        nodes = self.agent._force_content_plan_nodes(img, actions, top_k=2)
        self.assertEqual(nodes, [])


if __name__ == "__main__":
    unittest.main()
