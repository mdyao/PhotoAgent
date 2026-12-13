from __future__ import annotations

import unittest

from photoagent.sub_agents.evaluation_fusion import (
    blend_weighted_scores,
    build_combined_score_result,
    redistribute_ugc_weight,
    resolve_combined_weights,
    resolve_min_improvement_config,
)


class TestEvaluationFusion(unittest.TestCase):
    def test_resolve_combined_weights_new_format(self):
        weights = resolve_combined_weights(
            {
                "clip": 0.18,
                "aesthetic": 0.20,
                "imagereward": 0.18,
                "ugc": 0.12,
                "brisque": 0.16,
                "instruction": 0.06,
            },
            {},
        )

        self.assertAlmostEqual(weights["weight_clip"], 0.18)
        self.assertAlmostEqual(weights["weight_ugc"], 0.12)
        self.assertAlmostEqual(weights["weight_instruction"], 0.06)
        self.assertAlmostEqual(weights["weight_local"], 0.78)

    def test_resolve_combined_weights_legacy_format(self):
        weights = resolve_combined_weights(
            {"local": 2.0, "ugc": 0.5, "instruction": 0.1},
            {
                "clip_weight": 0.1,
                "aesthetic_weight": 0.3,
                "imagereward_weight": 0.2,
                "brisque_weight": 0.4,
            },
        )

        self.assertAlmostEqual(weights["weight_clip"], 0.2)
        self.assertAlmostEqual(weights["weight_aesthetic"], 0.6)
        self.assertAlmostEqual(weights["weight_imagereward"], 0.4)
        self.assertAlmostEqual(weights["weight_brisque"], 0.8)
        self.assertAlmostEqual(weights["weight_ugc"], 0.5)
        self.assertAlmostEqual(weights["weight_local"], 2.0)

    def test_redistribute_ugc_weight_only_to_enabled_local_scores(self):
        updated = redistribute_ugc_weight(
            {
                "weight_clip": 0.2,
                "weight_aesthetic": 0.3,
                "weight_imagereward": 0.0,
                "weight_brisque": 0.5,
                "weight_ugc": 0.4,
                "weight_instruction": 0.1,
                "weight_dino": 0.0,
                "weight_arcface": 0.0,
                "weight_realism": 0.0,
                "weight_preference": 0.0,
                "weight_style": 0.0,
                "weight_local": 1.1,
            },
            {
                "weight_clip": True,
                "weight_aesthetic": False,
                "weight_imagereward": False,
                "weight_brisque": True,
            },
        )

        self.assertAlmostEqual(updated["weight_clip"], 0.2 + 0.4 * (0.2 / 0.7))
        self.assertAlmostEqual(updated["weight_brisque"], 0.5 + 0.4 * (0.5 / 0.7))
        self.assertAlmostEqual(updated["weight_aesthetic"], 0.3)
        self.assertAlmostEqual(updated["weight_ugc"], 0.0)

    def test_blend_weighted_scores(self):
        combined = blend_weighted_scores(
            {
                "weight_clip": 0.6,
                "weight_aesthetic": 0.8,
                "weight_brisque": 0.9,
            },
            {
                "weight_clip": 1.0,
                "weight_aesthetic": 2.0,
                "weight_brisque": 1.0,
            },
        )

        self.assertAlmostEqual(combined, (0.6 + 1.6 + 0.9) / 4.0)

    def test_build_combined_score_result(self):
        result = build_combined_score_result(
            combined=0.66,
            weights={
                "weight_clip": 0.1,
                "weight_aesthetic": 0.2,
                "weight_imagereward": 0.3,
                "weight_brisque": 0.0,
                "weight_ugc": 0.4,
                "weight_instruction": 0.2,
                "weight_dino": 0.0,
                "weight_arcface": 0.0,
                "weight_realism": 0.0,
                "weight_preference": 0.0,
                "weight_style": 0.0,
            },
            component_scores={
                "instruction_follow_score": 0.9,
                "dino_cos_score": 0.5,
                "arcface_sim_score": 1.0,
                "realism_score": 0.5,
                "preference_score": 0.5,
                "style_consistency_score": 0.5,
            },
            failed_regions=[{"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}],
            local_scores={"clip_score": 0.5, "aesthetic_score": 0.7},
            ugc_scores={"rating": 3.5, "overall_score": 0.625, "evaluation_time": 1.2},
            judge_vote_weight=0.25,
        )

        self.assertAlmostEqual(result["overall_score"], 0.66)
        self.assertAlmostEqual(result["ugc_score"], 0.625)
        self.assertAlmostEqual(result["selection_score"], 0.75 * 0.66 + 0.25 * 0.9)
        self.assertEqual(len(result["failed_regions"]), 1)

    def test_resolve_min_improvement_config(self):
        thresholds, margin = resolve_min_improvement_config(
            {
                "min_improvement": {
                    "overall": 0.01,
                    "clip": 0.02,
                    "aesthetic": None,
                    "overall_margin": 0.03,
                }
            }
        )

        self.assertEqual(thresholds, {"overall_score": 0.01, "clip_score": 0.02})
        self.assertAlmostEqual(margin, 0.03)


if __name__ == "__main__":
    unittest.main()
