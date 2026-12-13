from __future__ import annotations

import unittest

from photoagent.session_result import build_edit_session_result


class TestSessionResult(unittest.TestCase):
    def test_build_edit_session_result(self):
        result = build_edit_session_result(
            method="mcts_plan_execute",
            initial_score=0.4,
            final_score=0.6,
            total_improvement=0.2,
            edit_history=[{"score_after": 0.6, "best_effort": True}],
            session_exit_kind="completed",
            current_image="image-object",
            output_path="out.png",
            tool_stats={"editor": {"geom_crop": 1}},
            reject_reason_tags_seen=["noop_like_output", "noop_like_output"],
            last_executed_candidate={"reject_reason": "too weak"},
            oom_stats={
                "vlm_oom_degraded": True,
                "vlm_oom_degrade_count": 2,
                "vlm_oom_events": ["x"],
            },
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["method"], "mcts_plan_execute")
        self.assertEqual(result["last_round_score_after"], 0.6)
        self.assertTrue(result["best_effort_applied"])
        self.assertEqual(result["reject_reason_tags"], ["noop_like_output"])
        self.assertEqual(result["last_reject_reason"], "too weak")
        self.assertTrue(result["vlm_oom_degraded"])
        self.assertEqual(result["vlm_oom_degrade_count"], 2)


if __name__ == "__main__":
    unittest.main()
