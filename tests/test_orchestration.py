"""编排辅助：评分融合、Edit Graph 重排、收尾 Critic."""

import unittest
from unittest.mock import MagicMock

from PIL import Image

from photoagent.sub_agents.orchestration import (
    blend_scalar_and_judge,
    reorder_steps_via_edit_graph,
    run_end_critic_score,
)


class TestOrchestration(unittest.TestCase):
    def test_blend_scalar_and_judge(self):
        detail = {"overall_score": 0.5, "instruction_score": 0.9}
        blended = blend_scalar_and_judge(detail, judge_vote_weight=0.5)
        self.assertAlmostEqual(blended, 0.7, places=3)

    def test_reorder_steps_disabled(self):
        steps = [{"prompt": "a"}, {"prompt": "b"}]
        self.assertEqual(
            reorder_steps_via_edit_graph(steps, enabled=False),
            steps,
        )

    def test_end_critic_score_mock(self):
        ev = MagicMock()
        ev.score.return_value = {
            "overall_score": 0.82,
            "reasoning": "good edit",
        }
        img = Image.new("RGB", (8, 8), color=(128, 128, 128))
        meta = run_end_critic_score(
            ev,
            before_image=img,
            after_image=img,
            user_goal="brighten",
            instruction="increase brightness",
        )
        self.assertAlmostEqual(float(meta["critic_score"]), 0.82, places=3)
        self.assertIn("good", meta["critique"])


if __name__ == "__main__":
    unittest.main()
