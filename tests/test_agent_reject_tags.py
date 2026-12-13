"""Structured reject tags for reporting."""

import unittest

from photoagent.agent import SimpleImageEditingAgent


class TestAgentRejectTags(unittest.TestCase):
    def test_classifies_threshold_and_region_failures(self):
        tags = SimpleImageEditingAgent._structured_reject_tags(
            "未通过: overall 主准入未满足: overall_score(Δ=+0.0010≤0.0140)",
            {"failed_regions": [{"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}]},
        )
        self.assertIn("below_overall_threshold", tags)
        self.assertIn("instruction_mismatch", tags)

    def test_classifies_noop(self):
        tags = SimpleImageEditingAgent._structured_reject_tags(
            "edit_noop: 输出与输入无可见像素变化",
            {},
        )
        self.assertEqual(tags, ["noop_like_output"])


if __name__ == "__main__":
    unittest.main()
