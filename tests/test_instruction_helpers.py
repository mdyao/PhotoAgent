from __future__ import annotations

import unittest

from photoagent.sub_agents.instruction_config import (
    perceiver_model_id,
    resolve_perceiver_config,
    validate_perceiver_config,
)
from photoagent.sub_agents.instruction_strategy import (
    get_strategy_guidance,
    update_strategy_library,
)


class TestInstructionConfigHelpers(unittest.TestCase):
    def test_resolve_and_validate_openai_compat_perceiver(self):
        root = {
            "perceiver": {
                "transport": "openai_compat",
                "backend": "openai_compat_chat",
                "model_id": "gpt-4.1-mini",
                "api_base": "http://localhost:8000/v1",
            }
        }
        cfg = resolve_perceiver_config(root)

        self.assertEqual(perceiver_model_id(cfg), "gpt-4.1-mini")
        self.assertEqual(
            validate_perceiver_config(cfg),
            ("openai_compat", "openai_compat_chat", "gpt-4.1-mini"),
        )


class TestInstructionStrategyHelpers(unittest.TestCase):
    def test_update_and_guidance_keep_quality_conditioned_stats(self):
        strategies = {}

        update_strategy_library(
            strategies,
            "composition",
            "crop to improve framing",
            True,
            0.12,
            {"clip": 0.03},
            initial_overall=0.3,
        )
        update_strategy_library(
            strategies,
            "composition",
            "rebalance subject placement",
            False,
            -0.02,
            {"clip": -0.01},
            initial_overall=0.3,
        )

        guidance = get_strategy_guidance(
            strategies,
            "composition",
            current_quality_tier="low_quality",
        )

        self.assertIn("历史", guidance)
        self.assertIn("clip=", guidance)
        self.assertIn("成功率", guidance)


if __name__ == "__main__":
    unittest.main()
