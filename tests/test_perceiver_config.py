"""Perceiver transport/backend validation (no GPU)."""

import os
import unittest
from unittest.mock import patch

from photoagent.sub_agents.instruction import VLMInstructionGenerator
from photoagent.sub_agents.instruction_config import (
    OFFICIAL_OPENAI_API_BASE,
    perceiver_model_id,
    resolve_perceiver_api_base,
    resolve_perceiver_config,
    validate_perceiver_config,
)


class TestPerceiverConfig(unittest.TestCase):
    def test_local_qwen3(self):
        t, b, m = validate_perceiver_config(
            {
                "transport": "local",
                "backend": "qwen3_vl",
                "model_id": "Qwen/Qwen3-VL-8B-Thinking",
            }
        )
        self.assertEqual(t, "local")
        self.assertEqual(b, "qwen3_vl")
        self.assertIn("Qwen3-VL", m)

    def test_openai_compat_allows_missing_api_base(self):
        t, b, m = validate_perceiver_config(
            {
                "transport": "openai_compat",
                "backend": "openai_compat_chat",
                "model_id": "gpt-4o-mini",
            }
        )
        self.assertEqual(t, "openai_compat")
        self.assertEqual(b, "openai_compat_chat")
        self.assertEqual(m, "gpt-4o-mini")

    def test_openai_compat_base_defaults_to_official(self):
        with patch.dict(os.environ, {"OPENAI_API_BASE": ""}, clear=False):
            self.assertEqual(
                resolve_perceiver_api_base({"transport": "openai_compat"}),
                OFFICIAL_OPENAI_API_BASE,
            )

    def test_api_transport_without_model_uses_provider_default(self):
        with patch.dict(os.environ, {"OPENAI_PLANNER_MODEL": ""}, clear=False):
            self.assertEqual(
                perceiver_model_id(
                    {
                        "transport": "openai_compat",
                        "model_id": "env:OPENAI_PLANNER_MODEL",
                    }
                ),
                "",  # empty -> photoagent.providers picks the provider's default model
            )

    def test_openai_compat_ok(self):
        t, b, m = validate_perceiver_config(
            {
                "transport": "openai_compat",
                "backend": "openai_compat_chat",
                "model_id": "gpt-4o-mini",
                "api_base": "https://api.openai.com/v1",
            }
        )
        self.assertEqual(t, "openai_compat")
        self.assertEqual(b, "openai_compat_chat")
        self.assertEqual(m, "gpt-4o-mini")

    def test_mismatched_transport_backend(self):
        with self.assertRaises(ValueError):
            validate_perceiver_config(
                {
                    "transport": "local",
                    "backend": "openai_compat_chat",
                    "model_id": "Qwen/Qwen3-VL-8B-Instruct",
                }
            )

    def test_resolve_does_not_merge_planner(self):
        cfg = {
            "planner": {"llm_model": "should-not-leak"},
            "perceiver": {
                "transport": "local",
                "backend": "qwen3_vl",
                "model_id": "Qwen/Qwen3-VL-8B-Instruct",
            },
        }
        p = resolve_perceiver_config(cfg)
        self.assertNotIn("llm_model", p)
        self.assertEqual(perceiver_model_id(p), "Qwen/Qwen3-VL-8B-Instruct")

    def test_missing_perceiver(self):
        with self.assertRaises(ValueError):
            resolve_perceiver_config({})


class TestPlanningMode(unittest.TestCase):
    def _proxy(self, cfg):
        obj = VLMInstructionGenerator.__new__(VLMInstructionGenerator)
        obj.config = cfg
        return obj

    def test_fast_default(self):
        g = self._proxy({})
        self.assertEqual(g._planning_mode(), "fast")
        self.assertTrue(g._use_fast_planning())

    def test_thorough(self):
        g = self._proxy({"planning_mode": "thorough"})
        self.assertEqual(g._planning_mode(), "thorough")
        self.assertFalse(g._use_fast_planning())

    def test_legacy_keys_map_to_thorough(self):
        g = self._proxy({"planning_disable_thinking": False})
        self.assertEqual(g._planning_mode(), "thorough")


if __name__ == "__main__":
    unittest.main()
