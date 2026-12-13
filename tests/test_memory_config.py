"""memory.preset profiles and CLI helpers."""

import os
import unittest

from photoagent.sub_agents.memory_config import (
    apply_memory_preset,
    deep_merge_dict,
    memory_store_paths,
    normalize_agent_config,
)


class TestMemoryConfig(unittest.TestCase):
    def test_preset_minimal_disables_long_term(self):
        cfg = {"memory": {"preset": "minimal", "task": {"strategy_path": "x.json"}}}
        apply_memory_preset(cfg)
        mem = cfg["memory"]
        self.assertEqual(mem["preset"], "minimal")
        self.assertEqual(mem["max_history_rounds"], 3)
        self.assertFalse(mem["task"]["enable"])
        self.assertFalse(mem["episodic"]["enable"])
        self.assertEqual(mem["task"]["strategy_path"], "x.json")

    def test_preset_learning_enables_core(self):
        cfg = {"memory": {"preset": "learning"}}
        apply_memory_preset(cfg)
        mem = cfg["memory"]
        self.assertTrue(mem["task"]["enable"])
        self.assertTrue(mem["episodic"]["enable"])
        self.assertTrue(mem["archetype"]["enable"])

    def test_user_enable_overrides_preset(self):
        cfg = {
            "memory": {
                "preset": "off",
                "editor": {"enable": True, "path": "custom/editor.json"},
            }
        }
        apply_memory_preset(cfg)
        self.assertTrue(cfg["memory"]["editor"]["enable"])
        self.assertEqual(cfg["memory"]["editor"]["path"], "custom/editor.json")

    def test_deep_merge_nested(self):
        base = {"a": {"b": 1, "c": 2}}
        out = deep_merge_dict(base, {"a": {"c": 9}})
        self.assertEqual(out["a"]["b"], 1)
        self.assertEqual(out["a"]["c"], 9)

    def test_reflexion_disabled_without_planner(self):
        cfg = {"planner": {"enable": False}, "reflexion": {"enable": True}}
        normalize_agent_config(cfg)
        self.assertFalse(cfg["reflexion"]["enable"])

    def test_memory_store_paths_respects_enable(self):
        cfg = {
            "memory": {
                "preset": "learning",
                "task": {"strategy_path": "data/memory/strategy_library.json"},
                "episodic": {"path": "data/memory/episodic_memory.json"},
            }
        }
        apply_memory_preset(cfg)
        paths = memory_store_paths(cfg, base_dir="/proj")
        self.assertTrue(any(p.endswith("strategy_library.json") for p in paths))
        self.assertTrue(any(p.endswith("episodic_memory.json") for p in paths))

    def test_default_yaml_has_memory_preset(self):
        root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "multimodal_config.yaml")
        )
        import yaml

        with open(root, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        self.assertIn("preset", raw.get("memory") or {})


if __name__ == "__main__":
    unittest.main()
