"""Agent 配置加载与编排开关解析（不初始化重型模型）."""

import os
import unittest
from copy import deepcopy

import yaml


def _merge_root_into_editor_config(editor_cfg, root_cfg):
    """与 src.agent.merge_root_into_editor_config 相同逻辑（避免拉起重依赖）。"""
    out = deepcopy(editor_cfg)
    for key in ("routing", "search"):
        if key not in root_cfg or root_cfg[key] is None:
            continue
        sub = out.get(key)
        if not isinstance(sub, dict):
            sub = {}
        out[key] = {**sub, **deepcopy(root_cfg[key])}
    return out


class TestAgentConfig(unittest.TestCase):
    def test_default_yaml_parses(self):
        root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "multimodal_config.yaml")
        )
        self.assertTrue(os.path.isfile(root))
        with open(root, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        orch = cfg.get("orchestration") or {}
        self.assertIn("use_end_critic_sidecar", orch)
        routing = cfg.get("routing") or {}
        self.assertIn("text_edit_preferred", routing)

    def test_merge_root_routing(self):
        editor = {"fallback_editor": "flux2"}
        root = {
            "routing": {
                "mode": "quality",
                "text_edit_preferred": ["gemini_pro"],
            }
        }
        merged = _merge_root_into_editor_config(editor, root)
        self.assertEqual(merged["routing"]["mode"], "quality")
        self.assertEqual(merged["routing"]["text_edit_preferred"], ["gemini_pro"])


if __name__ == "__main__":
    unittest.main()
