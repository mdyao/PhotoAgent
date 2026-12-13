"""Dual-tool path uses IntelligentRouter top-k, not legacy tool_selector."""

import unittest
from unittest.mock import MagicMock

from PIL import Image

from photoagent.sub_agents.hybrid_editor import HybridImageEditor


class TestDualRouter(unittest.TestCase):
    def test_collect_router_topk_uses_router_not_tool_selector(self):
        editor = HybridImageEditor.__new__(HybridImageEditor)
        img = Image.new("RGB", (8, 8))
        editor.router = MagicMock()
        editor.router.infer_op_type.return_value = "semantic_edit"
        editor.router.route_topk.return_value = ["flux2", "gemini_pro"]
        editor._routing_mode = "balanced"
        editor._is_api_allowed = lambda: True
        editor._get_available_model_names = lambda allow_api=True: ["flux2", "gemini_pro"]
        editor._get_display_name = lambda name: name
        editor._fallback_name = "flux2"
        editor._edit_with_model = MagicMock(return_value=img.copy())
        editor.tool_selector = MagicMock()

        action = {"prompt": "test edit"}
        results = editor.collect_router_topk_edits(
            img, action, image_analysis={"op_type": "semantic_edit"}, k=2
        )

        self.assertEqual(len(results), 2)
        editor.router.route_topk.assert_called_once()
        editor.tool_selector.select_tool.assert_not_called()
        self.assertEqual(editor._edit_with_model.call_count, 2)


if __name__ == "__main__":
    unittest.main()
