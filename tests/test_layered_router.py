"""IntelligentRouter：layered 路由优先注入."""

import unittest
from unittest.mock import MagicMock

from photoagent.sub_agents.editor_registry import ModelCapabilityProfile
from photoagent.sub_agents.intelligent_router import IntelligentRouter, RoutingContext
from photoagent.sub_agents.model_performance_memory import ModelPerformanceMemory


def _layered_profile() -> ModelCapabilityProfile:
    return ModelCapabilityProfile(
        name="layered",
        model_type="layered",
        display_name="Layered",
        op_strengths=["sky_replace", "face_enhance", "local_retouch"],
        image_types=["general"],
        cost_tier="medium",
        quality_tier="high",
        allow_in_search=True,
        api_config={},
    )


class TestLayeredRouter(unittest.TestCase):
    def setUp(self):
        self.registry = MagicMock()
        self.registry.list_all.return_value = [_layered_profile()]
        self.memory = MagicMock(spec=ModelPerformanceMemory)
        self.router = IntelligentRouter(self.registry, self.memory)

        self.layered_adapter = MagicMock()
        self.layered_adapter.is_available.return_value = True
        self.registry.get_adapter.return_value = self.layered_adapter

    def test_prefers_layered_when_region_present(self):
        ctx = RoutingContext(
            action={"region": "sky", "prompt": "replace the sky"},
            image_analysis={"op_type": "sky_replace"},
            available_models=["flux2", "layered"],
        )
        self.assertTrue(self.router.prefers_layered_route(ctx))

    def test_inject_layered_first(self):
        ctx = RoutingContext(
            action={"layers": ["sky"], "prompt": "blue sky"},
            image_analysis={"op_type": "sky_replace"},
            available_models=["flux2", "layered"],
        )
        out = self.router._inject_layered_first(["flux2", "gpt_image2"], ctx)
        self.assertEqual(out[0], "layered")
        self.assertEqual(out[1:], ["flux2", "gpt_image2"])

    def test_no_inject_when_layered_unavailable(self):
        self.layered_adapter.is_available.return_value = False
        ctx = RoutingContext(
            action={"region": "face"},
            image_analysis={"op_type": "face_enhance"},
            available_models=["flux2", "layered"],
        )
        models = ["flux2"]
        self.assertEqual(
            self.router._inject_layered_first(models, ctx),
            models,
        )

    def test_no_inject_without_layered_signal(self):
        ctx = RoutingContext(
            action={"prompt": "adjust sky color to warm sunset"},
            image_analysis={"op_type": "global_edit"},
            available_models=["flux2", "layered"],
        )
        self.assertFalse(self.router.prefers_layered_route(ctx))
        models = ["flux2", "layered"]
        self.assertEqual(
            self.router._inject_layered_first(models, ctx),
            models,
        )

    def test_skip_layered_breaks_recursion(self):
        ctx = RoutingContext(
            action={
                "prompt": "adjust sky color",
                "metadata": {"skip_layered_route": True},
            },
            image_analysis={"op_type": "semantic_edit"},
            available_models=["flux2", "layered"],
        )
        self.assertFalse(self.router.prefers_layered_route(ctx))
        self.assertEqual(
            self.router._inject_layered_first(["flux2", "layered"], ctx),
            ["flux2", "layered"],
        )

    def test_skip_layered_excludes_from_route_chain(self):
        """Layered→Hybrid 回调时 pad/exclude 不得再含 layered。"""
        ctx = RoutingContext(
            action={
                "prompt": "slightly increase contrast",
                "metadata": {"skip_layered_route": True},
            },
            image_analysis={"op_type": "contrast"},
            available_models=["flux2", "layered", "cv2"],
        )
        self.assertTrue(ctx.skip_layered)
        # 与 route_with_fallback 开头相同的剔除逻辑
        if ctx.skip_layered and "layered" not in ctx.exclude_models:
            ctx.exclude_models = list(ctx.exclude_models) + ["layered"]
            ctx.available_models = [m for m in ctx.available_models if m != "layered"]
        self.assertNotIn("layered", ctx.available_models)
        padded = self.router._pad_route_chain_from_available(
            ["flux2", "layered", "cv2"], ctx, max_attempts=5
        )
        self.assertNotIn("layered", padded)
        self.assertEqual(padded[0], "flux2")


if __name__ == "__main__":
    unittest.main()
