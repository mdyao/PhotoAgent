"""IntelligentRouter：按 op_strengths / 成本 / 历史动态分配，非硬编码谁永远优先。"""

import unittest
from unittest.mock import MagicMock, patch

from photoagent.sub_agents.editor_registry import EditorRegistry, ModelCapabilityProfile
from photoagent.sub_agents.intelligent_router import IntelligentRouter, RoutingContext
from photoagent.sub_agents.model_performance_memory import ModelPerformanceMemory


def _profile(
    name: str,
    *,
    op_strengths,
    model_type: str = "openai_image",
    cost_tier: str = "medium",
    quality_tier: str = "high",
    op_weaknesses=None,
) -> ModelCapabilityProfile:
    return ModelCapabilityProfile(
        name=name,
        model_type=model_type,
        display_name=name,
        op_strengths=op_strengths,
        op_weaknesses=list(op_weaknesses or []),
        image_types=["general"],
        cost_tier=cost_tier,
        quality_tier=quality_tier,
        allow_in_search=True,
        api_config={},
    )


class TestIntelligentRouterTextEdit(unittest.TestCase):
    def setUp(self):
        self.registry = MagicMock(spec=EditorRegistry)
        self.registry.list_all.return_value = [
            _profile(
                "flux2",
                op_strengths=["global_edit", "semantic_edit"],
                model_type="local_diffusion",
                cost_tier="free",
            ),
            _profile(
                "gemini_pro", op_strengths=["text_edit", "semantic_edit"], model_type="gemini"
            ),
            _profile("gpt_image2", op_strengths=["text_edit", "complex_instruction"]),
        ]
        self.registry.get_profile.side_effect = lambda n: {
            p.name: p for p in self.registry.list_all()
        }.get(n)

        self.memory = MagicMock(spec=ModelPerformanceMemory)
        self.memory.get_success_rate.return_value = 0.5

        self.router = IntelligentRouter(
            self.registry,
            self.memory,
            text_edit_preferred=["gpt_image2", "gemini_pro", "flux2"],
        )

    def test_text_edit_prefers_gpt_image2_over_flux(self):
        ctx = RoutingContext(
            action={"prompt": "change the caption text to HELLO", "operation_type": "text_edit"},
            image_analysis={"op_type": "text_edit", "image_type": "document"},
            available_models=["flux2", "gemini_pro", "gpt_image2"],
            routing_mode="balanced",
        )
        decision = self.router.route(ctx)
        top3 = [n for n, _ in decision.ranked_models[:3]]
        self.assertIn("gpt_image2", top3)
        self.assertTrue(
            top3.index("gpt_image2") < top3.index("flux2"),
            f"expected gpt_image2 before flux2, got {top3}",
        )


class TestIntelligentRouterApiBeforeIcedit(unittest.TestCase):
    def setUp(self):
        self.registry = MagicMock(spec=EditorRegistry)

        def _p(name, model_type, op_strengths):
            return ModelCapabilityProfile(
                name=name,
                model_type=model_type,
                display_name=name,
                op_strengths=op_strengths,
                image_types=["general"],
                cost_tier="free" if model_type == "local_icedit" else "expensive",
                quality_tier="high",
                allow_in_search=True,
                api_config={},
            )

        self.profiles = [
            _p("icedit", "local_icedit", ["semantic_edit", "local_retouch"]),
            _p("gemini_pro", "gemini", ["semantic_edit", "complex_instruction", "text_edit"]),
            _p("gpt_image2", "openai_image", ["semantic_edit", "text_edit"]),
        ]
        self.registry.list_all.return_value = self.profiles
        self.registry.get_profile.side_effect = lambda n: {p.name: p for p in self.profiles}.get(n)
        self.registry.is_profile_likely_available.return_value = True

        self.memory = MagicMock(spec=ModelPerformanceMemory)
        self.memory.get_success_rate.return_value = 0.5
        self.router = IntelligentRouter(
            self.registry,
            self.memory,
            text_edit_preferred=["gemini_pro", "gpt_image2"],
        )

    def test_clock_prompt_infers_text_edit_and_api_first(self):
        ctx = RoutingContext(
            action={"prompt": "Set clock time to 23:45"},
            image_analysis={"image_type": "general"},
            available_models=["icedit", "gemini_pro", "gpt_image2"],
            routing_mode="balanced",
        )
        self.assertEqual(self.router.infer_op_type(ctx.action), "text_edit")
        chain = self.router.route_with_fallback(ctx, max_attempts=3)
        self.assertEqual(chain[0], "gemini_pro")
        self.assertEqual(chain[-1], "icedit")

    def test_route_chain_pads_from_available_pool(self):
        ctx = RoutingContext(
            action={"prompt": "increase contrast"},
            image_analysis={"op_type": "contrast", "image_type": "general"},
            available_models=["cv2", "flux2", "gemini_pro"],
            routing_mode="balanced",
        )
        with patch.object(
            self.router,
            "route",
        ) as mock_route:
            from photoagent.sub_agents.intelligent_router import RoutingDecision

            mock_route.return_value = RoutingDecision(
                ranked_models=[("gemini_pro", 0.9)],
                top_model="gemini_pro",
                scores_detail={},
                routing_mode="balanced",
                op_type="contrast",
                image_type="general",
            )
            chain = self.router.route_with_fallback(ctx, max_attempts=3)
        self.assertGreaterEqual(len(chain), 2)
        self.assertIn("gemini_pro", chain)
        self.assertTrue(all(m in ctx.available_models for m in chain))


class TestResolveOpTypeContrast(unittest.TestCase):
    def test_semantic_edit_overridden_by_contrast_prompt(self):
        from photoagent.sub_agents.intelligent_router import resolve_op_type

        op = resolve_op_type(
            {
                "prompt": "Set contrast to 100%",
                "operation_type": "semantic_edit",
            },
            image_analysis_op="semantic_edit",
        )
        self.assertEqual(op, "contrast")

    def test_clock_display_with_contrast_is_parametric_not_text_edit(self):
        from photoagent.sub_agents.intelligent_router import resolve_op_type

        prompt = (
            "Increase contrast to 100% to make the clock's display stand out more clearly"
        )
        self.assertEqual(
            resolve_op_type(
                {"description": prompt, "operation_type": "text_edit"},
                "text_edit",
            ),
            "contrast",
        )


class TestDynamicRoutingByOpStrengths(unittest.TestCase):
    """同一池内：不同 op 应落到不同 strength 匹配的编辑器，而非固定赢家。"""

    def setUp(self):
        self.registry = MagicMock(spec=EditorRegistry)
        self.profiles = [
            _profile(
                "flux2",
                op_strengths=["contrast", "sharpness", "illumination_change", "composition"],
                model_type="local_diffusion",
                cost_tier="free",
            ),
            _profile(
                "flux",
                op_strengths=["style_transfer", "atmosphere", "semantic_edit", "object_add"],
                model_type="local_diffusion",
                cost_tier="free",
                op_weaknesses=["brightness", "contrast", "sharpness"],
            ),
            _profile(
                "nano_banana_2",
                op_strengths=["object_remove", "object_add", "text_edit", "semantic_edit"],
                model_type="nano_banana",
                cost_tier="medium",
            ),
            _profile(
                "gpt_image2",
                op_strengths=["object_remove", "text_edit", "composition"],
                model_type="openai_image",
                cost_tier="expensive",
            ),
        ]
        self.registry.list_all.return_value = self.profiles
        self.registry.get_profile.side_effect = lambda n: {p.name: p for p in self.profiles}.get(n)
        self.registry.is_profile_likely_available.return_value = True
        self.registry.get_adapter.return_value = None
        self.memory = MagicMock(spec=ModelPerformanceMemory)
        self.memory.get_success_rate.return_value = 0.5
        self.router = IntelligentRouter(self.registry, self.memory)
        self.pool = ["flux2", "flux", "nano_banana_2", "gpt_image2"]

    def _chain(self, op: str, prompt: str = "") -> list:
        ctx = RoutingContext(
            action={"prompt": prompt or op, "operation_type": op},
            image_analysis={"op_type": op},
            available_models=list(self.pool),
            routing_mode="balanced",
        )
        return self.router.route_with_fallback(ctx, max_attempts=4)

    def test_contrast_routes_to_flux2_by_strength(self):
        chain = self._chain("contrast", "increase contrast")
        self.assertEqual(chain[0], "flux2")

    def test_object_remove_routes_to_nano_by_strength(self):
        chain = self._chain("object_remove", "Remove distracting clutter")
        self.assertEqual(chain[0], "nano_banana_2")

    def test_style_transfer_routes_to_flux_kontext(self):
        chain = self._chain("style_transfer", "Apply oil painting style")
        self.assertEqual(chain[0], "flux")

    def test_illumination_soft_deprioritizes_kontext(self):
        chain = self._chain("illumination_change", "Subtly balance exposure")
        self.assertEqual(chain[0], "flux2")
        if "flux" in chain:
            self.assertGreater(chain.index("flux"), chain.index("flux2"))

    def test_different_ops_pick_different_tops(self):
        tops = {
            "contrast": self._chain("contrast")[0],
            "object_remove": self._chain("object_remove")[0],
            "style_transfer": self._chain("style_transfer")[0],
        }
        self.assertGreaterEqual(len(set(tops.values())), 3, tops)


if __name__ == "__main__":
    unittest.main()
