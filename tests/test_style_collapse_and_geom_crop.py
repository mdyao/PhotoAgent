"""Style-collapse gate, geom_crop editor, local instruction follow, session exclude."""

import unittest
from unittest.mock import MagicMock

from PIL import Image

from photoagent.sub_agents.editor_registry import EditorRegistry, ModelCapabilityProfile
from photoagent.sub_agents.evaluation import _LocalInstructionFollowScorer
from photoagent.sub_agents.execution import GeometricCropEditor
from photoagent.sub_agents.image_edit_utils import detect_style_collapse
from photoagent.sub_agents.intelligent_router import IntelligentRouter, RoutingContext
from photoagent.sub_agents.model_performance_memory import ModelPerformanceMemory


class TestStyleCollapse(unittest.TestCase):
    def test_near_bw_rejected(self):
        before = Image.new("RGB", (64, 64), color=(180, 40, 40))
        after = Image.new("RGB", (64, 64), color=(40, 40, 40))
        ok, reason = detect_style_collapse(before, after)
        self.assertTrue(ok)
        self.assertIn("style_collapse", reason)

    def test_mild_edit_ok(self):
        before = Image.new("RGB", (64, 64), color=(100, 110, 120))
        after = Image.new("RGB", (64, 64), color=(108, 115, 125))
        ok, reason = detect_style_collapse(before, after)
        self.assertFalse(ok)
        self.assertEqual(reason, "")

    def test_grain_spike_rejected(self):
        before = Image.new("RGB", (64, 64), color=(80, 80, 90))
        after = Image.new("RGB", (64, 64))
        px = after.load()
        for x in range(64):
            for y in range(64):
                v = 80 if (x + y) % 2 == 0 else 200
                px[x, y] = (v, v, v)
        ok, reason = detect_style_collapse(before, after)
        self.assertTrue(ok)
        self.assertIn("grain", reason)

    def test_night_to_golden_blowout_rejected(self):
        before = Image.new("RGB", (64, 64), color=(18, 16, 22))
        after = Image.new("RGB", (64, 64), color=(255, 210, 80))
        ok, reason = detect_style_collapse(before, after)
        self.assertTrue(ok)
        self.assertTrue(
            "overexpose" in reason
            or "blowout" in reason
            or "color cast" in reason
            or "warm/tod" in reason,
            reason,
        )

    def test_day_to_warm_tod_cast_rejected(self):
        # Cool daylight → strong warm/golden cast (R−B jumps)
        before = Image.new("RGB", (64, 64), color=(90, 120, 160))
        after = Image.new("RGB", (64, 64), color=(200, 140, 60))
        ok, reason = detect_style_collapse(before, after)
        self.assertTrue(ok)
        self.assertIn("warm/tod", reason)

    def test_bold_channel_shift_threshold(self):
        # Magenta push: max channel Δ without warm R−B drift or huge luma jump
        before = Image.new("RGB", (32, 32), color=(100, 100, 100))
        after = Image.new("RGB", (32, 32), color=(149, 100, 149))
        ok, reason = detect_style_collapse(before, after)
        self.assertTrue(ok)
        self.assertIn("color cast", reason)
        ok_vivid, reason_vivid = detect_style_collapse(
            before, after, max_mean_channel_shift=62.0
        )
        self.assertFalse(ok_vivid)
        self.assertEqual(reason_vivid, "")
        # bold 与 default 同用 48：仍应拒绝
        ok_bold, reason_bold = detect_style_collapse(
            before, after, max_mean_channel_shift=48.0
        )
        self.assertTrue(ok_bold)
        self.assertIn("color cast", reason_bold)


class TestGeomCrop(unittest.TestCase):
    def test_crop_changes_pixels(self):
        # Gradient-like image so crop+resize is visible
        img = Image.new("RGB", (100, 100))
        px = img.load()
        for x in range(100):
            for y in range(100):
                px[x, y] = (x * 2, y * 2, 50)
        editor = GeometricCropEditor({"keep_ratio": 0.8})
        out = editor.edit(img, {"prompt": "improve composition / reframe"})
        self.assertEqual(out.size, img.size)
        self.assertNotEqual(out.getpixel((0, 0)), img.getpixel((0, 0)))

    def test_skips_non_layout_ops(self):
        img = Image.new("RGB", (40, 40), (10, 20, 30))
        editor = GeometricCropEditor({"keep_ratio": 0.8})
        with self.assertRaises(RuntimeError):
            editor.edit(img, {
                "prompt": "Add subtle warm lighting",
                "operation_type": "illumination_change",
            })
        with self.assertRaises(RuntimeError):
            editor.edit(img, {
                "prompt": "Remove the parked cars",
                "operation_type": "object_remove",
            })
        out = editor.edit(img, {
            "prompt": "Crop to follow the rule of thirds",
            "operation_type": "composition",
        })
        self.assertEqual(out.size, img.size)

    def test_remove_foreground_discards_bottom(self):
        img = Image.new("RGB", (100, 100), (0, 0, 200))
        px = img.load()
        for y in range(80, 100):
            for x in range(100):
                px[x, y] = (255, 0, 0)
        out = GeometricCropEditor({"keep_ratio": 0.88}).edit(img, {
            "prompt": "Crop the image to remove the distracting foreground elements",
            "operation_type": "composition",
        })
        self.assertNotEqual(out.getpixel((50, 95)), (255, 0, 0))

    def test_remove_right_person_discards_bottom_right(self):
        img = Image.new("RGB", (100, 100), (0, 80, 0))
        px = img.load()
        for y in range(90, 100):
            for x in range(90, 100):
                px[x, y] = (255, 255, 255)
        out = GeometricCropEditor({"keep_ratio": 0.88}).edit(img, {
            "prompt": "Crop away the bottom-right out-of-focus pedestrian",
            "operation_type": "composition",
        })
        self.assertNotEqual(out.getpixel((95, 95)), (255, 255, 255))


class TestLocalInstructionFollow(unittest.TestCase):
    def test_remove_noop_low_score(self):
        img = Image.new("RGB", (32, 32), color=(10, 20, 30))
        scorer = _LocalInstructionFollowScorer()
        s = scorer.compute(img, img.copy(), "Remove the car from the foreground")
        self.assertLess(s, 0.3)

    def test_remove_with_change_higher(self):
        before = Image.new("RGB", (32, 32), color=(10, 20, 30))
        after = Image.new("RGB", (32, 32), color=(200, 20, 30))
        scorer = _LocalInstructionFollowScorer()
        s = scorer.compute(before, after, "Remove distracting clutter")
        self.assertGreater(s, 0.4)


class TestCompositionRoutesToGeomCrop(unittest.TestCase):
    def setUp(self):
        self.registry = MagicMock(spec=EditorRegistry)
        self.profiles = [
            ModelCapabilityProfile(
                name="flux2",
                model_type="local_diffusion",
                display_name="flux2",
                op_strengths=["contrast", "sharpness", "illumination_change"],
                image_types=["general"],
                cost_tier="free",
                quality_tier="high",
            ),
            ModelCapabilityProfile(
                name="geom_crop",
                model_type="geom_crop",
                display_name="geom_crop",
                op_strengths=["crop", "composition", "layout_adjust"],
                image_types=["general"],
                cost_tier="free",
                quality_tier="fast",
                is_generative=False,
            ),
            ModelCapabilityProfile(
                name="flux",
                model_type="local_diffusion",
                display_name="flux",
                op_strengths=["style_transfer", "atmosphere"],
                op_weaknesses=["composition", "layout_adjust", "object_remove"],
                image_types=["general"],
                cost_tier="free",
                quality_tier="high",
            ),
        ]
        self.registry.list_all.return_value = self.profiles
        self.registry.get_profile.side_effect = lambda n: {p.name: p for p in self.profiles}.get(n)
        self.registry.is_profile_likely_available.return_value = True
        self.registry.get_adapter.return_value = None
        self.memory = MagicMock(spec=ModelPerformanceMemory)
        self.memory.get_success_rate.return_value = 0.5
        self.router = IntelligentRouter(self.registry, self.memory)

    def test_composition_top_is_geom_crop(self):
        ctx = RoutingContext(
            action={"prompt": "improve composition framing", "operation_type": "composition"},
            image_analysis={"op_type": "composition"},
            available_models=["flux2", "geom_crop", "flux"],
            routing_mode="balanced",
        )
        chain = self.router.route_with_fallback(ctx, max_attempts=3)
        self.assertEqual(chain[0], "geom_crop")

    def test_exclude_models_honored(self):
        ctx = RoutingContext(
            action={"prompt": "improve composition", "operation_type": "composition"},
            image_analysis={"op_type": "composition"},
            available_models=["flux2", "geom_crop", "flux"],
            routing_mode="balanced",
            exclude_models=["geom_crop"],
        )
        chain = self.router.route_with_fallback(ctx, max_attempts=3)
        self.assertNotIn("geom_crop", chain)


if __name__ == "__main__":
    unittest.main()
