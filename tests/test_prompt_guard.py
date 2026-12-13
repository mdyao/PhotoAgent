"""Conservative generative prompt guard."""

import unittest

from photoagent.sub_agents.prompt_guard import (
    apply_editor_prompt_guard,
    editors_avoid_heavy_kontext,
    soften_risky_prompt,
)


class TestPromptGuard(unittest.TestCase):
    def test_soften_risky_prompt(self):
        out = soften_risky_prompt("Add film grain and mist", "atmosphere")
        self.assertIn("natural colors", out.lower())
        self.assertNotIn("mist", out.lower())

    def test_soften_keeps_spatial_crop_and_remove_prompts(self):
        crop = soften_risky_prompt(
            "Crop away the bottom-right out-of-focus pedestrian",
            "composition",
        )
        self.assertIn("pedestrian", crop.lower())
        remove = soften_risky_prompt(
            "Remove the parked cars on the left side",
            "object_remove",
        )
        self.assertIn("cars", remove.lower())

    def test_soften_risky_prompt_keeps_non_risky_intent(self):
        out = soften_risky_prompt(
            "Enhance the blue hour atmosphere of the sky with film grain",
            "illumination_change",
        )
        self.assertIn("blue hour", out.lower())
        self.assertIn("sky", out.lower())
        self.assertNotIn("grain", out.lower())

    def test_apply_editor_prompt_guard_adds_preservation(self):
        action = {"prompt": "Remove background clutter", "instruction_type": "object_remove"}
        out = apply_editor_prompt_guard(
            action,
            editor_name="nano_banana_2",
            model_type="nano_banana",
            op_type="object_remove",
        )
        self.assertIn("conservatively", out["prompt"].lower())
        self.assertTrue((out.get("metadata") or {}).get("prompt_guard"))

    def test_flux_avoided_for_illumination(self):
        avoid = editors_avoid_heavy_kontext("illumination_change")
        self.assertIn("flux", avoid)


if __name__ == "__main__":
    unittest.main()
