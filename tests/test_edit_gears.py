from __future__ import annotations

import unittest

from photoagent.sub_agents.edit_gears import (
    compose_gear_prompt,
    get_gear_policy,
    list_gear_ids,
    normalize_gear_id,
)


class TestEditGears(unittest.TestCase):
    def test_lists_four_gears(self):
        ids = list_gear_ids()
        self.assertEqual(ids, ("light", "standard", "vivid", "bold"))

    def test_gear_policy_contracts(self):
        light = get_gear_policy("light")
        self.assertFalse(light.allow_pose)
        self.assertFalse(light.allow_object_add)
        self.assertGreater(light.light_generative_penalty, 0)

        standard = get_gear_policy("standard")
        self.assertFalse(standard.soft_accept_enabled)
        self.assertFalse(standard.inject_pose_if_human)

        vivid = get_gear_policy("vivid")
        self.assertTrue(vivid.inject_remove_priority)
        self.assertFalse(vivid.allow_pose)
        self.assertFalse(vivid.allow_object_add)
        self.assertTrue(vivid.defer_crop_until_content)
        self.assertTrue(vivid.force_structural_pool)
        self.assertFalse(vivid.structural_includes_pose)
        self.assertTrue(vivid.soft_accept_remove)
        self.assertFalse(vivid.soft_accept_pose)

        bold = get_gear_policy("bold")
        self.assertTrue(bold.allow_pose)
        self.assertTrue(bold.allow_object_add)
        self.assertTrue(bold.inject_pose_if_human)
        self.assertTrue(bold.structural_includes_pose)
        self.assertTrue(bold.hard_reject_identity_pose)
        self.assertTrue(bold.block_look_soft_accept_before_content)

    def test_aliases_and_none(self):
        self.assertEqual(normalize_gear_id("稳定"), "standard")
        self.assertEqual(normalize_gear_id("更美"), "vivid")
        self.assertEqual(normalize_gear_id("大改"), "vivid")
        self.assertEqual(normalize_gear_id("大胆"), "bold")
        self.assertEqual(normalize_gear_id("none"), "none")
        self.assertEqual(normalize_gear_id(""), "none")

    def test_standard_is_stable_batch_prompt(self):
        prompt, hint, overrides = compose_gear_prompt(gear="standard")
        self.assertIn("cleanup clutter", prompt)
        self.assertIn("subtle lighting", prompt)
        self.assertIn("基线", hint)
        self.assertEqual(overrides.get("max_edit_rounds"), 3)

    def test_extra_appended(self):
        prompt, _, _ = compose_gear_prompt("keep the red umbrella", gear="vivid")
        self.assertIn("Additional user request: keep the red umbrella", prompt)
        self.assertIn("MAY change", prompt)

    def test_none_keeps_raw_instruction(self):
        prompt, hint, overrides = compose_gear_prompt("make it cinematic", gear="none")
        self.assertEqual(prompt, "make it cinematic")
        self.assertIsNone(hint)
        self.assertEqual(overrides, {})

    def test_vivid_is_one_above_standard(self):
        prompt, hint, overrides = compose_gear_prompt(gear="vivid")
        self.assertEqual(overrides.get("max_edit_rounds"), 4)
        self.assertIn("MAY change", prompt)
        self.assertIn("标准+1", hint)
        self.assertIn("禁止改姿态", hint)

    def test_bold_is_two_above_standard(self):
        prompt, hint, overrides = compose_gear_prompt(gear="bold")
        self.assertEqual(overrides.get("max_edit_rounds"), 5)
        self.assertIn("SHOULD change", prompt)
        self.assertIn("limbs/stance", prompt.lower())
        self.assertIn("back-to-camera", prompt.lower())
        self.assertIn("never invent new people", prompt.lower())
        self.assertIn("ADD", prompt)
        self.assertIn("two steps above", prompt.lower())
        self.assertIn("标准+2", hint)
        self.assertIn("第一步禁止 crop", hint)
        self.assertIn("motion blur", prompt.lower())
        self.assertIn("time of day", prompt.lower())


if __name__ == "__main__":
    unittest.main()
