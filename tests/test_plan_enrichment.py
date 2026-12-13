"""Fast planning enrichment: content + look diversity."""

import unittest

from photoagent.sub_agents.instruction import VLMInstructionGenerator


class TestPlanEnrichment(unittest.TestCase):
    def test_injects_content_when_only_sliders(self):
        steps = [
            {"prompt": "increase contrast to 94%", "instruction_type": "contrast"},
            {"prompt": "increase sharpness to 92%", "instruction_type": "sharpness"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=[])
        families = [VLMInstructionGenerator._step_instruction_family(s) for s in out]
        self.assertIn("content", families)
        self.assertLessEqual(sum(1 for f in families if f == "look_slider"), 1)

    def test_sanitizes_percent_prompts(self):
        cleaned = VLMInstructionGenerator._sanitize_plan_prompt(
            "increase contrast to 94%"
        )
        self.assertNotIn("94%", cleaned)
        self.assertIn("contrast", cleaned.lower())

    def test_maps_instruction_type_to_operation(self):
        self.assertEqual(
            VLMInstructionGenerator._map_instruction_type_to_op("composition"),
            "layout_adjust",
        )
        self.assertEqual(
            VLMInstructionGenerator._map_instruction_type_to_op("illumination_change"),
            "illumination_change",
        )

    def test_infer_crop_before_remove(self):
        self.assertEqual(
            VLMInstructionGenerator._infer_instruction_type_from_prompt(
                "Crop the image to remove the phone and tighten framing"
            ),
            "composition",
        )

    def test_infer_blue_hour_illumination(self):
        self.assertEqual(
            VLMInstructionGenerator._infer_instruction_type_from_prompt(
                "Enhance the blue hour atmosphere of the sky"
            ),
            "illumination_change",
        )

    def test_infer_remove_clutter(self):
        self.assertEqual(
            VLMInstructionGenerator._infer_instruction_type_from_prompt(
                "Remove distracting clutter on the right side"
            ),
            "object_remove",
        )

    def test_extract_operation_type_delegates(self):
        gen = VLMInstructionGenerator.__new__(VLMInstructionGenerator)
        self.assertEqual(
            gen._extract_operation_type("Crop to improve composition"),
            "composition",
        )

    def test_drops_bare_user_prompt_and_injects(self):
        user = (
            "Beautify this photo with diverse improvements: cleanup clutter, "
            "improve composition/framing, and subtle lighting — not just contrast/sharpness."
        )
        steps = [{"prompt": user, "instruction_type": "semantic_edit"}]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], user_prompt=user
        )
        types = [s.get("instruction_type") for s in out]
        prompts = [s.get("prompt") or "" for s in out]
        self.assertNotIn("semantic_edit", types)
        self.assertTrue(
            any(
                t in ("composition", "illumination_change", "object_remove")
                for t in types
            ),
            types,
        )
        # Must not keep the whole beautify goal as a step (clutter/composition
        # words in the goal must not defeat the bare-prompt filter).
        for p in prompts:
            self.assertNotEqual(
                " ".join(p.lower().split()),
                " ".join(user.lower().split()),
                p,
            )
            self.assertFalse(
                VLMInstructionGenerator._is_bare_user_prompt(p, user),
                p,
            )

    def test_bare_prompt_despite_goal_keywords(self):
        user = (
            "Beautify this photo with diverse improvements: cleanup clutter, "
            "improve composition/framing, and subtle lighting — not just contrast/sharpness."
        )
        self.assertTrue(VLMInstructionGenerator._is_bare_user_prompt(user, user))
        atomic = "Crop the image to remove excess dark space around the subject"
        self.assertFalse(VLMInstructionGenerator._is_bare_user_prompt(atomic, user))

    def test_reinfers_generic_semantic_edit(self):
        steps = [
            {
                "prompt": "Crop the image to a tighter composition around the subject",
                "instruction_type": "semantic_edit",
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=[])
        self.assertEqual(out[0]["instruction_type"], "composition")
        self.assertEqual(out[0]["operation_type"], "layout_adjust")

    def test_atmosphere_only_injects_structural_steps(self):
        steps = [
            {
                "prompt": "Add soft mist and golden hour glow with film grain",
                "instruction_type": "atmosphere",
            },
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=[])
        types = [s.get("instruction_type") for s in out]
        self.assertIn("object_remove", types)
        self.assertIn("composition", types)
        self.assertNotIn("atmosphere", types)

    def test_softens_risky_atmosphere_prompt(self):
        cleaned = VLMInstructionGenerator._sanitize_plan_prompt(
            "Add cinematic glow and film grain",
            "illumination_change",
        )
        self.assertNotIn("grain", cleaned.lower())
        self.assertIn("natural", cleaned.lower())

    def test_skips_already_tried_instruction_types(self):
        steps = [
            {"prompt": "cleanup clutter", "instruction_type": "object_remove"},
            {"prompt": "improve composition", "instruction_type": "composition"},
            {"prompt": "subtle lighting", "instruction_type": "illumination_change"},
        ]
        history = [
            {
                "selected_action": {
                    "instruction_type": "object_remove",
                    "operation_type": "object_remove",
                    "description": "Remove clutter",
                }
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=history)
        types = [s.get("instruction_type") for s in out]
        self.assertNotIn("object_remove", types)
        self.assertTrue(
            any(t in ("composition", "illumination_change") for t in types),
            types,
        )

    def test_skips_tried_types_from_instruction_text(self):
        steps = [
            {"prompt": "cleanup clutter", "instruction_type": "object_remove"},
            {"prompt": "improve composition", "instruction_type": "composition"},
            {"prompt": "subtle lighting", "instruction_type": "illumination_change"},
        ]
        history = [
            {
                "instruction": "Remove only small distracting background clutter",
                "success": True,
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=history)
        types = [s.get("instruction_type") for s in out]
        self.assertNotIn("object_remove", types)
        self.assertIn("composition", types)

    def test_failed_object_remove_does_not_ban_new_target(self):
        steps = [
            {
                "prompt": "Remove the out-of-focus pedestrian at the bottom-right edge",
                "instruction_type": "object_remove",
            },
            {"prompt": "improve composition", "instruction_type": "composition"},
        ]
        history = [
            {
                "instruction": "Remove the parked cars on the left side",
                "success": False,
                "selected_action": {
                    "instruction_type": "object_remove",
                    "operation_type": "object_remove",
                },
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=history)
        types = [s.get("instruction_type") for s in out]
        self.assertIn("object_remove", types)
        pedestrian = next(s for s in out if s.get("instruction_type") == "object_remove")
        self.assertIn("pedestrian", pedestrian.get("prompt", "").lower())

    def test_orders_composition_before_illumination_and_pins_geom_crop(self):
        steps = [
            {"prompt": "subtle lighting", "instruction_type": "illumination_change"},
            {"prompt": "cleanup clutter", "instruction_type": "object_remove"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=[])
        types = [s.get("instruction_type") for s in out]
        self.assertIn("composition", types)
        self.assertLess(types.index("composition"), types.index("illumination_change"))
        comp = next(s for s in out if s.get("instruction_type") == "composition")
        self.assertEqual(
            (comp.get("metadata") or {}).get("preferred_editor"),
            "geom_crop",
        )

    def test_composition_overwrites_wrong_preferred_editor(self):
        steps = [
            {
                "prompt": "rule of thirds on streetlights",
                "instruction_type": "composition",
                "operation_type": "layout_adjust",
                "metadata": {"preferred_editor": "flux"},
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=[])
        comp = next(s for s in out if s.get("instruction_type") == "composition")
        self.assertEqual(
            (comp.get("metadata") or {}).get("preferred_editor"),
            "geom_crop",
        )

    def test_retargets_remove_mislabeled_as_composition(self):
        steps = [
            {
                "prompt": "Remove the utility pole and power lines in the background",
                "instruction_type": "composition",
                "operation_type": "composition",
                "metadata": {"preferred_editor": "geom_crop"},
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], user_prompt="bold restyle"
        )
        rem = next(s for s in out if "utility pole" in (s.get("prompt") or "").lower())
        self.assertEqual(rem.get("instruction_type"), "object_remove")
        self.assertEqual(
            (rem.get("metadata") or {}).get("preferred_editor"),
            "nano_banana_2",
        )

    def test_reclassifies_mislabeled_composition_prompt_as_illumination(self):
        steps = [
            {
                "prompt": "Subtly balance exposure and contrast on the existing scene",
                "instruction_type": "composition",
                "operation_type": "layout_adjust",
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=[])
        illum = next(
            s for s in out
            if s.get("prompt", "").lower().startswith("subtly balance exposure")
        )
        self.assertEqual(illum.get("instruction_type"), "illumination_change")
        self.assertEqual(illum.get("operation_type"), "illumination_change")

    def test_infer_sky_contrast_is_illumination(self):
        self.assertEqual(
            VLMInstructionGenerator._infer_instruction_type_from_prompt(
                "Enhance contrast in the sky and tree silhouettes for a dramatic cinematic look"
            ),
            "illumination_change",
        )

    def test_infer_replace_sky_is_background(self):
        self.assertEqual(
            VLMInstructionGenerator._infer_instruction_type_from_prompt(
                "Replace the sky with a sunset"
            ),
            "background_change",
        )

    def test_normalize_mislabeled_sky_as_illumination(self):
        self.assertEqual(
            VLMInstructionGenerator._normalize_instruction_type_from_prompt(
                "background_change",
                "Enhance contrast in the sky and tree silhouettes",
            ),
            "illumination_change",
        )

    def test_drops_duplicate_failed_remove_prompt(self):
        steps = [
            {
                "prompt": "Remove the traffic cone on the right side",
                "instruction_type": "object_remove",
            },
            {"prompt": "improve composition", "instruction_type": "composition"},
        ]
        history = [
            {
                "instruction": "Remove the orange traffic cone on the right",
                "success": False,
                "instruction_type": "object_remove",
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=history)
        for s in out:
            self.assertNotIn("cone", (s.get("prompt") or "").lower())
        self.assertIn("composition", [s.get("instruction_type") for s in out])

    def test_drops_object_remove_after_two_failures(self):
        steps = [
            {
                "prompt": "Remove the traffic cone on the right",
                "instruction_type": "object_remove",
            },
            {"prompt": "improve composition", "instruction_type": "composition"},
        ]
        history = [
            {
                "instruction": "Remove parked cars",
                "success": False,
                "instruction_type": "object_remove",
            },
            {
                "instruction": "Remove the orange cone",
                "success": False,
                "instruction_type": "object_remove",
            },
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(steps, history=history)
        types = [s.get("instruction_type") for s in out]
        self.assertNotIn("object_remove", types)

    def test_bold_orders_remove_before_crop(self):
        steps = [
            {"prompt": "subtle lighting", "instruction_type": "illumination_change"},
            {"prompt": "cleanup clutter", "instruction_type": "object_remove"},
            {"prompt": "crop to rule of thirds", "instruction_type": "composition"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="bold"
        )
        types = [s.get("instruction_type") for s in out]
        self.assertEqual(types[0], "object_remove")
        self.assertLess(types.index("object_remove"), types.index("composition"))
        self.assertLess(
            types.index("illumination_change"), types.index("composition")
        )

    def test_bold_moves_vlm_crop_off_first(self):
        steps = [
            {
                "prompt": "Crop the image to a tighter composition",
                "instruction_type": "composition",
            },
            {"prompt": "Remove parked cars on the left", "instruction_type": "object_remove"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="bold"
        )
        types = [s.get("instruction_type") for s in out]
        self.assertNotEqual(types[0], "composition")
        self.assertIn("object_remove", types)
        self.assertIn("composition", types)

    def test_bold_drops_mild_polish_prompt(self):
        steps = [
            {
                "prompt": (
                    "Subtly balance exposure and contrast on the existing scene. "
                    "Keep all objects and composition unchanged. Preserve natural colors."
                ),
                "instruction_type": "illumination_change",
            },
            {"prompt": "Remove the traffic cone on the right", "instruction_type": "object_remove"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="bold"
        )
        for s in out:
            self.assertFalse(
                VLMInstructionGenerator._is_mild_polish_prompt(s.get("prompt") or "")
            )
        self.assertIn("object_remove", [s.get("instruction_type") for s in out])

    def test_bold_does_not_force_crop_first_when_content_exists(self):
        steps = [
            {"prompt": "Remove parked cars on the left", "instruction_type": "object_remove"},
            {"prompt": "subtle lighting", "instruction_type": "illumination_change"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="bold"
        )
        types = [s.get("instruction_type") for s in out]
        self.assertEqual(types[0], "object_remove")
        # 已有去物+光影时不硬塞 crop
        self.assertNotIn("composition", types)

    def test_drops_near_duplicate_successful_prompt(self):
        steps = [
            {
                "prompt": "Apply a slight sharpening effect to the umbrella edges for more detail",
                "instruction_type": "sharpness",
            },
            {"prompt": "subtle lighting", "instruction_type": "illumination_change"},
        ]
        history = [
            {
                "instruction": "Apply a slight sharpening effect to the umbrella edges",
                "success": True,
                "instruction_type": "sharpness",
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=history, gear="bold"
        )
        for s in out:
            self.assertNotIn("sharpen", (s.get("prompt") or "").lower())
        self.assertTrue(
            any(s.get("instruction_type") == "illumination_change" for s in out),
            [s.get("instruction_type") for s in out],
        )

    def test_bold_drops_motion_blur_and_injects_pose(self):
        steps = [
            {
                "prompt": "Add subtle motion blur to the sleeve to enhance dynamism",
                "instruction_type": "semantic_edit",
            },
            {
                "prompt": "Enhance rim light on the woman's hair and shoulder",
                "instruction_type": "illumination_change",
            },
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="bold"
        )
        for s in out:
            self.assertFalse(
                VLMInstructionGenerator._is_fake_action_prompt(s.get("prompt") or "")
            )
        self.assertTrue(
            any(
                (
                    "pose" in (s.get("prompt") or "").lower()
                    or "limbs" in (s.get("prompt") or "").lower()
                )
                and s.get("instruction_type") == "semantic_edit"
                for s in out
            ),
            [s.get("prompt") for s in out],
        )
        # 锁朝向：注入文案须禁止背转正脸
        pose = next(
            s
            for s in out
            if s.get("instruction_type") == "semantic_edit"
            and (
                "pose" in (s.get("prompt") or "").lower()
                or "limbs" in (s.get("prompt") or "").lower()
            )
        )
        self.assertIn("back-to-camera", (pose.get("prompt") or "").lower())
        # 同时应注入 remove（大胆配额）
        self.assertTrue(
            any(s.get("instruction_type") == "object_remove" for s in out),
            [s.get("instruction_type") for s in out],
        )

    def test_bold_skips_pose_inject_without_human_cue(self):
        steps = [
            {"prompt": "Enhance contrast in the wave splash", "instruction_type": "contrast"},
            {"prompt": "Crop to focus on the rocks and sky", "instruction_type": "composition"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="bold"
        )
        pose_steps = [
            s
            for s in out
            if s.get("instruction_type") == "semantic_edit"
            and any(
                k in (s.get("prompt") or "").lower()
                for k in ("pose", "gesture", "limbs", "stance")
            )
        ]
        self.assertEqual(pose_steps, [])

    def test_vivid_injects_remove_not_pose(self):
        steps = [
            {
                "prompt": "Enhance rim light on the woman's hair",
                "instruction_type": "illumination_change",
            },
            {
                "prompt": "Adjust the main subject's pose to feel more dynamic",
                "instruction_type": "semantic_edit",
            },
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="vivid"
        )
        types = [s.get("instruction_type") for s in out]
        self.assertIn("object_remove", types)
        self.assertFalse(
            any(
                s.get("instruction_type") == "semantic_edit"
                and any(
                    k in (s.get("prompt") or "").lower()
                    for k in ("pose", "gesture", "limbs")
                )
                for s in out
            ),
            [s.get("prompt") for s in out],
        )

    def test_light_drops_pose(self):
        steps = [
            {
                "prompt": "Adjust the woman's pose to feel more dynamic",
                "instruction_type": "semantic_edit",
            },
            {"prompt": "Subtle exposure balance", "instruction_type": "illumination_change"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="light"
        )
        self.assertFalse(
            any(
                "pose" in (s.get("prompt") or "").lower()
                for s in out
            ),
            [s.get("prompt") for s in out],
        )

    def test_bold_drops_identity_breaking_pose_prompt(self):
        steps = [
            {
                "prompt": "Turn the woman around to face the camera with a smile",
                "instruction_type": "semantic_edit",
            },
            {"prompt": "Enhance contrast in the sky", "instruction_type": "contrast"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="bold"
        )
        for s in out:
            self.assertFalse(
                VLMInstructionGenerator._is_identity_breaking_pose_prompt(
                    s.get("prompt") or ""
                )
            )

    def test_bold_skips_pose_inject_after_accepted_pose(self):
        steps = [
            {"prompt": "Enhance contrast in the sky", "instruction_type": "contrast"},
        ]
        history = [
            {
                "instruction": VLMInstructionGenerator.BOLD_POSE_INJECT_PROMPT,
                "success": True,
                "instruction_type": "semantic_edit",
            }
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=history, gear="bold"
        )
        pose_steps = [
            s
            for s in out
            if "pose" in (s.get("prompt") or "").lower()
            and s.get("instruction_type") == "semantic_edit"
        ]
        self.assertEqual(pose_steps, [])
        self.assertTrue(
            any(s.get("instruction_type") == "object_remove" for s in out)
        )

    def test_standard_still_puts_composition_first(self):
        steps = [
            {"prompt": "subtle lighting", "instruction_type": "illumination_change"},
            {"prompt": "cleanup clutter", "instruction_type": "object_remove"},
        ]
        out = VLMInstructionGenerator._enrich_plan_steps(
            steps, history=[], gear="standard"
        )
        types = [s.get("instruction_type") for s in out]
        self.assertEqual(types[0], "composition")


if __name__ == "__main__":
    unittest.main()
