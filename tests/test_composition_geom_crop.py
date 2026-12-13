"""Composition must use real geom_crop, not Flux Kontext fake reframe."""

import re
import unittest

from photoagent.sub_agents.hybrid_editor import (
    _action_declares_layout,
    pin_layout_editor_order,
)


class TestPinLayoutEditorOrder(unittest.TestCase):
    def test_geom_crop_first_and_flux_demoted(self):
        ordered = ["flux", "icedit", "geom_crop", "flux2", "bagel"]
        out = pin_layout_editor_order(
            ordered, available=ordered, preferred="geom_crop"
        )
        self.assertEqual(out[0], "geom_crop")
        self.assertLess(out.index("geom_crop"), out.index("flux"))
        self.assertLess(out.index("icedit"), out.index("flux"))
        self.assertLess(out.index("bagel"), out.index("flux2"))

    def test_illumination_drops_cv2_keeps_flux(self):
        from photoagent.sub_agents.hybrid_editor import pin_look_editor_order

        ordered = ["flux", "flux2", "icedit", "cv2", "bagel"]
        out = pin_look_editor_order(ordered, available=ordered, preferred="cv2")
        self.assertNotIn("cv2", out)
        self.assertEqual(out[0], "flux")
        self.assertIn("flux2", out)

    def test_illumination_drops_layered(self):
        from photoagent.sub_agents.hybrid_editor import pin_look_editor_order

        ordered = ["layered", "flux", "flux2", "cv2"]
        out = pin_look_editor_order(ordered, available=ordered, preferred="layered")
        self.assertNotIn("layered", out)
        self.assertNotIn("cv2", out)
        self.assertEqual(out[0], "flux")

    def test_action_declares_layout(self):
        self.assertTrue(
            _action_declares_layout(
                {"operation_type": "layout_adjust"}, "semantic_edit"
            )
        )
        self.assertTrue(_action_declares_layout({}, "composition")
        )
        self.assertFalse(
            _action_declares_layout(
                {"operation_type": "illumination_change"}, "illumination_change"
            )
        )
        # Remove 误标 composition 不当 layout
        self.assertFalse(
            _action_declares_layout(
                {
                    "instruction_type": "composition",
                    "prompt": "Remove the utility pole and overhead wires",
                },
                "composition",
            )
        )

    def test_retarget_remove_mislabel(self):
        from photoagent.sub_agents.hybrid_editor import _retarget_remove_mislabel

        act = {
            "instruction_type": "composition",
            "operation_type": "composition",
            "prompt": "Remove the parked cars on the left",
            "metadata": {"preferred_editor": "geom_crop"},
        }
        self.assertTrue(_retarget_remove_mislabel(act))
        self.assertEqual(act["instruction_type"], "object_remove")
        self.assertEqual(act["metadata"]["preferred_editor"], "nano_banana_2")


class TestStepsToCandidateActionsMetadata(unittest.TestCase):
    def test_preserves_preferred_editor_and_pins_layout(self):
        from photoagent.agent import SimpleImageEditingAgent

        agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
        agent.config = {"perceiver": {"max_candidate_actions": 6}}
        agent._reflexion_mask = None
        agent._normalize_difficulty = lambda x: "simple"
        agent._resolve_session_difficulty = lambda s: "simple"

        steps = [
            {
                "prompt": "Crop to rule of thirds focusing on streetlights",
                "instruction_type": "composition",
                "operation_type": "layout_adjust",
                "metadata": {"preferred_editor": "geom_crop", "planning_enrichment": "x"},
            },
            {
                "prompt": "remove car",
                "instruction_type": "object_remove",
                "operation_type": "object_remove",
                "metadata": {"preferred_editor": "nano_banana_2"},
            },
        ]
        acts = SimpleImageEditingAgent._steps_to_candidate_actions(
            agent, steps, source="test"
        )
        self.assertEqual(len(acts), 2)
        comp = acts[0]
        self.assertEqual((comp.get("metadata") or {}).get("preferred_editor"), "geom_crop")
        self.assertEqual(
            (comp.get("original_instruction") or {})
            .get("metadata", {})
            .get("preferred_editor"),
            "geom_crop",
        )
        rem = acts[1]
        self.assertEqual(
            (rem.get("metadata") or {}).get("preferred_editor"), "nano_banana_2"
        )


class TestArchetypeStreetlightsNotFlux(unittest.TestCase):
    def test_light_substring_does_not_match_streetlights(self):
        desc = "rule of thirds, streetlights and tree trunks".lower()
        self.assertTrue("light" in desc)  # naive bug
        self.assertIsNone(re.search(r"\blight\b", desc))
        self.assertIsNotNone(re.search(r"\bstreetlights\b", desc))

    def test_layout_forced_geom_crop_over_flux_boost(self):
        """Simulate archetype loop logic for a composition action."""
        act = {
            "type": "freeform_instruction",
            "description": "Adjust composition; streetlights on thirds",
            "instruction_type": "composition",
            "operation_type": "layout_adjust",
            "metadata": {},
        }
        top_ed = "flux"
        _layout_types = frozenset({"composition", "layout_adjust", "crop"})
        meta = act.setdefault("metadata", {})
        it = str(act.get("instruction_type") or act.get("operation_type") or "").lower()
        if it in _layout_types:
            meta["preferred_editor"] = "geom_crop"
        elif top_ed in ("flux2", "flux") and any(
            re.search(rf"\b{re.escape(k)}\b", act["description"].lower())
            for k in ("light", "illumination", "glow", "exposure")
        ):
            meta["preferred_editor"] = top_ed
        self.assertEqual(meta["preferred_editor"], "geom_crop")


if __name__ == "__main__":
    unittest.main()
