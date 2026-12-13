"""HybridImageEditor: noop triggers next editor in fallback chain."""

import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from photoagent.sub_agents.editor_registry import ModelCapabilityProfile
from photoagent.sub_agents.hybrid_editor import HybridImageEditor
from photoagent.sub_agents.image_edit_utils import EditNoopError, images_effectively_unchanged


def _profile(name: str, model_type: str = "openai_image") -> ModelCapabilityProfile:
    return ModelCapabilityProfile(
        name=name,
        model_type=model_type,
        display_name=name,
        op_strengths=["semantic_edit", "contrast"],
        image_types=["general"],
        cost_tier="cheap",
        quality_tier="standard",
        allow_in_search=True,
        api_config={},
    )


class _StubAdapter:
    def __init__(self, result: Image.Image):
        self._result = result

    def is_available(self):
        return True

    def edit(self, image, action):
        return self._result


class TestHybridEditorNoopFallback(unittest.TestCase):
    def test_noop_then_success_in_chain(self):
        src = Image.new("RGB", (16, 16), color=(50, 50, 50))
        changed = Image.new("RGB", (16, 16), color=(200, 50, 50))

        registry = MagicMock()
        registry.list_all.return_value = [
            _profile("gemini_pro"),
            _profile("flux2", model_type="local_diffusion"),
        ]
        registry.get_profile.side_effect = lambda n: {
            p.name: p for p in registry.list_all.return_value
        }.get(n)
        registry.is_profile_likely_available.return_value = True
        registry.get_adapter.side_effect = lambda n: {
            "gemini_pro": _StubAdapter(src.copy()),
            "flux2": _StubAdapter(changed),
        }.get(n)

        editor = HybridImageEditor(
            {
                "enabled_editors": ["gemini_pro", "flux2"],
                "fallback_editor": "flux2",
                "routing": {"max_route_attempts": 5},
            }
        )
        editor.registry = registry
        editor.router.registry = registry

        action = {"prompt": "increase contrast"}
        with patch.object(
            editor.router,
            "route_with_fallback",
            return_value=["gemini_pro", "flux2"],
        ), patch.object(
            editor,
            "_get_available_model_names",
            return_value=["gemini_pro", "flux2"],
        ):
            out = editor.edit(src.copy(), action)

        self.assertFalse(images_effectively_unchanged(src, out))
        self.assertEqual(action["metadata"]["selected_editor"], "flux2")
        attempts = action["metadata"].get("edit_attempts") or []
        self.assertTrue(any(a.get("status") == "noop" for a in attempts))

    def test_reject_noop_raises(self):
        src = Image.new("RGB", (8, 8), color=(1, 1, 1))
        editor = HybridImageEditor({})
        with self.assertRaises(EditNoopError):
            editor._reject_noop_or_return(src, src.copy(), "gemini_pro", {})


if __name__ == "__main__":
    unittest.main()
