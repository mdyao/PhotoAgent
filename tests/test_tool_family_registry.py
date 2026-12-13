"""Nano Banana / Z-Image 编辑器注册与路由冒烟测试（无 GPU / 无 API）。"""
import secrets
import unittest
from unittest.mock import patch

from photoagent.sub_agents.editor_registry import (
    EditorRegistry,
    ModelCapabilityProfile,
    create_adapter,
)


class TestToolFamilyRegistry(unittest.TestCase):
    def _profile(self, name: str, model_type: str, api_config: dict) -> ModelCapabilityProfile:
        return ModelCapabilityProfile(
            name=name,
            model_type=model_type,
            display_name=name,
            api_config=api_config,
        )

    def test_nano_banana_adapter_without_key_unavailable(self):
        profile = self._profile(
            "nano_banana",
            "nano_banana",
            {
                "model": "gemini-2.5-flash-image",
                "api_key": "env:PHOTOAGENT_TEST_MISSING_GEMINI_KEY",
            },
        )
        with patch.dict("os.environ", {}, clear=False):
            os_env = __import__("os").environ
            os_env.pop("PHOTOAGENT_TEST_MISSING_GEMINI_KEY", None)
            os_env.pop("GEMINI_API_KEY", None)
            adapter = create_adapter(profile)
        self.assertIsNotNone(adapter)
        self.assertFalse(adapter.is_available())

    def test_nano_banana_2_uses_correct_editor_class(self):
        profile = self._profile(
            "nano_banana_2",
            "nano_banana",
            {"model": "gemini-3.1-flash-image", "api_key": secrets.token_hex(8)},
        )
        adapter = create_adapter(profile)
        self.assertIsNotNone(adapter)
        from photoagent.sub_agents.execution import NanoBanana2ImageEditor

        self.assertIsInstance(adapter._editor, NanoBanana2ImageEditor)

    def test_gpt_image1_uses_gpt4o_editor_class(self):
        profile = self._profile(
            "gpt_image1",
            "openai_image",
            {"model": "gpt-image-1", "api_key": secrets.token_hex(8), "use_chat_completions": True},
        )
        adapter = create_adapter(profile)
        self.assertIsNotNone(adapter)
        from photoagent.sub_agents.execution import GPT4oImageEditor

        self.assertIsInstance(adapter._editor, GPT4oImageEditor)
        self.assertEqual(adapter._editor.model, "gpt-image-1")

    def test_gpt_image2_uses_gpt_image2_editor_class(self):
        profile = self._profile(
            "gpt_image2",
            "openai_image",
            {"model": "gpt-image-2", "api_key": secrets.token_hex(8), "use_chat_completions": True},
        )
        adapter = create_adapter(profile)
        self.assertIsNotNone(adapter)
        from photoagent.sub_agents.execution import GPTImage2ImageEditor

        self.assertIsInstance(adapter._editor, GPTImage2ImageEditor)

    def test_zimage_adapter_registered(self):
        reg = EditorRegistry()
        profile = self._profile(
            "zimage_turbo",
            "zimage",
            {
                "pipeline_type": "zimage_turbo",
                "model_id": "Tongyi-MAI/Z-Image-Turbo",
            },
        )
        reg.register(profile, lazy=True)
        self.assertEqual(reg.get_profile("zimage_turbo").model_type, "zimage")

    def test_zimage_inpaint_adapter_registered(self):
        reg = EditorRegistry()
        profile = ModelCapabilityProfile(
            name="zimage_inpaint",
            model_type="zimage",
            display_name="zimage_inpaint",
            api_config={
                "pipeline_type": "zimage_inpaint",
                "model_id": "Tongyi-MAI/Z-Image-Turbo",
            },
            supports_mask=True,
            supports_inpainting=True,
        )
        reg.register(profile, lazy=True)
        self.assertEqual(reg.get_profile("zimage_inpaint").model_type, "zimage")
        self.assertTrue(reg.get_profile("zimage_inpaint").supports_inpainting)

    def test_gemini_flash_image_routes_to_nano_banana(self):
        profile = self._profile(
            "custom_gemini_img",
            "gemini",
            {"model": "gemini-2.5-flash-image", "api_key": secrets.token_hex(8)},
        )
        adapter = create_adapter(profile)
        from photoagent.sub_agents.execution import NanoBananaImageEditor

        self.assertIsInstance(adapter._editor, NanoBananaImageEditor)


if __name__ == "__main__":
    unittest.main()
