"""EditorRegistry 初始化失败时不重复 create_adapter。"""
import unittest
from unittest.mock import patch

from photoagent.sub_agents.editor_registry import (
    _ADAPTER_INIT_FAILED,
    EditorRegistry,
    ModelCapabilityProfile,
)


class TestEditorRegistryInitFailure(unittest.TestCase):
    def test_failed_adapter_not_retried(self):
        profile = ModelCapabilityProfile(
            name="flux",
            model_type="local_diffusion",
            display_name="FLUX",
            api_config={"pipeline_type": "flux_kontext", "model_id": "test/model"},
        )
        reg = EditorRegistry()
        reg.register(profile, lazy=True)
        with patch(
            "photoagent.sub_agents.editor_registry.create_adapter", return_value=None
        ) as mock_create:
            self.assertIsNone(reg.get_adapter("flux"))
            self.assertIsNone(reg.get_adapter("flux"))
            mock_create.assert_called_once()
        self.assertIs(reg._adapters["flux"], _ADAPTER_INIT_FAILED)


if __name__ == "__main__":
    unittest.main()
