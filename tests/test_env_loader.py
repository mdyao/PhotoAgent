"""env_loader：.env / .env.local 与 HF_TOKEN 别名。"""

import os
import tempfile
import unittest
from pathlib import Path

from photoagent.env_loader import huggingface_token_set, load_project_env


class TestEnvLoader(unittest.TestCase):
    def test_load_env_local_sets_hf_alias(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".env.local").write_text(
                'HF_TOKEN=test_token_abc\n',
                encoding="utf-8",
            )
            for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                os.environ.pop(key, None)
            load_project_env(root)
            self.assertEqual(os.environ.get("HF_TOKEN"), "test_token_abc")
            self.assertEqual(os.environ.get("HUGGING_FACE_HUB_TOKEN"), "test_token_abc")
            self.assertTrue(huggingface_token_set())
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)

    def test_prefers_existing_env(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / ".env").write_text("HF_TOKEN=from_file\n", encoding="utf-8")
            os.environ["HF_TOKEN"] = "from_shell"
            load_project_env(root)
            self.assertEqual(os.environ.get("HF_TOKEN"), "from_shell")
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)


if __name__ == "__main__":
    unittest.main()
