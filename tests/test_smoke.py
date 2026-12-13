import os
import unittest

import yaml

from photoagent.sub_agents.memory import _episode_embedding_vector


class TestSmoke(unittest.TestCase):
    def test_yaml(self):
        with open(
            os.path.join(os.path.dirname(__file__), "..", "multimodal_config.yaml"),
            encoding="utf-8",
        ) as f:
            self.assertIn("editor", yaml.safe_load(f))
    def test_embed_dim(self):
        v = _episode_embedding_vector(
            {"quality_profile": {"initial_overall": 0.5}, "user_prompt": "sky"},
            {"use_prompt_embed": True, "prompt_embed_dim": 64},
        )
        self.assertEqual(v.shape[0], 69)
if __name__ == "__main__":
    unittest.main()
