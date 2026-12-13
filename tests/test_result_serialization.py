from __future__ import annotations

import json
import os
import tempfile
import unittest

from photoagent.result_serialization import (
    build_repro_sidecar_meta,
    sidecar_path_for,
    write_repro_sidecar,
)


class TestResultSerialization(unittest.TestCase):
    def test_write_repro_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "out.png")
            meta = build_repro_sidecar_meta(
                config={"random_seed": 7},
                config_path="multimodal_config.yaml",
                user_prompt="make it cinematic",
                initial_score=0.4,
                final_score=0.7,
                edit_history=[{"editor": "flux2"}],
                edit_summary={"rounds": []},
            )
            sidecar = write_repro_sidecar(out_path, meta)

            self.assertEqual(sidecar, sidecar_path_for(out_path))
            with open(sidecar, encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["seed"], 7)
            self.assertEqual(saved["models_used"], ["flux2"])


if __name__ == "__main__":
    unittest.main()
