"""BAGEL bootstrap 路径解析与可用性探测（不加载 GPU 权重）。"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from photoagent.sub_agents import bagel_bootstrap as bb
from photoagent.sub_agents.gpu_utils import cuda_device_count


class TestBagelBootstrap(unittest.TestCase):
    def test_bagel_repo_ready_requires_inferencer_and_modeling(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            self.assertFalse(bb.bagel_repo_ready(repo))
            (repo / "inferencer.py").write_text("# stub", encoding="utf-8")
            self.assertFalse(bb.bagel_repo_ready(repo))
            (repo / "modeling").mkdir()
            self.assertTrue(bb.bagel_repo_ready(repo))

    def test_resolve_bagel_repo_from_env(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "Bagel"
            repo.mkdir()
            (repo / "inferencer.py").write_text("# stub", encoding="utf-8")
            (repo / "modeling").mkdir()
            with mock.patch.dict(os.environ, {"BAGEL_REPO": str(repo)}):
                resolved = bb.resolve_bagel_repo({})
            self.assertEqual(resolved, repo.resolve())

    def test_is_bagel_available_false_without_weights(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            (repo / "inferencer.py").write_text("# stub", encoding="utf-8")
            (repo / "modeling").mkdir()
            model = Path(td) / "weights"
            model.mkdir()
            cfg = {"bagel_repo": str(repo), "model_path": str(model)}
            self.assertFalse(bb.is_bagel_available(cfg))

    def test_is_bagel_available_true_with_ema(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            (repo / "inferencer.py").write_text("# stub", encoding="utf-8")
            (repo / "modeling").mkdir()
            model = Path(td) / "weights"
            model.mkdir()
            (model / "ema.safetensors").write_bytes(b"stub")
            cfg = {"bagel_repo": str(repo), "model_path": str(model)}
            self.assertTrue(bb.is_bagel_available(cfg))

    def test_default_edit_hyperparameters(self):
        hyper = bb.default_edit_hyperparameters(
            {"cfg_text_scale": 3.5, "cfg_interval": [0.1, 0.9]}
        )
        self.assertEqual(hyper["cfg_text_scale"], 3.5)
        self.assertEqual(hyper["cfg_interval"], [0.1, 0.9])

    @unittest.skipUnless(cuda_device_count() > 0, "needs CUDA")
    def test_gpu_max_memory_map_explicit(self):
        import torch

        m = bb._gpu_max_memory_map({"max_memory_per_gpu": "22GiB"})
        self.assertEqual(len(m), torch.cuda.device_count())
        self.assertTrue(all(v == "22GiB" for v in m.values()))

    @unittest.skipUnless(
        cuda_device_count() > 0,
        "CUDA required",
    )
    def test_gpu_max_memory_map_auto(self):
        import torch

        m = bb._gpu_max_memory_map({})
        self.assertEqual(len(m), torch.cuda.device_count())
        for v in m.values():
            self.assertTrue(str(v).endswith("GiB"))


if __name__ == "__main__":
    unittest.main()
