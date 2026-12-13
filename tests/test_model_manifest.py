"""model_manifest / models CLI 权重清单与缓存状态。"""

import unittest
from unittest.mock import patch

from photoagent.sub_agents.model_download import summarize_cache_status
from photoagent.sub_agents.model_manifest import (
    build_manifest,
    check_local_weights_enabled,
    requirements_for_weights_check,
)

MINIMAL_EDITOR_CONFIG = {
    "use_mcts": False,
    "perceiver": {
        "transport": "local",
        "backend": "qwen3_vl",
        "model_id": "Qwen/Qwen3-VL-8B-Thinking",
    },
    "editor": {
        "check_local_weights": True,
        "exec_editor": {"enabled_editors": ["flux2", "icedit"]},
        "simple_editor": {"enabled_editors": ["flux2"]},
        "exec_editors": [
            {
                "name": "flux2",
                "model_type": "local_diffusion",
                "api_config": {
                    "model_id": "black-forest-labs/FLUX.2-klein-4B",
                    "model_hub": "huggingface",
                },
            },
            {
                "name": "icedit",
                "model_type": "local_icedit",
                "api_config": {},
            },
            {
                "name": "zimage_base",
                "model_type": "zimage",
                "api_config": {
                    "model_id": "Tongyi-MAI/Z-Image",
                    "model_hub": "huggingface",
                },
            },
        ],
        "simple_editors": [
            {
                "name": "flux2",
                "model_type": "local_diffusion",
                "api_config": {"model_id": "black-forest-labs/FLUX.2-klein-4B"},
            },
        ],
        "icedit_editor": {
            "icedit_flux_path": "black-forest-labs/flux.1-fill-dev",
            "icedit_lora_path": "sanaka87/ICEdit-MoE-LoRA",
        },
    },
}


class TestModelManifest(unittest.TestCase):
    def test_build_manifest_includes_flux2_vlm_icedit(self):
        reqs = build_manifest(MINIMAL_EDITOR_CONFIG, phases=("exec",))
        ids = {r.id for r in reqs}
        repos = {r.repo_id for r in reqs}
        self.assertIn("flux2", ids)
        self.assertIn("perceiver_vlm", ids)
        self.assertIn("icedit_flux_fill", ids)
        self.assertIn("icedit_moe_lora", ids)
        self.assertIn("black-forest-labs/FLUX.2-klein-4B", repos)
        self.assertIn("Qwen/Qwen3-VL-8B-Thinking", repos)

    def test_weights_check_skips_simple_when_mcts_off(self):
        reqs = requirements_for_weights_check(MINIMAL_EDITOR_CONFIG)
        ids = {r.id for r in reqs}
        self.assertIn("flux2", ids)
        self.assertIn("icedit_flux_fill", ids)
        self.assertNotIn("zimage_base", ids)

    def test_weights_check_includes_simple_when_mcts_enabled(self):
        cfg = {
            **MINIMAL_EDITOR_CONFIG,
            "use_mcts": True,
            "editor": {
                **MINIMAL_EDITOR_CONFIG["editor"],
                "simple_editor": {"enabled_editors": ["flux2"]},
                "simple_editors": [
                    {
                        "name": "flux2",
                        "model_type": "local_diffusion",
                        "api_config": {
                            "model_id": "black-forest-labs/FLUX.2-klein-4B",
                        },
                    },
                ],
            },
        }
        reqs = requirements_for_weights_check(cfg)
        self.assertGreaterEqual(len(reqs), 4)
        ids = {r.id for r in reqs}
        self.assertIn("flux2", ids)

    def test_build_manifest_respects_enabled_whitelist(self):
        reqs = build_manifest(MINIMAL_EDITOR_CONFIG, phases=("exec",))
        ids = {r.id for r in reqs}
        self.assertNotIn("zimage_base", ids)

    def test_check_local_weights_default_true(self):
        self.assertTrue(check_local_weights_enabled(MINIMAL_EDITOR_CONFIG))
        off = {
            **MINIMAL_EDITOR_CONFIG,
            "editor": {**MINIMAL_EDITOR_CONFIG["editor"], "check_local_weights": False},
        }
        self.assertFalse(check_local_weights_enabled(off))

    @patch("photoagent.sub_agents.model_download.model_weights_ready", return_value=False)
    def test_summarize_all_missing(self, _mock):
        reqs = build_manifest(MINIMAL_EDITOR_CONFIG, phases=("exec",))
        statuses = summarize_cache_status(reqs)
        self.assertTrue(all(s.status == "missing" for s in statuses))

    @patch("photoagent.sub_agents.model_download.model_weights_ready", return_value=True)
    def test_summarize_all_ready(self, _mock):
        reqs = build_manifest(MINIMAL_EDITOR_CONFIG, phases=("exec",))
        statuses = summarize_cache_status(reqs)
        self.assertTrue(all(s.status == "ready" for s in statuses))

    @patch("photoagent.sub_agents.model_download.model_weights_ready", return_value=False)
    def test_assert_local_weights_raises(self, _mock):
        from photoagent.sub_agents.model_manifest import assert_local_weights_ready

        with self.assertRaises(RuntimeError) as ctx:
            assert_local_weights_ready(MINIMAL_EDITOR_CONFIG, "test.yaml")
        self.assertIn("models download", str(ctx.exception))


class TestHfHubSnapshotDetect(unittest.TestCase):
    def test_detects_snapshot_dir(self):
        import os
        import tempfile
        from pathlib import Path

        from photoagent.sub_agents.model_download import hf_hub_model_cached, hf_hub_snapshot_path

        with tempfile.TemporaryDirectory() as td:
            hub = Path(td) / "hub"
            snap = (
                hub
                / "models--black-forest-labs--FLUX.2-klein-4B"
                / "snapshots"
                / "abc123"
            )
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}", encoding="utf-8")
            os.environ["HF_HOME"] = str(Path(td))
            os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub)
            self.assertTrue(
                hf_hub_model_cached("black-forest-labs/FLUX.2-klein-4B")
            )
            self.assertIn("abc123", hf_hub_snapshot_path("black-forest-labs/FLUX.2-klein-4B") or "")
            os.environ.pop("HF_HOME", None)
            os.environ.pop("HUGGINGFACE_HUB_CACHE", None)


if __name__ == "__main__":
    unittest.main()
