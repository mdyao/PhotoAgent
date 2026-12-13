"""Regression tests for wheel config bundling, concurrent usage isolation, and log privacy."""

from __future__ import annotations

import contextvars
import logging
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from photoagent import config_loader, usage
from photoagent.sub_agents.execution_api_editors import FluxAPIImageEditor


class TestAssetRootFallback(unittest.TestCase):
    def test_find_asset_root_uses_pkg_data_when_outside_repo(self):
        with TemporaryDirectory() as tmp:
            pkg_dir = Path(tmp) / "site-packages" / "photoagent"
            bundled = pkg_dir / "_pkg_data"
            (bundled / "config" / "presets").mkdir(parents=True)
            (bundled / "multimodal_config.yaml").write_text("use_mcts: false\n", encoding="utf-8")
            fake_loader = pkg_dir / "config_loader.py"
            fake_loader.write_text("", encoding="utf-8")
            with mock.patch.object(config_loader, "__file__", str(fake_loader)):
                resolved = config_loader._find_asset_root()
            self.assertEqual(os.path.normpath(resolved), os.path.normpath(str(bundled)))


class TestUsageScopeAndAccounting(unittest.TestCase):
    def test_concurrent_scopes_are_isolated_across_threads_and_pools(self):
        barrier = threading.Barrier(2)
        results = {}

        def _worker(tag: str, model: str, tokens: int, ok: bool) -> None:
            with usage.scope() as bucket:
                barrier.wait(timeout=5)
                usage.record_vlm(model, tokens, tokens // 2, 0.2)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut = pool.submit(
                        contextvars.copy_context().run,
                        usage.record_edit,
                        f"ed_{tag}",
                        "gpt-image-1",
                        0.5,
                        ok,
                    )
                    fut.result(timeout=5)
                barrier.wait(timeout=5)
                results[tag] = bucket.summary()

        t1 = threading.Thread(target=_worker, args=("a", "gpt-4o", 1000, True))
        t2 = threading.Thread(target=_worker, args=("b", "gpt-4.1-mini", 2000, False))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)

        self.assertEqual(set(results["a"]["vlm"]), {"gpt-4o"})
        self.assertEqual(set(results["a"]["image_edits"]), {"ed_a"})
        self.assertEqual(results["a"]["image_edits"]["ed_a"]["succeeded"], 1)
        self.assertEqual(results["a"]["image_edits"]["ed_a"]["failed"], 0)
        self.assertEqual(results["a"]["failed_image_calls"], 0)

        self.assertEqual(set(results["b"]["vlm"]), {"gpt-4.1-mini"})
        self.assertEqual(set(results["b"]["image_edits"]), {"ed_b"})
        self.assertEqual(results["b"]["image_edits"]["ed_b"]["succeeded"], 0)
        self.assertEqual(results["b"]["image_edits"]["ed_b"]["failed"], 1)
        self.assertEqual(results["b"]["failed_image_calls"], 1)

    def test_failed_image_calls_excluded_from_estimated_usd_but_tracked_in_max(self):
        with usage.scope() as bucket:
            usage.record_edit("gpt_image1", "gpt-image-1", 1.0, ok=True)
            usage.record_edit("gpt_image1", "gpt-image-1", 0.5, ok=False)
            summary = bucket.summary()
        row = summary["image_edits"]["gpt_image1"]
        self.assertEqual(row["calls"], 2)
        self.assertEqual(row["succeeded"], 1)
        self.assertEqual(row["failed"], 1)
        self.assertAlmostEqual(row["usd"], 0.042)
        self.assertAlmostEqual(row["attempted_usd"], 0.084)
        self.assertAlmostEqual(summary["estimated_usd"], 0.042)
        self.assertAlmostEqual(summary["max_estimated_usd"], 0.084)
        self.assertEqual(summary["failed_image_calls"], 1)


class TestAdapterEndpointPrivacy(unittest.TestCase):
    def test_flux_api_init_does_not_log_base_url(self):
        secret_host = "https://private-proxy-example.internal:8443"
        mod = "photoagent.sub_agents.execution_api_editors"
        with self.assertLogs(mod, level=logging.INFO) as c:
            FluxAPIImageEditor({"api_key": "dummy-key", "base_url": secret_host})
        joined = "\n".join(c.output)
        self.assertNotIn(secret_host, joined)
        self.assertNotIn("dummy-key", joined)


if __name__ == "__main__":
    unittest.main()
