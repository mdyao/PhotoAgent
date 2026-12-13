"""Unit tests for diffusion size align + ICEdit path restore helpers."""
from __future__ import annotations

import sys
import unittest
from unittest.mock import patch

from PIL import Image


class TestResizeAlign(unittest.TestCase):
    def test_zimage_aligns_to_multiple_of_16(self):
        from photoagent.sub_agents.execution import _resize_image_for_diffusion

        # 821x632 style (from smoke failure) after max_size scale still misaligned
        img = Image.new("RGB", (821, 632), color=(10, 20, 30))
        out = _resize_image_for_diffusion(img, max_size=1024, multiple=16)
        self.assertEqual(out.size[0] % 16, 0)
        self.assertEqual(out.size[1] % 16, 0)
        self.assertLessEqual(out.size[0], 821)
        self.assertLessEqual(out.size[1], 632)


class TestRestoreDiffusers(unittest.TestCase):
    def test_restore_removes_icedit_path(self):
        from photoagent.sub_agents import execution as ex

        fake = "/tmp/third_party/ICEdit/icedit"
        sys.path.insert(0, fake)
        try:
            ex._restore_system_diffusers_after_icedit()
            self.assertNotIn(fake, sys.path)
        finally:
            if fake in sys.path:
                sys.path.remove(fake)


class TestFluxOffloadAuto(unittest.TestCase):
    def test_parse_offload_flag(self):
        from photoagent.sub_agents.execution import _parse_offload_flag

        self.assertEqual(_parse_offload_flag(True), "force")
        self.assertEqual(_parse_offload_flag(False), "off")
        self.assertEqual(_parse_offload_flag("auto"), "auto")
        self.assertEqual(_parse_offload_flag(None), "auto")

    def test_force_sequential(self):
        from photoagent.sub_agents.execution import _resolve_flux_offload_kind

        kind = _resolve_flux_offload_kind(
            {"sequential_cpu_offload": True},
            pipeline_type="flux_kontext",
        )
        self.assertEqual(kind, "sequential")

    def test_force_off_prefers_gpu(self):
        from photoagent.sub_agents.execution import _resolve_flux_offload_kind

        kind = _resolve_flux_offload_kind(
            {"cpu_offload": False, "sequential_cpu_offload": False},
            pipeline_type="flux_kontext",
        )
        self.assertEqual(kind, "none")

    def test_auto_uses_gpu_when_vram_enough(self):
        from photoagent.sub_agents.execution import _resolve_flux_offload_kind

        with (
            patch("photoagent.sub_agents.gpu_utils.cuda_device_count", return_value=1),
            patch(
                "photoagent.sub_agents.gpu_utils.cuda_free_bytes",
                return_value=40 * (1024**3),
            ),
            patch(
                "photoagent.sub_agents.execution.torch", **{"cuda.is_available.return_value": True}
            ),
        ):
            kind = _resolve_flux_offload_kind(
                {"cpu_offload": "auto", "min_vram_gb": 28},
                pipeline_type="flux_kontext",
                preferred_device="cuda:0",
            )
        self.assertEqual(kind, "none")

    def test_auto_offloads_when_vram_tight(self):
        from photoagent.sub_agents.execution import _resolve_flux_offload_kind

        with (
            patch("photoagent.sub_agents.gpu_utils.cuda_device_count", return_value=1),
            patch(
                "photoagent.sub_agents.gpu_utils.cuda_free_bytes",
                return_value=20 * (1024**3),
            ),
            patch(
                "photoagent.sub_agents.execution.torch", **{"cuda.is_available.return_value": True}
            ),
        ):
            kind = _resolve_flux_offload_kind(
                {"cpu_offload": "auto", "min_vram_gb": 28},
                pipeline_type="flux_kontext",
                preferred_device="cuda:0",
            )
        self.assertEqual(kind, "sequential")


if __name__ == "__main__":
    unittest.main()
