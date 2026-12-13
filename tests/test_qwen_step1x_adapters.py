"""Unit tests for Qwen-Image-Edit / local Step1X adapter wiring (no GPU weights)."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from photoagent.sub_agents.editor_registry import (
    ModelCapabilityProfile,
    create_adapter,
)
from photoagent.sub_agents.specialized_adapters import (
    LocalStep1XAdapter,
    LongCatImageEditAdapter,
    QwenImageEditAdapter,
)


class TestQwenStep1XRegistry(unittest.TestCase):
    def test_create_qwen_adapter(self):
        profile = ModelCapabilityProfile(
            name="qwen_image_edit",
            model_type="qwen_image_edit",
            display_name="Qwen-Image-Edit-2509",
            api_config={"model_id": "Qwen/Qwen-Image-Edit-2509"},
        )
        ad = create_adapter(profile)
        self.assertIsInstance(ad, QwenImageEditAdapter)

    def test_create_qwen_2511_adapter(self):
        profile = ModelCapabilityProfile(
            name="qwen_image_edit_2511",
            model_type="qwen_image_edit",
            display_name="Qwen-Image-Edit-2511",
            api_config={"model_id": "Qwen/Qwen-Image-Edit-2511"},
        )
        ad = create_adapter(profile)
        self.assertIsInstance(ad, QwenImageEditAdapter)

    def test_create_step1x_adapter(self):
        profile = ModelCapabilityProfile(
            name="step1x",
            model_type="local_step1x",
            display_name="Step1X-Edit (local)",
            api_config={"model_id": "stepfun-ai/Step1X-Edit-v1p1-diffusers"},
        )
        ad = create_adapter(profile)
        self.assertIsInstance(ad, LocalStep1XAdapter)

    def test_create_longcat_adapter(self):
        profile = ModelCapabilityProfile(
            name="longcat",
            model_type="longcat_image_edit",
            display_name="LongCat-Image-Edit",
            api_config={"model_id": "meituan-longcat/LongCat-Image-Edit"},
        )
        ad = create_adapter(profile)
        self.assertIsInstance(ad, LongCatImageEditAdapter)

    @patch.dict("sys.modules", {"torch": MagicMock()})
    def test_longcat_edit_kwargs(self):
        profile = ModelCapabilityProfile(
            name="longcat",
            model_type="longcat_image_edit",
            display_name="LongCat",
            api_config={
                "model_id": "meituan-longcat/LongCat-Image-Edit",
                "num_inference_steps": 4,
                "guidance_scale": 4.5,
                "max_image_size": 64,
            },
        )
        adapter = LongCatImageEditAdapter(profile)
        fake_pipe = MagicMock()
        fake_out = MagicMock()
        fake_out.images = [Image.new("RGB", (8, 8))]
        fake_pipe.return_value = fake_out
        adapter._pipe = fake_pipe
        adapter._cfg = dict(profile.api_config)

        adapter.edit(Image.new("RGB", (32, 32)), {"prompt": "make brighter"})
        args, kwargs = fake_pipe.call_args
        self.assertEqual(kwargs.get("guidance_scale"), 4.5)
        self.assertEqual(kwargs.get("num_inference_steps"), 4)
        self.assertEqual(len(args), 2)

    @patch.dict("sys.modules", {"torch": MagicMock()})
    def test_qwen_edit_uses_true_cfg(self):
        profile = ModelCapabilityProfile(
            name="qwen_image_edit",
            model_type="qwen_image_edit",
            display_name="Qwen",
            api_config={
                "model_id": "Qwen/Qwen-Image-Edit-2509",
                "num_inference_steps": 2,
                "true_cfg_scale": 4.0,
                "max_image_size": 64,
            },
        )
        adapter = QwenImageEditAdapter(profile)
        fake_pipe = MagicMock()
        fake_out = MagicMock()
        fake_out.images = [Image.new("RGB", (8, 8), color=(1, 2, 3))]
        fake_pipe.return_value = fake_out
        adapter._pipe = fake_pipe
        adapter._pipeline_kind = "plus"
        adapter._cfg = dict(profile.api_config)

        out = adapter.edit(
            Image.new("RGB", (32, 32)),
            {"prompt": "make brighter", "type": "global_edit"},
        )
        self.assertEqual(out.size, (8, 8))
        call_kw = fake_pipe.call_args.kwargs
        self.assertEqual(call_kw.get("true_cfg_scale"), 4.0)
        self.assertEqual(call_kw.get("negative_prompt"), " ")
        self.assertIsInstance(call_kw.get("image"), list)

    @patch.dict("sys.modules", {"torch": MagicMock()})
    def test_step1x_edit_kwargs(self):
        profile = ModelCapabilityProfile(
            name="step1x",
            model_type="local_step1x",
            display_name="Step1X",
            api_config={
                "model_id": "stepfun-ai/Step1X-Edit-v1p1-diffusers",
                "num_inference_steps": 4,
                "true_cfg_scale": 6.0,
                "max_image_size": 64,
            },
        )
        adapter = LocalStep1XAdapter(profile)
        fake_pipe = MagicMock()
        fake_out = MagicMock()
        fake_out.images = [Image.new("RGB", (8, 8))]
        fake_pipe.return_value = fake_out
        adapter._pipe = fake_pipe
        adapter._cfg = dict(profile.api_config)

        adapter.edit(Image.new("RGB", (32, 32)), {"prompt": "add necklace"})
        call_kw = fake_pipe.call_args.kwargs
        self.assertEqual(call_kw.get("true_cfg_scale"), 6.0)
        self.assertEqual(call_kw.get("num_inference_steps"), 4)


class TestCatalogProfiles(unittest.TestCase):
    def test_catalog_lists_new_editors(self):
        from pathlib import Path

        import yaml

        path = Path(__file__).resolve().parents[1] / "config" / "editors_catalog.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        exec_names = {
            str(r.get("name"))
            for r in (data.get("exec_editors") or [])
            if isinstance(r, dict)
        }
        self.assertIn("qwen_image_edit", exec_names)
        self.assertIn("qwen_image_edit_2511", exec_names)
        self.assertIn("longcat", exec_names)
        self.assertNotIn("omnigen2", exec_names)
        self.assertIn("step1x", exec_names)
        self.assertIn("gpt_image1", exec_names)
        self.assertIn("gpt_image2", exec_names)
        by_name = {
            str(r["name"]): r
            for r in data["exec_editors"]
            if isinstance(r, dict) and r.get("name")
        }
        self.assertEqual(by_name["qwen_image_edit"]["model_type"], "qwen_image_edit")
        self.assertEqual(
            by_name["qwen_image_edit_2511"]["model_type"], "qwen_image_edit"
        )
        self.assertEqual(
            by_name["qwen_image_edit_2511"]["api_config"]["model_id"],
            "Qwen/Qwen-Image-Edit-2511",
        )
        self.assertEqual(by_name["longcat"]["model_type"], "longcat_image_edit")
        self.assertEqual(by_name["step1x"]["model_type"], "local_step1x")


if __name__ == "__main__":
    unittest.main()
