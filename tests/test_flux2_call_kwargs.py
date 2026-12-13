"""Flux2 Klein 不接受 negative_prompt，且勿用 __doc__ 误判签名。"""
import inspect
import unittest
from unittest.mock import MagicMock

from photoagent.sub_agents.execution import FluxImageEditor


class _KleinLikePipeline:
    def __call__(self, image, prompt, guidance_scale, num_inference_steps, height, width):
        return MagicMock(images=[image])


class TestFlux2CallKwargs(unittest.TestCase):
    def test_flux2_klein_skips_negative_prompt(self):
        editor = FluxImageEditor.__new__(FluxImageEditor)
        editor.pipeline_type = "flux2_klein"
        editor.config = {"negative_prompt": "blurry, low quality"}
        editor.pipeline = _KleinLikePipeline()
        action = {"negative_prompt": "bad"}
        kw = editor._build_call_kwargs(
            action,
            dict(
                image=object(),
                prompt="test",
                guidance_scale=1.0,
                num_inference_steps=4,
                height=64,
                width=64,
            ),
        )
        self.assertNotIn("negative_prompt", kw)

    def test_doc_mention_does_not_inject_negative_prompt(self):
        """回归：__doc__ 含 negative_prompt 字样时也不应注入（仅看 inspect 签名）。"""

        class _PipelineWithDoc:
            def __call__(self, image, prompt, guidance_scale, num_inference_steps):
                """Supports negative_prompt for other pipelines."""
                return MagicMock(images=[image])

        editor = FluxImageEditor.__new__(FluxImageEditor)
        editor.pipeline_type = "flux_kontext"
        editor.config = {"negative_prompt": "blurry"}
        editor.pipeline = _PipelineWithDoc()
        kw = editor._build_call_kwargs(
            {"negative_prompt": "bad"},
            dict(
                image=object(),
                prompt="x",
                guidance_scale=2.5,
                num_inference_steps=4,
            ),
        )
        self.assertNotIn("negative_prompt", kw)
        params = inspect.signature(editor.pipeline.__call__).parameters
        if "negative_prompt" not in params:
            self.assertNotIn("negative_prompt", kw)


if __name__ == "__main__":
    unittest.main()
