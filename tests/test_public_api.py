from __future__ import annotations

import os
import tempfile
import unittest

from photoagent import BatchRequest, EditRequest, PhotoAgentService
from photoagent.types import BatchItemResult, BatchResult, EditResult, sidecar_path_for


class _DummyAgent:
    def edit_image_with_instructions(self, **kwargs):
        if os.path.basename(kwargs["input_path"]).startswith("bad"):
            raise RuntimeError("simulated failure")
        sidecar = sidecar_path_for(kwargs["output_path"])
        with open(sidecar, "w", encoding="utf-8") as f:
            f.write("{}")
        return {
            "success": True,
            "method": "dummy",
            "initial_score": 0.4,
            "final_score": 0.6,
            "improvement": 0.2,
            "edits_applied": 1,
        }


class TestPublicApi(unittest.TestCase):
    def test_service_edit_returns_typed_result(self):
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "in.png")
            out_path = os.path.join(td, "out.png")
            with open(in_path, "wb") as f:
                f.write(b"stub")

            service = PhotoAgentService(agent=_DummyAgent())
            result = service.edit(
                EditRequest(input_path=in_path, output_path=out_path, prompt="test")
            )

            self.assertTrue(result.success)
            self.assertEqual(result.method, "dummy")
            self.assertEqual(result.output_path, out_path)
            self.assertEqual(result.sidecar_path, sidecar_path_for(out_path))

    def test_service_edit_applies_gear_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "in.png")
            out_path = os.path.join(td, "out.png")
            with open(in_path, "wb") as f:
                f.write(b"stub")

            captured = {}

            class _Capture(_DummyAgent):
                def edit_image_with_instructions(self, **kwargs):
                    captured.update(kwargs)
                    return super().edit_image_with_instructions(**kwargs)

            service = PhotoAgentService(agent=_Capture())
            result = service.edit(
                EditRequest(
                    input_path=in_path,
                    output_path=out_path,
                    prompt="keep the dog",
                    gear="standard",
                )
            )
            self.assertTrue(result.success)
            self.assertIn("cleanup clutter", captured.get("user_prompt") or "")
            self.assertIn("keep the dog", captured.get("user_prompt") or "")
            self.assertEqual(captured.get("max_steps"), 3)
            self.assertEqual(getattr(service._agent, "_session_gear", None), "standard")

    def test_batch_result_counts(self):
        result = BatchResult(input_dir="in", output_dir="out")
        self.assertEqual(result.ok_count, 0)
        self.assertEqual(result.fail_count, 0)
        self.assertEqual(
            BatchRequest(input_dir="in", output_dir="out", instruction="x").instruction, "x"
        )

    def test_service_batch_collects_success_and_failure_items(self):
        with tempfile.TemporaryDirectory() as td:
            in_dir = os.path.join(td, "inputs")
            out_dir = os.path.join(td, "outputs")
            os.makedirs(in_dir, exist_ok=True)
            for name in ("good.png", "bad.png"):
                with open(os.path.join(in_dir, name), "wb") as f:
                    f.write(b"stub")

            service = PhotoAgentService(agent=_DummyAgent())
            result = service.batch(
                BatchRequest(
                    input_dir=in_dir,
                    output_dir=out_dir,
                    instruction="test",
                )
            )

            self.assertEqual(result.ok_count, 1)
            self.assertEqual(result.fail_count, 1)
            self.assertEqual(len(result.items), 2)
            self.assertTrue(any(item.success for item in result.items))
            self.assertTrue(
                any(
                    (not item.success) and "simulated failure" in (item.error or "")
                    for item in result.items
                )
            )

    def test_batch_item_to_dict_hides_raw_result(self):
        request = EditRequest(input_path="in.png", output_path="out.png", prompt="test")
        edit_result = EditResult.from_agent_result(
            request,
            {"success": True, "method": "dummy", "raw_only": 1},
        )
        batch = BatchResult(input_dir="in", output_dir="out")
        batch.items.append(
            BatchItemResult(
                input_path="in.png",
                output_path="out.png",
                success=True,
                edit=edit_result,
            )
        )
        data = batch.to_dict()
        self.assertNotIn("raw_result", data["items"][0]["edit"])


if __name__ == "__main__":
    unittest.main()
