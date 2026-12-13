"""End-to-end: `photoagent edit` with the default `api` preset against the offline mock API.

Exercises config loading, the provider layer, perceiver planning, routing to a hosted
editor, the VLM evaluator and the accept / revert loop - no keys, GPU or downloads needed.
"""

import json
import os
import secrets
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from mock_api_server import MockAPIServer  # noqa: E402
from test_providers import _clean_env  # noqa: E402


class TestEndToEndAPI(unittest.TestCase):
    def _run(self, env, *extra):
        from photoagent.cli import main

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.png")
            out = os.path.join(d, "out.png")
            Image.new("RGB", (96, 64), (110, 120, 140)).save(src)
            with env, mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"}):
                code = main(["edit", src, "make it warmer", "-o", out, *extra])
            sidecar = os.path.join(d, "out.photoagent.json")
            data = json.load(open(sidecar)) if os.path.exists(sidecar) else {}
            changed = os.path.exists(out) and Image.open(out).tobytes() != Image.open(src).tobytes()
            return code, data, changed

    def test_openai_compatible_edit(self):
        with MockAPIServer() as srv:
            code, data, changed = self._run(
                _clean_env(OPENAI_API_KEY=secrets.token_hex(8), OPENAI_API_BASE=srv.url + "/v1"),
                "--max-rounds", "1",
            )
            kinds = {r.get("kind") for r in srv.requests}
        self.assertEqual(code, 0)
        self.assertTrue(changed)
        self.assertGreater(data["final_score"], data["initial_score"])
        self.assertIn("chat", kinds)          # perceiver + evaluator
        self.assertIn("images.edit", kinds)   # gpt-image editor
        self.assertEqual(data["n_rounds"], 1)
        self.assertNotIn("holistic", data)
        self.assertNotIn("end_critic_score", data)
        self.assertEqual(data["trajectory"][-1]["status"], "kept")
        check, = data["edit_summary"]["final_checks"]
        self.assertTrue(check["reused"])
        self.assertTrue(check["faithful"] and check["parse_ok"])
        self.assertGreater(check["preference"], 0)
        self.assertEqual(sum(
            "reviewing an edit of a real personal photo" in str(r.get("body"))
            for r in srv.requests
        ), 1)

    def test_anthropic_perceiver_with_fal_editor(self):
        with MockAPIServer() as srv:
            env = _clean_env(ANTHROPIC_API_KEY=secrets.token_hex(8), ANTHROPIC_BASE_URL=srv.url,
                             FAL_KEY=secrets.token_hex(8), FAL_BASE_URL=srv.url)
            code, data, changed = self._run(env, "--max-rounds", "1")
            kinds = {r.get("kind") for r in srv.requests}
        self.assertEqual(code, 0)
        self.assertIn("anthropic", kinds)
        self.assertIn("fal", kinds)
        self.assertTrue(changed)

    def test_missing_key_fails_loudly(self):
        code, _, changed = self._run(_clean_env())
        self.assertEqual(code, 2)
        self.assertFalse(changed)


def test_explicit_aspect_survives_restore_and_gear_does_not_request_another_crop(tmp_path):
    from photoagent.agent import SimpleImageEditingAgent
    from photoagent.service import PhotoAgentService
    from photoagent.sub_agents.evaluation_scorers import _VLMAestheticScorer, _VLMPairwiseJudge
    from photoagent.types import EditRequest

    src = tmp_path / "input.png"
    dest = tmp_path / "output.png"
    # Less than 2% from square. Generic resolution restoration would stretch the crop.
    Image.new("RGB", (101, 100), "gray").save(src)
    action = {
        "instruction_type": "composition", "operation_type": "layout_adjust",
        "description": "Recompose for balance", "parameters": {"aspect_ratio": "1:1"},
    }
    verdict = {"parse_ok": True, "faithful": True, "preference": 0.5, "problems": ""}
    with (
        _clean_env(OPENAI_API_KEY=secrets.token_hex(8)),
        mock.patch.object(SimpleImageEditingAgent, "_generate_actions_from_instructions",
                          return_value=[action]) as plan,
        mock.patch.object(_VLMAestheticScorer, "compute", return_value=0.5),
        mock.patch.object(_VLMPairwiseJudge, "compute", return_value=verdict) as compare,
    ):
        result = PhotoAgentService(config_path="api").edit(
            EditRequest(str(src), str(dest), prompt="Improve the balance", max_steps=2)
        )
    assert plan.call_count == 2
    assert compare.call_count == 1
    goal = compare.call_args.args[2]
    assert goal.startswith("User request: Improve the balance")
    assert "Recompose for balance" in goal
    assert "never crop people" not in goal
    assert result.edits_applied == 1
    assert result.trajectory[0]["tool"] == "geom_crop"
    with Image.open(dest) as out:
        assert out.size == (100, 100)


if __name__ == "__main__":
    unittest.main()
