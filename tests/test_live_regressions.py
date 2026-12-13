"""Offline regression cases for the lightweight API preset."""

import json
import logging
import secrets
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from photoagent import EditRequest, PhotoAgentService
from photoagent.agent import SimpleImageEditingAgent
from photoagent.cli import _build_parser, _cmd_batch, _report_edit
from photoagent.doctor import run_doctor
from photoagent.errors import describe_user_error
from photoagent.providers import VLMClient
from photoagent.result_serialization import build_repro_sidecar_meta
from photoagent.sub_agents.execution import GPT4oImageEditor
from photoagent.sub_agents.execution_api_editors import RelayImageEditor
from photoagent.sub_agents.hybrid_editor import HybridImageEditor
from photoagent.types import EditResult


def test_image_client_respects_timeout_without_hidden_retries(caplog):
    endpoint = "https://private.example/v1"
    with patch("openai.OpenAI") as client, caplog.at_level(logging.INFO):
        editor = GPT4oImageEditor({
            "api_key": secrets.token_hex(), "base_url": endpoint, "timeout": 11,
        })
        client.return_value.images.edit.side_effect = TimeoutError("timeout")
        with pytest.raises(RuntimeError):
            editor.edit(Image.new("RGB", (8, 8)), {})
    assert "private.example" not in caplog.text
    assert client.call_args.kwargs["timeout"] == 11
    assert client.call_args.kwargs["max_retries"] == 0
    assert client.return_value.images.edit.call_count == 1


def test_vlm_retry_override_and_safe_gateway_error():
    with patch("openai.OpenAI") as client:
        VLMClient({"provider": "openai", "api_key": secrets.token_hex(),
                   "max_retries": 0})._get_client()
    assert client.call_args.kwargs["max_retries"] == 0
    error = type("InternalServerError", (Exception,), {})("private.example")
    msg = describe_user_error(error)
    assert "private.example" not in msg and "model" in msg


def test_doctor_and_relay_reject_http_before_charging(monkeypatch, capsys):
    monkeypatch.setenv("PHOTOAGENT_CUSTOM_EDIT_MODELS", "test")
    monkeypatch.setenv("PHOTOAGENT_CUSTOM_EDIT_API_KEY", secrets.token_hex())
    monkeypatch.setenv("PHOTOAGENT_CUSTOM_EDIT_BASE_URL", "http://private.example/v1")
    run_doctor()
    output = capsys.readouterr().out
    assert "[ ] PHOTOAGENT_CUSTOM_EDIT_MODELS" in output
    assert "HTTPS" in output and "private.example" not in output
    assert not RelayImageEditor({"model": "test"}).is_available()


def test_local_light_fallback_does_not_attempt_crop(caplog):
    editor = HybridImageEditor({
        "editors": [{"name": n, "model_type": n} for n in ("geom_crop", "cv2")],
        "fallback_editor": "cv2",
    })
    action = {"operation_type": "illumination_change", "type": "freeform_instruction"}
    image = Image.new("RGB", (12, 8), "gray")
    out = editor.edit(image, action)
    assert out.tobytes() != image.tobytes()
    assert action["metadata"]["selected_editor"] == "cv2"
    assert not action["metadata"].get("edit_attempts")
    assert "未知模型" not in caplog.text


def test_failed_editor_is_not_submitted_twice():
    editor = HybridImageEditor({
        "editors": [{"name": "cv2", "model_type": "cv2"}], "fallback_editor": "cv2",
    })
    with patch.object(editor.registry.get_adapter("cv2"), "edit", side_effect=RuntimeError) as fn:
        editor.edit(Image.new("RGB", (12, 8)), {"operation_type": "contrast"})
    assert fn.call_count == 1


def test_final_veto_and_real_editor_names_in_sidecar():
    rounds = [{"round": i, "accepted": True} for i in (1, 2)]
    meta = build_repro_sidecar_meta(
        config={}, config_path=None, user_prompt=None, initial_score=0.5, final_score=0.6,
        edit_history=[{"round": 1, "editor_tool": "cv2"}], edit_summary={"rounds": rounds},
    )
    assert meta["models_used"] == ["cv2"]
    assert meta["edit_summary"]["rounds"][0]["accepted"]
    assert not meta["edit_summary"]["rounds"][1]["accepted"]
    assert meta["edit_summary"]["rounds"][1]["reverted"]


@pytest.mark.parametrize("refinements", [0, 1])
def test_holistic_final_parity_and_accounting(tmp_path, refinements, capsys):
    original = Image.new("RGB", (108, 144))
    original.save(tmp_path / "in.png")
    out = tmp_path / "out.png"
    agent = Mock()
    agent.config = {"retouch": {"enable": True, "holistic_gears": ["standard"]}}
    agent.evaluator.score.side_effect = [{"overall_score": 0.6}, {"overall_score": 0.62}]
    agent.evaluator.last_pairwise_verdict = {"faithful": True}
    candidate = Image.new("RGB", (90, 119))
    report = [{"editor": "custom_demo", "chosen": True, "score": 0.7}]

    def refine(**kwargs):
        candidate.save(out)
        rounds = [{"accepted": True, "editor": "cv2"}] * refinements
        out.with_suffix(".photoagent.json").write_text(json.dumps({
            "edit_summary": {"rounds": rounds}, "models_used": ["cv2"] if rounds else [],
            "n_rounds": refinements,
        }))
        return {"success": True, "edits_applied": refinements}

    agent.edit_image_with_instructions.side_effect = refine
    with (
        patch("photoagent.retouch.choose_scene_and_style", return_value=("other", "none")),
        patch("photoagent.retouch.holistic_pass", return_value=(candidate, report)),
    ):
        res = PhotoAgentService(agent=agent).edit(EditRequest(str(tmp_path / "in.png"), str(out)))
    assert Image.open(out).size == original.size
    assert res.edits_applied == 1 and res.final_score == 0.7
    assert agent.evaluator.score.call_count == 1 + refinements
    side = json.loads(out.with_suffix(".photoagent.json").read_text())
    assert side["models_used"] == ["custom_demo"]
    assert side["edits_applied"] == 1
    assert not any(r["accepted"] for r in side["edit_summary"]["rounds"])
    assert _report_edit(res, None) == 0
    assert side["trajectory"] == res.trajectory
    assert res.trajectory[0]["status"] == "holistic"
    if refinements:
        assert res.trajectory[1]["status"] == "reverted"
    console = capsys.readouterr().out
    assert "via custom_demo" in console
    assert "H retouch (custom_demo) +0.100 [holistic]" in console


def test_batch_progress_handles_failure_result_and_bad_file(tmp_path, capsys):
    for filename in ("1.jpg", "2.jpg", "3.jpg"):
        (tmp_path / filename).touch()
    args = _build_parser().parse_args(["batch", str(tmp_path), "-o", str(tmp_path / "out")])
    with patch.object(PhotoAgentService, "edit", side_effect=[
        EditResult(False, "1.jpg", None, error="failed"),
        ValueError("corrupt"), EditResult(True, "3.jpg", None),
    ]):
        assert _cmd_batch(args) == 1
    console = capsys.readouterr()
    assert "[1/3]" in console.err and "[3/3]" in console.err
    assert "2 failed" in console.out and "1 unchanged" in console.out


def test_exif_normalized_before_scoring_and_retouch(tmp_path):
    img = Image.new("RGB", (16, 10))
    exif = Image.Exif()
    exif[274] = 6
    src = tmp_path / "in.jpg"
    img.save(src, exif=exif)
    agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
    agent.config = {"retouch": {"enable": True}}
    agent._print_system_summary = Mock()
    agent._apply_style_reference_eval = Mock()
    agent.evaluator = Mock()
    agent.evaluator.score.side_effect = StopIteration
    with (
        patch("photoagent.retouch.choose_scene_and_style", return_value=("other", "none")) as pick,
        pytest.raises(StopIteration),
    ):
        PhotoAgentService(agent=agent).edit(
            EditRequest(str(src), str(tmp_path / "out.png"), gear="light", max_steps=1)
        )
    assert pick.call_args.args[0].size == (10, 16)
    assert agent._session_input_image.size == (10, 16)


def test_cascade_needs_a_distinct_capable_refiner():
    from photoagent.sub_agents.intelligent_router import RoutingContext

    editor = HybridImageEditor({"editors": [
        {"name": "demo", "model_type": "openai_image", "cost_tier": "cheap",
         "quality_tier": "high"},
        {"name": "cv2", "model_type": "cv2", "cost_tier": "free"},
    ]})
    ctx = RoutingContext({}, {}, ["demo", "cv2"], difficulty="hard")
    assert editor.router.compose_then_edit_models(ctx) is None


def test_sdk_custom_base_does_not_fall_back_to_other_credentials(monkeypatch):
    from photoagent.sub_agents.editor_pools import expand_custom_editors

    monkeypatch.delenv("TEST_RELAY_BASE", raising=False)
    with pytest.raises(ValueError, match="custom_edit.base_url"):
        expand_custom_editors({
            "custom_models": ["one"],
            "custom_edit": {"provider": "openai_image", "base_url": "env:TEST_RELAY_BASE"},
        })


def test_python_service_does_not_enable_http_request_logging():
    with (
        patch.object(logging.getLogger(), "handlers", []),
        patch("logging.basicConfig") as configure,
        patch.object(SimpleImageEditingAgent, "_load_config", return_value={}),
        patch("photoagent.sub_agents.model_manifest.assert_local_weights_ready",
              side_effect=StopIteration),
        pytest.raises(StopIteration),
    ):
        PhotoAgentService()._get_agent()
    configure.assert_not_called()


def test_cli_distinguishes_failed_attempts_and_unsaved_edits(capsys):
    res = EditResult(False, "out.jpg", None, error="failed")
    assert _report_edit(res, None) == 1
    assert "Saved" not in capsys.readouterr().out
    res.success = True
    res.usage = {"image_edits": {"custom": {"calls": 2, "failed": 1}},
                 "estimated_usd": 0.02, "wall_seconds": 1}
    assert _report_edit(res, None) == 3
    assert "2 generative attempts (1 failed)" in capsys.readouterr().out


def test_gear_retry_preserves_first_decision(tmp_path):
    service = PhotoAgentService()
    side = tmp_path / "edit.photoagent.json"

    def run(request, gear):
        kept = gear == "light"
        summary = {"rounds": [{"accepted": kept}]}
        side.write_text(json.dumps({"edit_summary": summary}))
        return EditResult(True, request.output_path, str(side), edits_applied=int(kept))

    with (
        patch.object(service, "_edit_once", side_effect=run),
        patch.object(service, "_gear_spec", return_value=(
            "standard", {"fallback_gear": "light"}, None,
        )),
    ):
        service.edit(EditRequest("in.jpg", "out.jpg"))
    saved = json.loads(side.read_text())
    assert saved["fallback_gear"] == "light"
    assert saved["previous_attempt"]["gear"] == "standard"
    assert not saved["previous_attempt"]["edit_summary"]["rounds"][0]["accepted"]
    assert saved["edit_summary"]["rounds"][0]["accepted"]


def test_custom_model_not_found_falls_through_to_valid_editor():
    from photoagent.sub_agents.editor_pools import expand_custom_editors

    config = {"custom_models": ["missing", "valid"]}
    expand_custom_editors(config)
    editor = HybridImageEditor({"editors": config["exec_editors"]})
    first = editor.registry.get_adapter("custom_missing")
    second = editor.registry.get_adapter("custom_valid")
    src = Image.new("RGB", (24, 16), "gray")
    changed = Image.new("RGB", src.size, "white")
    action = {"operation_type": "global_edit"}
    names = ["custom_missing", "custom_valid"]
    with (
        patch.object(editor, "_get_available_model_names", return_value=names),
        patch.object(editor.router, "route_with_fallback", return_value=names),
        patch.object(first, "edit", side_effect=RuntimeError("HTTP 404")) as missing,
        patch.object(second, "edit", return_value=changed) as valid,
    ):
        assert editor.edit(src, action) is changed
    assert action["metadata"]["selected_editor"] == names[1]
    missing.assert_called_once()
    valid.assert_called_once()
