"""Offline regression checks for the shared service and optional backend entry points."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from photoagent import EditRequest, EditResult, PhotoAgentService, cli, demo
from photoagent.agent import SimpleImageEditingAgent
from photoagent.config_loader import load_agent_config_file
from photoagent.doctor import run_doctor
from photoagent.errors import InvalidRequest, UploadTooLarge
from photoagent.session_result import build_edit_session_result
from photoagent.types import BatchItemResult
from photoagent.validation import validate_image

STEP = dict(round=1, op="tone", tool="cv2", status="kept", gain=0.02)


def image_bytes(fmt="PNG", size=(16, 16)):
    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def src(tmp_path):
    path = tmp_path / "input.png"
    path.write_bytes(image_bytes())
    return path


def edit(request):
    out = Path(request.output_path)
    out.write_bytes(image_bytes())
    side = out.with_suffix(".photoagent.json")
    side.write_text('{"edit_summary":{"rounds":[{"prompt":"private"}]}}')
    return EditResult(True, str(out), str(side), edits_applied=1, trajectory=[STEP.copy()])


def test_public_result_never_copies_raw():
    class Sentinel:
        def __deepcopy__(self, memo):
            raise AssertionError("copied raw image")

    raw = {"final_image": Sentinel(), "edit_history": [{"before": Sentinel()}]}
    result = EditResult(True, "out", None, raw_result=raw)
    result.holistic = {"final": "agent", "candidates": [{"editor": "test", "problems": "private"}]}
    assert result.to_dict(include_raw=True)["raw_result"] is raw
    for public in (result.to_dict(), BatchItemResult("in", "out", True, edit=result).to_dict()):
        assert "raw_result" not in json.dumps(public)
        assert "private" not in json.dumps(public)


@pytest.mark.parametrize("reason,count,kind", [
    ("no_valid_candidates", 0, "failed"), ("no_valid_plans", 0, "failed"),
    ("no_available_actions", 0, "failed"), ("all_candidates_rejected", 0, "unchanged_vetoed"),
    ("no_valid_candidates", 1, "edited"), ("completed", 1, "edited"),
])
def test_session_exits(tmp_path, reason, count, kind):
    raw = build_edit_session_result(
        method="test", initial_score=0.1, final_score=0.1, total_improvement=0.0,
        edit_history=[{"score_after": 0.1}] * count, session_exit_kind=reason,
        current_image=None, output_path="out",
    )
    assert raw["exit_kind"] == kind
    assert raw["success"] == (kind != "failed")
    agent = SimpleNamespace(config={}, edit_image_with_instructions=Mock(return_value=raw))
    result = PhotoAgentService(agent=agent).edit(
        EditRequest("in", str(tmp_path / "out"), gear="none")
    )
    assert result.exit_kind == result.to_dict()["exit_kind"] == kind
    assert result.success == raw["success"]
    agent.edit_image_with_instructions.assert_called_once()


@pytest.mark.parametrize("options", [
    {"max_steps": value} for value in (0, -1, 21, 1.5, True, "2")
] + [{"quality": "unknown"}, {"quality": ""}, {"style": "missing"}])
def test_bad_options_cost_nothing(tmp_path, options):
    service = PhotoAgentService()
    output = tmp_path / "new" / "out.png"
    with (
        patch.object(service, "_get_agent") as get_agent,
        patch("photoagent.retouch.choose_scene_and_style") as scene,
        patch("photoagent.retouch.holistic_pass") as holistic,
        pytest.raises(ValueError),
    ):
        service.edit(EditRequest("missing.png", str(output), **options))
    for call in (get_agent, scene, holistic):
        call.assert_not_called()
    assert not output.parent.exists()


def test_direct_agent_and_cli_reject_empty_loop_before_io(tmp_path):
    agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
    agent.config = {"max_edit_rounds": 0}
    with pytest.raises(ValueError, match="max_steps"):
        agent.edit_image_with_instructions("missing", "out")
    with patch.object(cli, "_setup_logging") as setup, pytest.raises(SystemExit) as exc:
        cli.main(["edit", "missing", "--max-rounds", "0", "-o", str(tmp_path / "out")])
    assert exc.value.code == 2
    setup.assert_not_called()


def test_off_disables_retouch_and_best_respects_cap(tmp_path):
    agent = SimpleNamespace(
        config={"retouch": {"enable": True}, "max_edit_rounds": 20},
        edit_image_with_instructions=Mock(return_value={"success": True, "edits_applied": 1}),
    )
    with patch("photoagent.retouch.choose_scene_and_style") as scene:
        PhotoAgentService(agent=agent).edit(
            EditRequest("unused", str(tmp_path / "out"), gear="off", quality="best")
        )
    scene.assert_not_called()
    assert agent._session_gear == "none"
    assert agent.edit_image_with_instructions.call_args.kwargs["max_steps"] == 20


def test_owned_agent_releases_state_after_error(tmp_path):
    agent = SimpleImageEditingAgent.__new__(SimpleImageEditingAgent)
    agent.config = {}
    agent.evaluator = Mock(_pair_base_cache={"x": 1}, _face_guard=Mock(_cache={"x": 2}))
    agent.simple_evaluator = agent.mcts_searcher = None
    agent._session_input_image = object()
    agent._last_reflexion_hint = "old"
    agent.edit_image_with_instructions = Mock(side_effect=RuntimeError)
    service = PhotoAgentService()
    with patch("photoagent.agent.SimpleImageEditingAgent", return_value=agent):
        with pytest.raises(RuntimeError):
            service.edit(EditRequest("unused", str(tmp_path / "out")))
    assert agent._session_input_image is agent._last_reflexion_hint is None
    assert not agent.evaluator._pair_base_cache and not agent.evaluator._face_guard._cache


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_image_guard_checks_content_and_bytes(src, fmt):
    src.write_bytes(image_bytes(fmt))
    validate_image(src)
    with pytest.raises(UploadTooLarge):
        validate_image(src, 1)


def test_image_guard_rejects_animation_and_pixel_bombs(src):
    Image.new("RGB", (8, 8)).save(
        src, save_all=True, append_images=[Image.new("RGB", (8, 8), "red")]
    )
    with pytest.raises(InvalidRequest):
        validate_image(src)
    with patch("PIL.Image.open") as opened:
        image = opened.return_value.__enter__.return_value
        image.size = image.width, image.height = (7000, 6000)
        with pytest.raises(InvalidRequest):
            validate_image(src)
        image.load.assert_not_called()


@pytest.fixture
def api(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from photoagent import api_server as server

    service = Mock(edit=Mock(side_effect=edit))
    monkeypatch.setattr(server, "_service", service)
    monkeypatch.setattr(server.tempfile, "tempdir", str(tmp_path))
    with TestClient(server.app) as client:
        yield server, client, service
    assert not server._jobs
    assert not list(tmp_path.glob("photoagent_*"))


def post(client, data=None, content=None):
    return client.post(
        "/v1/edit", data=data or {}, files={"file": ("photo.jpg", content or image_bytes())}
    )


def test_api_rejects_before_edit_lock(api, monkeypatch):
    server, client, service = api
    lock = Mock()
    monkeypatch.setattr(server, "_lock", lock)
    for body in (b"bad", image_bytes("GIF"), image_bytes("JPEG")[:-8],
                 image_bytes(size=(8193, 1))):
        assert post(client, content=body).status_code == 400
    for bad in (
        {"max_steps": "x"}, {"max_steps": "0"}, {"max_steps": "1.0"},
        {"quality": "slow"}, {"style": "bad"},
    ):
        assert post(client, bad).status_code == 400
    monkeypatch.setattr(server, "_MAX_UPLOAD", 16)
    with patch("photoagent.validation.validate_image") as decode:
        assert post(client).status_code == 413
        headers = {"content-type": "multipart/form-data; boundary=x"}
        chunks = iter([b'--x\r\nContent-Disposition: form-data; name="file"; filename="x"\r\n\r\n',
                       b"x" * 70000, b"\r\n--x--\r\n"])
        assert client.post("/v1/edit", headers=headers, content=chunks).status_code == 413
        decode.assert_not_called()
    lock.acquire.assert_not_called()
    service.edit.assert_not_called()
    assert not server._jobs


def test_api_partial_copy_cleanup_and_admission(api, monkeypatch, tmp_path):
    server, client, service = api
    monkeypatch.setattr(server, "_pending", threading.BoundedSemaphore(1))
    with server._pending:
        assert post(client, content=b"bad").status_code == 429
    monkeypatch.setattr(server, "_MAX_UPLOAD", 1024 * 1024)
    file = SimpleNamespace(size=None, file=io.BytesIO(b"x" * (server._MAX_UPLOAD + 1)))
    with pytest.raises(UploadTooLarge):
        server._run_edit(file, "", "", None, "balanced", "")
    assert not list(tmp_path.glob("photoagent_*"))
    service.edit.assert_not_called()


def test_api_trajectory_style_and_job_lifetime(api, monkeypatch):
    server, client, service = api
    monkeypatch.setattr(server, "_MAX_JOBS", 1)
    first = post(client, {"style": "warm_film", "quality": "fast"})
    assert first.status_code == 200, first.text
    data = first.json()
    assert data["result"]["trajectory"] == [STEP]
    assert data["result"]["exit_kind"] == "edited"
    assert "output_path" not in first.text and "private" not in first.text
    req = service.edit.call_args.args[0]
    assert (req.style, req.quality) == ("warm_film", "fast")
    assert not Path(req.input_path).exists()
    assert client.get(data["image_url"]).content == image_bytes()
    second = post(client).json()
    assert client.get(data["image_url"]).status_code == 404
    assert not Path(req.output_path).parent.exists()
    job = server._jobs[second["job_id"]]
    job.created -= server._JOB_TTL + 1
    assert client.get(second["image_url"]).status_code == 404
    assert not job.path.parent.exists()


def test_download_in_progress_survives_eviction(api, monkeypatch):
    server, client, _ = api
    monkeypatch.setattr(server, "_MAX_JOBS", 1)
    first = post(client).json()
    download = server.job_image(first["job_id"])
    path = Path(download.path)
    assert post(client).status_code == 200
    assert first["job_id"] not in server._jobs
    assert path.exists()
    messages = []

    async def send(message):
        messages.append(message)

    async def receive():
        await asyncio.Event().wait()  # The client stays connected until the transfer completes.

    asyncio.run(download({"type": "http", "method": "GET", "headers": []}, receive, send))
    assert messages[-1]["body"] == image_bytes()
    assert not path.parent.exists()


@pytest.mark.parametrize("failure", ["failed", "missing", "json"])
def test_api_never_publishes_failed_edits(api, failure, tmp_path):
    server, client, service = api

    def broken(request):
        result = edit(request)
        if failure == "failed":
            result.success = False
        elif failure == "json":
            result.final_score = float("nan")
        else:
            Path(result.output_path).unlink()
        return result

    service.edit.side_effect = broken
    assert post(client).status_code == 500
    assert not server._jobs
    assert not list(tmp_path.glob("photoagent_*"))


@pytest.mark.parametrize("error,code", [
    ("APITimeoutError", 504), ("RateLimitError", 429), ("APIConnectionError", 502),
    ("ProviderNotConfiguredError", 500), ("RuntimeError", 500),
])
def test_api_redacts_errors(api, error, code):
    _, client, service = api
    service.edit.side_effect = type(error, (Exception,), {})("/private/key")
    response = post(client)
    assert response.status_code == code
    assert "private" not in response.text


@pytest.fixture
def gradio(monkeypatch):
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    gr = pytest.importorskip("gradio")
    monkeypatch.setattr(demo, "_jobs", deque(maxlen=1))
    yield gr
    while demo._jobs:
        demo._jobs.pop().cleanup()


def test_demo_components(gradio):
    ui = demo.build_demo()
    fields = {c["props"].get("label"): c["props"] for c in ui.config["components"]}
    slider = fields["Max rounds (0 = preset / gear default)"]
    assert (slider["minimum"], slider["maximum"], slider["value"]) == (0, 5, 0)
    assert fields["Quality"]["value"] == "balanced"
    assert fields["Style"]["value"] == "preset default"
    assert "warm_film" in str(fields["Style"]["choices"])


@pytest.mark.parametrize("preset", ["paper", "api"])
def test_demo_zero_rounds_and_trajectory(gradio, monkeypatch, src, preset):
    agent = SimpleNamespace(config=load_agent_config_file(preset))

    def run(**kwargs):
        assert (kwargs["max_steps"] or agent.config["max_edit_rounds"]) == 3
        Path(kwargs["output_path"]).write_bytes(image_bytes())
        return {"success": True, "edits_applied": 1, "trajectory": [STEP]}

    agent.edit_image_with_instructions = run
    monkeypatch.setattr(demo, "_service", PhotoAgentService(agent=agent))
    pair, summary, history = demo._edit(str(src), "", "preset default", 0)
    assert history == [STEP] and "edited" in summary
    assert Path(pair[1]).exists()
    service = Mock(edit=Mock(side_effect=edit))
    monkeypatch.setattr(demo, "_service", service)
    _, _, history = demo._edit(str(src), "", "none", 2, "auto", "fast")
    req = service.edit.call_args.args[0]
    assert (req.style, req.quality, req.max_steps) == ("auto", "fast", 2)
    assert history == [STEP]
    assert not Path(pair[1]).parent.exists()


def test_demo_invalid_input_and_failed_edit(gradio, monkeypatch, src):
    service = Mock(edit=Mock(return_value=EditResult(False, "old", None)))
    monkeypatch.setattr(demo, "_service", service)
    with pytest.raises(gradio.Error):
        demo._edit(str(src), "", "none", 0)
    assert not Path(service.edit.call_args.args[0].output_path).parent.exists()
    src.write_bytes(b"bad")
    with pytest.raises(gradio.Error):
        demo._edit(str(src), "", "none", 0)
    service.edit.assert_called_once()


@pytest.fixture
def mcp(monkeypatch, tmp_path):
    pytest.importorskip("mcp")
    from photoagent import mcp_server

    monkeypatch.setenv("PHOTOAGENT_MCP_ALLOWED_DIR", str(tmp_path))
    monkeypatch.setattr(mcp_server, "_service", Mock(edit=Mock(side_effect=edit)))
    return mcp_server


def test_mcp_no_clobber_including_links_and_sidecars(mcp, src, tmp_path):
    old = tmp_path / "existing.png"
    old.write_bytes(b"keep")
    alias = tmp_path / "alias.png"
    os.link(src, alias)
    link = tmp_path / "link.png"
    link.symlink_to(src)
    for path in (src, old, alias, link):
        with pytest.raises((FileExistsError, ValueError)):
            mcp.edit_photo(str(src), output_path=str(path))
    for suffix in (".holistic.png", ".photoagent.json"):
        other = tmp_path / ("out" + suffix)
        other.write_bytes(b"keep")
        with pytest.raises(FileExistsError):
            mcp.edit_photo(str(src), output_path=str(tmp_path / "out.png"))
        assert other.read_bytes() == b"keep"
        other.unlink()
    assert old.read_bytes() == b"keep" and src.read_bytes() == image_bytes()
    mcp._service.edit.assert_not_called()


def test_mcp_root_and_input_checks(mcp, tmp_path, src, monkeypatch):
    root = tmp_path / "allowed"
    root.mkdir()
    monkeypatch.setenv("PHOTOAGENT_MCP_ALLOWED_DIR", str(root))
    local = root / "local.png"
    local.write_bytes(image_bytes())
    link = root / "escape"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        mcp.edit_photo(str(link / src.name))
    with pytest.raises(ValueError):
        mcp.edit_photo(str(local), output_path=str(link / "out.png"))
    with pytest.raises(ValueError):
        mcp.edit_photo(str(local), output_path=str(root / "out.gif"))
    local.write_bytes(b"bad")
    with pytest.raises(ValueError):
        mcp.edit_photo(str(local))
    mcp._service.edit.assert_not_called()


def test_mcp_unique_outputs_and_locked_preview(mcp, src, monkeypatch):
    other = src.with_suffix(".jpg")
    other.write_bytes(image_bytes("JPEG"))
    preview = mcp._preview

    def checked(path):
        assert mcp._lock.locked()
        return preview(path)

    monkeypatch.setattr(mcp, "_preview", checked)
    paths = set()
    for path in (src, other, src):
        text, _ = mcp.edit_photo(str(path), style="warm_film")
        assert "Status: edited" in text and "Trajectory: R1 tone (cv2)" in text
        assert mcp._service.edit.call_args.args[0].style == "warm_film"
        paths.add(Path(text.splitlines()[0].removeprefix("Saved: ")))
    assert len(paths) == 3
    for path in paths:
        assert path.exists() and path.with_suffix(".photoagent.json").exists()


def test_mcp_racing_writer_and_save_failure(mcp, src, tmp_path):
    dest = tmp_path / "out.png"

    def race(request):
        result = edit(request)
        dest.write_bytes(b"competing output")
        return result

    mcp._service.edit.side_effect = race
    with pytest.raises(FileExistsError):
        mcp.edit_photo(str(src), output_path=str(dest))
    assert dest.read_bytes() == b"competing output"
    assert not dest.with_suffix(".photoagent.json").exists()
    assert not list(tmp_path.glob(".photoagent_*"))


@pytest.mark.parametrize("success,kind", [(False, "failed"), (True, "unchanged_vetoed")])
def test_mcp_exits(mcp, src, tmp_path, success, kind):
    def run(request):
        result = edit(request)
        result.edits_applied = 0
        result.success = success
        result.trajectory = []
        return result

    mcp._service.edit.side_effect = run
    dest = tmp_path / "out.png"
    response = mcp.edit_photo(str(src), output_path=str(dest))
    assert f"Status: {kind}" in response[0] and "equals" not in response[0]
    assert "Trajectory:" in response[0]
    assert dest.exists() == success
    assert len(response) == (2 if success else 1)


def test_mcp_provider_exception_discards_partial_outputs(mcp, src, tmp_path):
    dest = tmp_path / "out.png"

    def fail(request):
        edit(request)
        raise RuntimeError("/secret/path")

    mcp._service.edit.side_effect = fail
    text, = mcp.edit_photo(str(src), output_path=str(dest))
    assert "failed" in text and "secret" not in text
    assert not dest.exists() and not dest.with_suffix(".photoagent.json").exists()
    assert not list(tmp_path.glob(".photoagent_*"))


def test_doctor_stream_is_local(capsys):
    buf = io.StringIO()
    run_doctor(stream=buf)
    assert "no network checks" in buf.getvalue()
    assert not capsys.readouterr().out


def test_mcp_status_does_not_redirect_stdout(mcp):
    stdout = sys.stdout

    def check(stream):
        assert sys.stdout is stdout
        print("local status", file=stream)

    with patch("photoagent.doctor.run_doctor", side_effect=check):
        assert mcp.photoagent_status() == "local status\n"


def test_mcp_transport_signature_and_no_typeerror_retry(mcp, monkeypatch):
    monkeypatch.setenv("PHOTOAGENT_MCP_PORT", "1234")
    calls = []

    def modern(transport, port):
        calls.append((transport, port))
        raise TypeError("SDK error")

    server = SimpleNamespace(run=modern, settings=SimpleNamespace())
    monkeypatch.setattr(mcp, "server", server)
    with patch("logging.basicConfig"):
        with pytest.raises(TypeError, match="SDK error"):
            mcp.main(["--transport", "sse"])
        assert calls == [("sse", 1234)]
        server.run = lambda transport: calls.append((transport, server.settings.port))
        mcp.main(["--transport", "streamable-http"])
        assert calls[-1] == ("streamable-http", 1234)
