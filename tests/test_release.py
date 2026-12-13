"""Release contracts that can be checked without network access or model weights."""

import json
import os
import secrets
from unittest.mock import patch

import pytest
from PIL import Image

from benchmarks._common import iter_directory_pairs, run_bench
from photoagent.config_loader import load_agent_config_file
from photoagent.errors import describe_user_error
from photoagent.providers import ProviderNotConfiguredError, VLMClient, resolve_provider
from photoagent.sub_agents import hosted_image_editors as hosted
from photoagent.sub_agents.evaluation import LocalUGCEvaluator, resize_image_simple
from photoagent.sub_agents.execution_api_editors import RelayImageEditor


def test_paper_preset():
    cfg = load_agent_config_file("paper")
    assert cfg["perceiver"]["model_id"] == "Qwen/Qwen3-VL-8B-Instruct"
    assert cfg["use_mcts"] and cfg["max_edit_rounds"] == 3
    assert cfg["search"]["max_simulations"] == 20 and cfg["search"]["max_depth"] == 3
    for ev in (cfg["evaluator"], cfg["evaluator"]["simple_evaluator"]):
        assert {k: v for k, v in ev["weights"].items() if v} == {
            "clip": 1,
            "aesthetic": 2,
            "imagereward": 2,
            "ugc": 0.8,
        }
        assert ev["ugc"]["enabled"] and ev["ugc"]["strict"]
        assert not ev["pairwise"].get("judge_vote_weight")


def test_reward_contract():
    evaluator = LocalUGCEvaluator({"device": "cpu", "strict": True})
    assert resize_image_simple(Image.new("RGB", (1000, 501))).size == (512, 256)
    assert resize_image_simple(Image.new("RGB", (1, 1025))).size == (1, 512)
    parse = evaluator._extract_rating_from_response
    assert parse("<answer> 3.25\n</answer>") == 3.25
    assert parse('<answer>{"rating": "4.5"}</answer>') == 4.5
    for bad in ("3", "<answer>6</answer>", "<answer>-1</answer>", "<answer>2/5</answer>"):
        assert parse(bad) is None
    for rating in (1, 3, 5):
        with patch.object(evaluator, "_evaluate_image_quality", return_value=("", rating)):
            assert evaluator.score(Image.new("RGB", (3, 2)))["overall_score"] == (rating - 1) / 4


def test_vllm_uses_only_its_own_key():
    with patch.dict(os.environ, {"API_TOKEN": secrets.token_hex(8)}, clear=True):
        evaluator = LocalUGCEvaluator({"vllm_base_url": "http://localhost:8100/v1"})
        with patch("requests.post") as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {
                "choices": [{"message": {"content": "<answer>3.25"}}]
            }
            assert evaluator.score(Image.new("RGB", (3, 2)))["rating"] == 3.25
            assert "Authorization" not in post.call_args.kwargs["headers"]
            assert not post.call_args.kwargs["allow_redirects"]


def test_relay_rejects_private_targets_before_sending():
    key = secrets.token_hex(8)
    cfg = {"api_key": key, "model": "demo", "base_url": "https://relay.example/v1"}
    with (
        patch.object(hosted.socket, "getaddrinfo", return_value=[(0, 0, 0, "", ("::1", 443))]),
        patch.object(hosted.socket, "create_connection") as connect,
    ):
        with pytest.raises(hosted.MediaError, match="Non-public"):
            RelayImageEditor(cfg).edit(Image.new("RGB", (2, 3)), {})
        with pytest.raises(hosted.MediaError, match="Non-public"):
            VLMClient({**cfg, "provider": "libtv"}).chat("test")
        connect.assert_not_called()


def test_relay_result_is_keyless():
    editor = RelayImageEditor(
        {
            "api_key": secrets.token_hex(8),
            "model": "demo",
            "base_url": "https://relay.example",
        }
    )
    img = Image.new("RGB", (3, 2))
    payload = json.dumps({"data": [{"url": "https://cdn.example/result"}]}).encode()
    with patch.object(
        hosted, "_media_request", side_effect=[payload, hosted.image_to_png_bytes(img)]
    ) as request:
        assert editor.edit(img, {}).size == img.size
        assert request.call_args.kwargs["headers"] == {}


def test_missing_named_key_and_errors_do_not_disclose_credentials():
    key = secrets.token_hex(8)
    with patch.dict(os.environ, {"OPENAI_API_KEY": key}, clear=True):
        with pytest.raises(ProviderNotConfiguredError):
            resolve_provider({"api_key": "env:OTHER", "base_url": "https://relay.example"})
        assert key not in repr(resolve_provider())
    error = type("AuthenticationError", (Exception,), {})(key)
    assert key not in describe_user_error(error)


def test_benchmark_with_mock_api(tmp_path):
    from tests.mock_api_server import MockAPIServer

    with pytest.raises(FileNotFoundError, match="No benchmark samples"):
        run_bench("empty", [], output_dir=str(tmp_path))
    Image.new("RGB", (96, 64), (110, 120, 140)).save(tmp_path / "one.png")
    (tmp_path / "one.txt").write_text("make it warmer")
    with (
        MockAPIServer() as server,
        patch.dict(
            os.environ,
            {
                "PHOTOAGENT_NO_DOTENV": "1",
                "OPENAI_API_KEY": secrets.token_hex(8),
                "PHOTOAGENT_HOME": str(tmp_path / "state"),
                "OPENAI_API_BASE": server.url + "/v1",
                "NO_PROXY": "127.0.0.1",
            },
            clear=True,
        ),
    ):
        report = run_bench(
            "editbench",
            iter_directory_pairs(str(tmp_path)),
            config_path="api",
            output_dir=str(tmp_path / "output"),
        )
    assert report.n_ok == report.n == 1, report.failures
    assert set(report.metrics_avg) == {"overall_score"}


def test_imscore_uses_model_preprocessing():
    from unittest.mock import MagicMock

    from photoagent.sub_agents import evaluation

    scorer = evaluation.MultimodalValueEvaluator.__new__(evaluation.MultimodalValueEvaluator)
    scorer.device = "cpu"
    scorer.current_instruction = "test"
    scorer.aesthetic_model = MagicMock()
    scorer.aesthetic_model.score.return_value.squeeze.return_value = 7.0
    scorer.imagereward_model = MagicMock()
    scorer.imagereward_model.score.return_value.squeeze.return_value = 0.0
    with patch.object(evaluation, "torch") as torch:
        image = Image.new("RGB", (96, 64))
        assert scorer._calculate_aesthetic_score(image) == 0.7
        assert scorer._calculate_imagereward_score(image) == 0.5
        assert all(c.args[0].shape == (64, 96, 3) for c in torch.from_numpy.call_args_list)
    scorer.aesthetic_model.score.assert_called_once()
    scorer.imagereward_model.score.assert_called_once()


def test_bfl_does_not_send_key_to_external_poll_origin():
    from photoagent.sub_agents.execution_api_editors import FluxAPIImageEditor

    key = secrets.token_hex(8)
    editor = FluxAPIImageEditor({"api_key": key})
    with patch("requests.post") as post, patch("requests.get") as get:
        post.return_value.status_code = 200
        post.return_value.json.return_value = {
            "id": "one",
            "polling_url": "https://example.org/status",
        }
        with pytest.raises(RuntimeError) as exc:
            editor.edit(Image.new("RGB", (3, 2)), {})
        assert key not in str(exc.value)
        assert not post.call_args.kwargs["allow_redirects"]
        get.assert_not_called()
