"""Offline coverage for model loading, Pika jobs and relay registration."""

import base64
import io
import ipaddress
import json
import os
import secrets
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from PIL import Image

from photoagent import config_loader
from photoagent.doctor import run_doctor
from photoagent.providers import available_providers, resolve_provider
from photoagent.sub_agents import hosted_image_editors as hosted
from photoagent.sub_agents.editor_pools import expand_custom_editors, resolve_editor_profiles
from photoagent.sub_agents.editor_registry import EditorRegistry
from photoagent.sub_agents.execution_common import image_to_png_bytes
from photoagent.sub_agents.search import ImprovedMCTSSearcher, MCTSNode

HUB_ID = "Mingde/PhotoAgent-UGC-Reward-7B"


class TestPlanSelection(unittest.TestCase):
    def test_measured_prefix_can_still_stop_a_rollout(self):
        searcher = ImprovedMCTSSearcher(MagicMock(), MagicMock())
        root = MCTSNode(None, action={"description": "first"})
        child = MCTSNode(None, action={"description": "second"})
        root.add_child(child)
        searcher._backpropagate(child, 0.6)
        child._cached_score = 0.6
        self.assertEqual(searcher._best_path_actions(root), [root.action, child.action])
        root._cached_score = 0.8
        self.assertEqual(searcher._best_path_actions(root), [root.action])


@patch.dict(os.environ, {}, clear=True)
class TestRewardModel(unittest.TestCase):
    def test_repo_id(self):
        for value in (HUB_ID, "a/1", "Org_1.2/a-b.c_3"):
            self.assertTrue(config_loader._is_hf_repo_id(value))
        for value in ("", "local", "./dir", "/nonexistent/path", "~/dir", ".foo/bar",
                      "a/b/c", "a/..", "a/a..b", "a/.b", "-a/b", "a/b\n", "user/repo?x"):
            self.assertFalse(config_loader._is_hf_repo_id(value), value)

    def test_lazy_hub_loading_and_startup_weight(self):
        # Keep the test runnable in a CPU-only checkout without the ML packages.
        from photoagent.sub_agents import evaluation as ev

        transformers = MagicMock()
        with (
            patch.dict(sys.modules, {"transformers": transformers}),
            patch.object(ev, "torch", MagicMock()),
            patch.object(ev, "StoppingCriteriaList", MagicMock()),
        ):
            with patch.dict(ev._LOCAL_UGC_MODEL_SINGLETON, clear=True):
                os.environ["PHOTOAGENT_UGC_MODEL_PATH"] = HUB_ID
                evaluator = ev.LocalUGCEvaluator({"device": "cpu"})
                model = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained
                processor = transformers.AutoProcessor.from_pretrained
                with self.assertRaises(FileNotFoundError):
                    ev.LocalUGCEvaluator(
                        {"model_path": "/nonexistent/path"}
                    )._load_model_if_needed()
                model.assert_not_called()
                processor.assert_not_called()
                evaluator._load_model_if_needed()
                evaluator._load_model_if_needed()
                model.assert_called_once()
                self.assertEqual(model.call_args.args, (HUB_ID,))
                processor.assert_called_once_with(HUB_ID, use_fast=False)
                model.return_value.eval.assert_called_once_with()

                for cfg in ({"model_path": HUB_ID}, {"model_path": "/missing", "vllm_base_url": "https://v.example/v1"}):
                    combined = ev.CombinedQualityEvaluator.__new__(ev.CombinedQualityEvaluator)
                    combined.ugc_cfg = cfg
                    combined.ugc_evaluator = ev.LocalUGCEvaluator(cfg)
                    combined.weight_ugc = 0.8
                    combined._maybe_disable_ugc_for_missing_model()
                    self.assertEqual(combined.weight_ugc, 0.8)


class TestPika(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"PIKA_API_KEY": secrets.token_hex(8)}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.image = Image.new("RGB", (3, 4))
        self.png = image_to_png_bytes(self.image)
        self.upload = {"upload_url": "https://upload.example/put?sig=a", "url": "https://cdn.example/source"}
        self.editor = hosted.PikaImageEditor({"model": "nano-banana-3", "poll_interval": 0})
        for name in (
            "socket.getaddrinfo",
            "socket.create_connection",
            "ssl.create_default_context",
            "HTTPSConnection",
        ):
            mock = patch(f"{hosted.__name__}.{name}")
            setattr(self, name.split(".")[-1], mock.start())
            self.addCleanup(mock.stop)
        self.getaddrinfo.return_value = [(None, None, None, None, ("8.8.8.8", 443))]
        self.conn = self.HTTPSConnection.return_value

    def queue(self, *values):
        responses = []
        for value in values:
            data = value if isinstance(value, bytes) else json.dumps(value).encode()
            response = MagicMock()
            response.__enter__.return_value = response
            response.status = 200
            response.length = len(data)
            response.read.return_value = data
            responses.append(response)
        self.conn.getresponse.side_effect = responses
        return responses

    def test_upload_submit_poll_content(self):
        replies = self.queue(self.upload, b"", {"request_id": "job_1-a"}, {"status": "queued"},
                             {"status": "completed"}, self.png)
        self.assertEqual(self.editor.edit(self.image, {"prompt": "edit"}).size, self.image.size)
        calls = self.conn.request.call_args_list
        job = "/v1/media/jobs/job_1-a"
        self.assertEqual([call.args for call in calls], [
            ("POST", "/v1/media/uploads"), ("PUT", "/put?sig=a"),
            ("POST", "/v1/media/google/gemini-nano-banana-3/image-to-image"),
            ("GET", job), ("GET", job), ("GET", job + "/content"),
        ])
        self.assertEqual([call.args[0] for call in self.HTTPSConnection.call_args_list],
                         ["api.dev.pika.art", "upload.example"] + ["api.dev.pika.art"] * 4)
        self.assertEqual(self.create_connection.call_args.args[0], ("8.8.8.8", 443))
        for i, call in enumerate(calls):
            self.assertEqual("X-API-Key" in call.kwargs["headers"], i != 1)
        self.assertEqual(
            json.loads(calls[0].kwargs["body"]),
            {"content_type": "image/png", "size_bytes": len(self.png)},
        )
        self.assertEqual(calls[1].kwargs["body"], self.png)
        self.assertEqual(
            json.loads(calls[2].kwargs["body"]),
            {"prompt": "edit", "source_images": [self.upload["url"]]},
        )
        replies[-1].read.assert_called_once_with(20 * 1024 * 1024)

    def test_external_result_and_content_url_are_keyless(self):
        url = "https://cdn.example/result"
        for values in (
            ({"status": "completed", "output_url": url},),
            ({"status": "completed", "output": {"image": {"url": url}}},),
            ({"status": "completed"}, {"url": url}),
        ):
            self.queue(self.upload, b"", {"id": "j"}, *values, self.png)
            self.editor.edit(self.image, {})
            self.assertEqual(self.conn.request.call_args.args, ("GET", "/result"))
            self.assertEqual(self.conn.request.call_args.kwargs["headers"], {})

    def test_external_upload_and_result_cannot_target_loopback(self):
        def answers(host, port, **kwargs):
            address = "127.0.0.1" if host == "private.example" else "8.8.8.8"
            return [(0, 0, 0, "", (address, port))]

        self.getaddrinfo.side_effect = answers
        private = "https://private.example/secret"
        self.queue({**self.upload, "upload_url": private})
        with self.assertRaisesRegex(RuntimeError, "Non-public"):
            self.editor.edit(self.image, {})
        self.assertEqual(self.conn.request.call_count, 1)
        self.queue(
            self.upload, b"", {"request_id": "j"}, {"status": "completed", "output_url": private}
        )
        with self.assertRaisesRegex(RuntimeError, "Non-public"):
            self.editor.edit(self.image, {})
        self.assertEqual(self.conn.request.call_count, 5)

    def test_job_failure_and_timeout_do_not_resubmit(self):
        self.queue(self.upload, b"", {"request_id": "j"}, {"status": "failed"})
        with self.assertRaisesRegex(RuntimeError, "job failed"):
            self.editor.edit(self.image, {})
        self.assertEqual(self.conn.request.call_count, 4)
        self.editor.timeout = 0
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            self.editor.edit(self.image, {})
        self.assertEqual(self.conn.request.call_count, 4)

    def test_limit_and_redirect(self):
        for mode in ("length", "chunked", "redirect"):
            reply = self.queue(
                self.upload, b"", {"request_id": "j"}, {"status": "completed"}, self.png
            )[-1]
            if mode == "length":
                reply.length = hosted._MAX_IMAGE_BYTES + 1
            elif mode == "chunked":
                reply.length = None
                reply.read.return_value = MagicMock()
                reply.read.return_value.__len__.return_value = hosted._MAX_IMAGE_BYTES
                reply.isclosed.return_value = False
            else:
                reply.status = 302
            with self.assertRaisesRegex(RuntimeError, "too large|302"):
                self.editor.edit(self.image, {})
            if mode != "chunked":
                reply.read.assert_not_called()

    def test_invalid_paths_and_job_id(self):
        for model in (
            "../x",
            "x/./y",
            "x..y",
            "x?q",
            "x#y",
            " x",
            "x y",
            "x//y",
            "x/%2e",
            "/x",
            "x\\y",
        ):
            with self.assertRaises(ValueError):
                hosted.PikaImageEditor({"model": model})
        self.assertEqual(hosted.PikaImageEditor({"model": "custom/v1.2/m"}).model, "custom/v1.2/m")
        self.assertEqual(
            hosted.PikaImageEditor({"model": "nano-banana-2.1"}).model,
            "google/gemini-nano-banana-2.1",
        )
        self.queue(self.upload, b"", {"request_id": "../other"})
        with self.assertRaisesRegex(RuntimeError, "request_id"):
            self.editor.edit(self.image, {})
        self.assertEqual(self.conn.request.call_count, 3)

    def test_private_mixed_dns_and_invalid_urls(self):
        for address in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "fd00::1",
                        "::ffff:127.0.0.1", str(ipaddress.ip_address(0x64400001))):
            self.getaddrinfo.return_value = [
                (0, 0, 0, "", (ip, 443)) for ip in ("8.8.8.8", address)
            ]
            with self.assertRaises(ValueError):
                hosted._public_https_target("https://cdn.example/path")
        for url in ("file:///etc", "http://cdn.example", "https://user@cdn.example", "https://cdn.example\\@other"):
            with self.assertRaises(ValueError):
                hosted._public_https_target(url)
        self.create_connection.assert_not_called()


@patch.dict(os.environ, {}, clear=True)
class TestRelays(unittest.TestCase):
    def setUp(self):
        self.names = ["nano-banana-3", "gpt-image-2.6-flare", "flux-kontext-pro"]

    def test_env_registration_and_preset_isolation(self):
        os.environ.update(PHOTOAGENT_CUSTOM_EDIT_MODELS=", ".join(self.names + ["", self.names[0]]),
                          PHOTOAGENT_CUSTOM_EDIT_BASE_URL="https://relay.example/v1/",
                          PHOTOAGENT_CUSTOM_EDIT_API_KEY=secrets.token_hex(8))
        profiles = resolve_editor_profiles(config_loader.load_agent_config_file("api"), "exec")
        relay = [row for row in profiles if row["model_type"] == "openai_compat"]
        self.assertEqual([row["api_config"]["model"] for row in relay], self.names)
        registry = EditorRegistry.from_config(relay)
        self.assertEqual(len(registry.list_available_names()), 3)
        self.assertFalse(
            any(
                row["model_type"] == "openai_compat"
                for row in resolve_editor_profiles(
                    config_loader.load_agent_config_file("paper"), "exec"
                )
            )
        )

    def test_examples_and_custom_ids(self):
        rows = resolve_editor_profiles(
            config_loader.load_agent_config_file("examples/configs/libtv_and_custom_relay.yaml"),
            "exec",
        )
        self.assertIn("libtv", [row["name"] for row in rows])
        self.assertEqual(
            [row["api_config"]["model"] for row in rows if row["model_type"] == "openai_compat"],
            self.names,
        )
        pika = resolve_editor_profiles(
            config_loader.load_agent_config_file("examples/configs/pika_nano_banana.yaml"), "exec"
        )
        self.assertEqual(sum(row["model_type"] == "pika_api" for row in pika), 2)
        editor = {"custom_models": ["org/Model:v2", "org_Model_v2", "org/Model:v2"]}
        expand_custom_editors(editor)
        expand_custom_editors(editor)
        self.assertEqual(len({r["name"] for r in editor["exec_editors"]}), 2)
        self.assertEqual(
            [r["api_config"]["model"] for r in editor["exec_editors"]], editor["custom_models"][:2]
        )

    @patch("photoagent.sub_agents.hosted_image_editors._media_request")
    def test_libtv_and_explicit_relay_transports(self, post):
        os.environ["LIBTV_API_KEY"] = secrets.token_hex(8)
        self.assertNotIn("libtv", available_providers())
        os.environ["LIBTV_BASE_URL"] = "https://lib.example/v1"
        self.assertEqual(resolve_provider({"provider": "liblibai"}).name, "libtv")
        libtv_key = secrets.token_hex(8)
        os.environ["LIBTV_ACCESS_KEY"] = libtv_key
        self.assertEqual(resolve_provider({"provider": "libtv"}).api_key, libtv_key)
        rows = [
            {"name": "lib", "model_type": "libtv", "api_config": {"model": "any/name"}},
            {"name": "chat", "model_type": "openai_compat", "api_config": {
                "model": "Vendor:2", "base_url": "https://relay.example/v1",
                "api_key": "env:RELAY_KEY", "use_chat_completions": True,
            }},
        ]
        relay_key = secrets.token_hex(8)
        os.environ["RELAY_KEY"] = relay_key
        registry = EditorRegistry.from_config(rows)
        image = Image.new("RGB", (3, 2))
        encoded = base64.b64encode(image_to_png_bytes(image)).decode()
        post.return_value = json.dumps({"data": [{"b64_json": encoded}]}).encode()
        self.assertEqual(registry.get_adapter("lib").edit(image, {}).size, image.size)
        self.assertEqual(post.call_args.args, ("POST", "https://lib.example/v1/images/edits"))
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], f"Bearer {libtv_key}")
        self.assertIn(b"any/name", post.call_args.kwargs["body"])
        post.return_value = json.dumps({"choices": [{"message": {"images": [
            {"image_url": {"url": "data:image/png;base64," + encoded}},
        ]}}]}).encode()
        self.assertEqual(registry.get_adapter("chat").edit(image, {}).size, image.size)
        self.assertEqual(post.call_args.args, ("POST", "https://relay.example/v1/chat/completions"))
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], f"Bearer {relay_key}")
        self.assertEqual(json.loads(post.call_args.kwargs["body"])["model"], "Vendor:2")

    def test_doctor(self):
        key = secrets.token_hex(8)
        os.environ.update(
            PHOTOAGENT_NO_DOTENV="1",
            PIKA_API_KEY=key,
            LIBTV_ACCESS_KEY=key,
            LIBTV_BASE_URL="https://lib.example/v1",
            PHOTOAGENT_CUSTOM_EDIT_MODELS="a,b,a",
        )
        for path, expected in ((HUB_ID, "[x]"), (".", "[x]"), ("/nonexistent/path", "[ ]")):
            os.environ["PHOTOAGENT_UGC_MODEL_PATH"] = path
            with redirect_stdout(io.StringIO()) as output:
                run_doctor()
            report = output.getvalue()
            self.assertIn(f"{expected} PHOTOAGENT_UGC_MODEL_PATH", report)
            if path == HUB_ID:
                self.assertIn("configured Hub ID, access unverified", report)
            self.assertIn("[x] pika_api", report)
            self.assertIn("[x] libtv", report)
            self.assertIn("PHOTOAGENT_CUSTOM_EDIT_MODELS  a, b", report)
            self.assertNotIn(key, report)


if __name__ == "__main__":
    unittest.main()
