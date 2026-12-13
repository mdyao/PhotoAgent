"""Provider layer + hosted editors against the offline mock server (no network, no keys)."""

import os
import secrets
import sys
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from mock_api_server import MockAPIServer  # noqa: E402

from photoagent import providers  # noqa: E402

_ALL_KEYS = [e for spec in providers.PROVIDERS.values() for e in spec.key_envs] + [
    "PHOTOAGENT_CONFIG", "FAL_KEY", "FAL_API_KEY", "BFL_API_KEY", "LIBTV_BASE_URL",
    "PIKA_API_KEY", "PHOTOAGENT_CUSTOM_EDIT_MODELS", "PHOTOAGENT_CUSTOM_EDIT_API_KEY",
    "OPENAI_API_BASE", "AZURE_OPENAI_ENDPOINT", "ANTHROPIC_BASE_URL",
    "PHOTOAGENT_VLM_PROVIDER", "PHOTOAGENT_VLM_MODEL", "OPENAI_PLANNER_MODEL", "FAL_BASE_URL",
]


def _clean_env(**kv):
    env = {k: v for k, v in os.environ.items() if k not in _ALL_KEYS}
    env["PHOTOAGENT_NO_DOTENV"] = "1"  # never read the developer's real .env in tests
    env.update(kv)
    return mock.patch.dict(os.environ, env, clear=True)


class TestResolve(unittest.TestCase):
    def test_no_key_raises_with_hint(self):
        with _clean_env():
            with self.assertRaises(providers.ProviderNotConfiguredError) as cm:
                providers.resolve_provider({})
            self.assertIn("OPENAI_API_KEY", str(cm.exception))

    def test_auto_prefers_first_available(self):
        with _clean_env(
            ANTHROPIC_API_KEY=secrets.token_hex(8), GEMINI_API_KEY=secrets.token_hex(8)
        ):
            r = providers.resolve_provider({"provider": "auto"})
            self.assertEqual(r.name, "anthropic")
            self.assertEqual(r.model, "claude-opus-5-5")

    def test_explicit_gemini_uses_openai_compat_endpoint(self):
        with _clean_env(GEMINI_API_KEY=secrets.token_hex(8)):
            r = providers.resolve_provider({"provider": "google", "model": "gemini-2.5-pro"})
            self.assertEqual(r.kind, "openai")
            self.assertIn("generativelanguage.googleapis.com", r.base_url)
            self.assertEqual(r.model, "gemini-2.5-pro")

    def test_env_indirection_and_custom_gateway(self):
        key = secrets.token_hex(8)
        with _clean_env(MY_KEY=key, MY_BASE="http://gw/v1"):
            r = providers.resolve_provider({"api_key": "env:MY_KEY", "base_url": "${MY_BASE}"})
            self.assertEqual((r.name, r.api_key, r.base_url), ("openai_compat", key, "http://gw/v1"))

    def test_local_server_needs_no_key(self):
        with _clean_env():
            r = providers.resolve_provider({"provider": "ollama"})
            self.assertEqual(r.base_url, "http://localhost:11434/v1")

    def test_unknown_provider(self):
        with _clean_env(OPENAI_API_KEY=secrets.token_hex(8)):
            with self.assertRaises(ValueError):
                providers.resolve_provider({"provider": "nope"})


class TestClientsAgainstMock(unittest.TestCase):
    def setUp(self):
        self.img = Image.new("RGB", (64, 48), (90, 120, 150))

    def test_openai_compatible_chat_with_images(self):
        with (
            MockAPIServer() as srv,
            _clean_env(OPENAI_API_KEY=secrets.token_hex(8), OPENAI_API_BASE=srv.url + "/v1"),
        ):
            c = providers.VLMClient({"provider": "openai"})
            out = c.chat("plan the edit", [self.img, self.img])
            self.assertIn("steps", out)
            body = srv.requests[-1]["body"]
            parts = body["messages"][-1]["content"]
            self.assertEqual(sum(p["type"] == "image_url" for p in parts), 2)
            self.assertIn("max_completion_tokens", body)

    def test_anthropic_native(self):
        with (
            MockAPIServer() as srv,
            _clean_env(ANTHROPIC_API_KEY=secrets.token_hex(8), ANTHROPIC_BASE_URL=srv.url),
        ):
            c = providers.VLMClient({"provider": "anthropic"})
            out = c.chat("plan the edit", [self.img], system="be terse")
            self.assertIn("steps", out)
            body = srv.requests[-1]["body"]
            self.assertEqual(body["model"], "claude-opus-5-5")
            self.assertNotIn("temperature", body)
            self.assertEqual(body["messages"][0]["content"][0]["type"], "image")
            self.assertEqual(body["system"], "be terse")

    def test_bad_key_surfaces_auth_error(self):
        import openai

        with MockAPIServer(require_key="right") as srv, \
                _clean_env(OPENAI_API_KEY=secrets.token_hex(8), OPENAI_API_BASE=srv.url + "/v1"):
            c = providers.VLMClient({"provider": "openai", "max_retries": 0})
            with self.assertRaises(openai.AuthenticationError):
                c.chat("hi")


class TestHostedEditors(unittest.TestCase):
    def setUp(self):
        self.img = Image.new("RGB", (64, 48), (90, 120, 150))

    def _assert_changed(self, out):
        self.assertEqual(out.size, self.img.size)
        self.assertNotEqual(out.tobytes(), self.img.tobytes())

    def test_fal(self):
        from photoagent.sub_agents.hosted_image_editors import FalImageEditor

        with MockAPIServer() as srv, _clean_env(FAL_KEY=secrets.token_hex(8)):
            ed = FalImageEditor(
                {
                    "model_id": "fal-ai/qwen-image-edit",
                    "base_url": srv.url,
                    "api_key": "env:FAL_KEY",
                }
            )
            self._assert_changed(ed.edit(self.img, {"description": "warmer"}))
            self.assertIn("image_url", srv.requests[0]["body"])
            ed2 = FalImageEditor(
                {
                    "model_id": "fal-ai/bytedance/seedream/v4/edit",
                    "base_url": srv.url,
                    "api_key": "env:FAL_KEY",
                }
            )
            self._assert_changed(ed2.edit(self.img, {"description": "warmer"}))
            self.assertIn("image_urls", srv.requests[-1]["body"])

    def test_dashscope(self):
        from photoagent.sub_agents.hosted_image_editors import DashScopeImageEditor

        with MockAPIServer() as srv, _clean_env(DASHSCOPE_API_KEY=secrets.token_hex(8)):
            ed = DashScopeImageEditor({"base_url": srv.url, "api_key": "env:DASHSCOPE_API_KEY"})
            self._assert_changed(ed.edit(self.img, {"description": "warmer"}))

    def test_openai_images_edit(self):
        from photoagent.sub_agents.execution import GPT4oImageEditor

        with (
            MockAPIServer() as srv,
            _clean_env(OPENAI_API_KEY=secrets.token_hex(8), OPENAI_API_BASE=srv.url + "/v1"),
        ):
            ed = GPT4oImageEditor({})
            self._assert_changed(ed.edit(self.img, {"description": "warmer"}))

    def test_missing_key_raises(self):
        from photoagent.sub_agents.hosted_image_editors import FalImageEditor

        with _clean_env():
            with self.assertRaises(RuntimeError):
                FalImageEditor({}).edit(self.img, {"description": "x"})


if __name__ == "__main__":
    unittest.main()


class TestUsageTracker(unittest.TestCase):
    def test_record_without_reset_does_not_deadlock(self):
        import threading

        from photoagent import usage

        usage._state.clear()
        t = threading.Thread(target=usage.record_edit, args=("x", "gpt-image-1", 1.0, True))
        t.start()
        t.join(timeout=5)
        self.assertFalse(t.is_alive(), "usage.record_edit deadlocked")
        s = usage.summary()
        self.assertEqual(s["image_edits"]["x"]["calls"], 1)
        self.assertAlmostEqual(s["image_edits"]["x"]["usd"], 0.042)
