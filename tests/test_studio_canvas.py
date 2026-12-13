"""Offline smoke & security tests for the bundled PhotoAgent Studio (Infinite Canvas)."""

from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStudioCanvas(unittest.TestCase):
    def test_launcher_rejects_no_auth_on_non_loopback(self):
        from studio.run import parse_args

        args = parse_args(["--host", "127.0.0.1", "--port", "8810", "--no-auth"])
        self.assertTrue(args.no_auth)
        self.assertEqual(args.port, 8810)

        with self.assertRaises(SystemExit):
            parse_args(["--host", "0.0.0.0", "--no-auth"])

    def test_studio_server_static_assets_project_api_and_cpu_tools(self):
        with tempfile.TemporaryDirectory() as td:
            studio_home = Path(td) / "studio_home"
            env_patch = {
                "PHOTOAGENT_STUDIO_HOME": str(studio_home),
                "PHOTOAGENT_REQUIRE_AUTH": "0",
                "PHOTOAGENT_WEB_HOST": "127.0.0.1",
            }
            with mock.patch.dict(os.environ, env_patch, clear=False):
                # Reload studio modules under isolated temp home so tests never touch ~/.cache
                for mod_name in ("server", "photoagent_engine", "switch_hub"):
                    sys.modules.pop(mod_name, None)
                studio_dir = str(REPO_ROOT / "studio")
                if studio_dir not in sys.path:
                    sys.path.insert(0, studio_dir)
                import server as studio_server

                importlib.reload(studio_server)
                studio_server.init_db()

                httpd = studio_server.ThreadingHTTPServer(
                    ("127.0.0.1", 0), studio_server.PhotoAgentHandler
                )
                port = httpd.server_address[1]
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                try:
                    base = f"http://127.0.0.1:{port}"
                    with urllib.request.urlopen(f"{base}/", timeout=5) as r:
                        html = r.read().decode("utf-8")
                        self.assertEqual(r.status, 200)
                        self.assertIn("https://mdyao.github.io/PhotoAgent/static/showcase/", html)
                        self.assertNotIn('src="static/showcase/', html)

                    for asset in ("/static/app.js", "/static/styles.css", "/static/favicon.svg"):
                        with urllib.request.urlopen(f"{base}{asset}", timeout=5) as r:
                            self.assertEqual(r.status, 200, asset)

                    with urllib.request.urlopen(f"{base}/api/auth/status", timeout=5) as r:
                        auth = json.loads(r.read().decode("utf-8"))
                        self.assertFalse(auth["auth_required"])
                        self.assertTrue(auth["authenticated"])

                    req = urllib.request.Request(
                        f"{base}/api/projects",
                        data=json.dumps({"name": "Smoke Canvas"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5) as r:
                        proj = json.loads(r.read().decode("utf-8"))
                        self.assertIn(r.status, (200, 201))
                        pid = proj.get("id") or (proj.get("project") or {}).get("id")
                        self.assertTrue(pid)

                    self.assertTrue((studio_home / "state" / "photoagent_web.db").is_file())
                    self.assertFalse((REPO_ROOT / "studio" / "state").exists())
                    self.assertFalse((REPO_ROOT / "studio" / "data").exists())

                    # Verify zero-key local CPU tools run on synthetic image
                    img_path = Path(td) / "sample.png"
                    Image.new("RGB", (96, 64), (70, 100, 140)).save(img_path)
                    import photoagent_engine as studio_engine

                    out_color, meta_color = studio_engine.call_pro_color_adjust(
                        img_path, {"exposure": 0.2, "contrast": 0.1}
                    )
                    self.assertGreater(len(out_color), 100)
                    self.assertIsInstance(meta_color, dict)

                    out_crop, _ = studio_engine.call_smart_crop(img_path, {"aspect": "1:1"})
                    self.assertGreater(len(out_crop), 100)

                    out_up, _ = studio_engine.call_upscale(img_path, scale=2.0)
                    self.assertGreater(len(out_up), 100)
                finally:
                    httpd.shutdown()
                    httpd.server_close()
                    t.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
