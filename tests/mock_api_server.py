"""Tiny offline stand-in for hosted APIs, used by the end-to-end tests.

Serves (all on one port):
  POST /v1/chat/completions                 OpenAI-compatible chat (returns a plan / score JSON)
  POST /v1/images/edits                     OpenAI Images edit (returns a
    warmed-up copy of the input)
  POST /v1/messages                         Anthropic Messages API
  POST /fal-ai/<model>                      fal.ai sync endpoint
  POST /api/v1/services/aigc/multimodal-generation/generation   DashScope qwen-image-edit

Every request is appended to ``server.requests`` so tests can assert on payloads.
"""

from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

from PIL import Image, ImageEnhance

PLAN = {
    "steps": [
        {"prompt": "Warm up the color grading and add gentle contrast", "op_type": "color_grade"},
        {"prompt": "Slightly increase saturation for more vivid colors", "op_type": "color_grade"},
    ]
}


def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _edited(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
    im = ImageEnhance.Color(im).enhance(1.4)
    r, g, b = im.split()
    r = r.point(lambda v: min(255, v + 18))
    return Image.merge("RGB", (r, g, b))


def _warmth(b64s: List[str]) -> float:
    """Mock 'aesthetic': warmer + more saturated images score higher."""
    if not b64s:
        return 5.0
    with Image.open(io.BytesIO(base64.b64decode(b64s[-1]))) as im:
        import numpy as np

        r, g, b = np.asarray(im.convert("RGB"), dtype=float).reshape(-1, 3).mean(axis=0)
    return max(1.0, min(10.0, 5.0 + (r - b) / 20.0))


def _reply_text(prompt: str, b64s: List[str] = ()) -> str:
    p = prompt.lower()
    if "reviewing an edit of a real personal photo" in p:
        # Pairwise judge: edited image wins if it is warmer than the original.
        if len(b64s) >= 2 and _warmth(b64s[-1:]) > _warmth(b64s[:1]) + 0.1:
            return json.dumps({"better": "2", "margin": 2, "faithful": True, "problems": ""})
        return json.dumps({"better": "same", "margin": 0, "faithful": True, "problems": ""})
    if "rating the overall quality" in p:
        return json.dumps({"score": round(_warmth(list(b64s)), 2)})
    if p.startswith(("you judge image editing", "you are judging image editing")):
        if "json" in p:
            return json.dumps({"score": 0.8, "regions": []})
        return "0.8"
    if "classify image editing difficulty" in p:
        return "simple"
    return json.dumps(PLAN)


class _Handler(BaseHTTPRequestHandler):
    server_version = "MockAPI/1.0"

    def log_message(self, *a):  # keep test output clean
        pass

    def _json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _store(self, img: Image.Image) -> str:
        return "data:image/png;base64," + _png_b64(img)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")
        rec: Dict[str, Any] = {"path": self.path, "headers": dict(self.headers)}
        self.server.requests.append(rec)  # type: ignore[attr-defined]
        auth = self.headers.get("Authorization", "") + self.headers.get("x-api-key", "")
        if self.server.require_key and self.server.require_key not in auth:  # type: ignore[attr-defined]
            return self._json(401, {"error": {"message": "Incorrect API key provided"}})

        if self.path.endswith("/images/edits"):
            img_bytes = _multipart_file(raw, ctype)
            rec["kind"] = "images.edit"
            return self._json(200, {"data": [{"b64_json": _png_b64(_edited(img_bytes))}]})

        body = json.loads(raw or b"{}")
        rec["body"] = body
        if self.path.endswith("/chat/completions"):
            texts, imgs = [], []
            for m in body.get("messages", []):
                if isinstance(m.get("content"), list):
                    imgs += [x["image_url"]["url"].split(",", 1)[1]
                             for x in m["content"] if x.get("type") == "image_url"]
                c = m.get("content")
                texts.append(c if isinstance(c, str) else " ".join(
                    x.get("text", "") for x in c if x.get("type") == "text"))
            rec["kind"] = "chat"
            return self._json(
                200,
                {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model"),
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": _reply_text(" ".join(texts), imgs),
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )
        if self.path.endswith("/messages"):
            blocks = [c for m in body.get("messages", [])
                      for c in (m.get("content") if isinstance(m.get("content"), list) else [])]
            text = " ".join(c.get("text", "") for c in blocks if c.get("type") == "text")
            imgs = [c["source"]["data"] for c in blocks if c.get("type") == "image"]
            rec["kind"] = "anthropic"
            return self._json(200, {
                "id": "msg_x", "type": "message", "role": "assistant", "model": body.get("model"),
                "content": [{"type": "text", "text": _reply_text(text, imgs)}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            })
        if self.path.startswith("/fal-ai/"):
            ref = body.get("image_url") or (body.get("image_urls") or [None])[0]
            rec["kind"] = "fal"
            img = _edited(base64.b64decode(ref.split(",", 1)[1]))
            return self._json(200, {"images": [{"url": self._store(img)}]})
        if "multimodal-generation" in self.path:
            content = body["input"]["messages"][0]["content"]
            ref = next(c["image"] for c in content if "image" in c)
            rec["kind"] = "dashscope"
            img = _edited(base64.b64decode(ref.split(",", 1)[1]))
            return self._json(200, {"output": {"choices": [
                {"message": {"role": "assistant", "content": [{"image": self._store(img)}]}}]}})
        return self._json(404, {"error": "unknown path " + self.path})


def _multipart_file(raw: bytes, ctype: str) -> bytes:
    boundary = ctype.split("boundary=", 1)[1].strip('"').encode()
    for part in raw.split(b"--" + boundary):
        head, _, data = part.partition(b"\r\n\r\n")
        if b'name="image' in head:
            return data.rsplit(b"\r\n", 1)[0]
    raise ValueError("no image part in multipart body")


class MockAPIServer:
    def __init__(self, require_key: str = ""):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.requests: List[Dict[str, Any]] = []  # type: ignore[attr-defined]
        self.httpd.require_key = require_key  # type: ignore[attr-defined]
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def requests(self) -> List[Dict[str, Any]]:
        return self.httpd.requests  # type: ignore[attr-defined]

    def __enter__(self) -> "MockAPIServer":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


if __name__ == "__main__":  # manual use: python tests/mock_api_server.py
    import time

    with MockAPIServer() as s:
        print(s.url, flush=True)
        while True:
            time.sleep(3600)
