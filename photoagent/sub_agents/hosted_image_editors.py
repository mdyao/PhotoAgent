"""Hosted image-editing APIs that need nothing but an API key.

* :class:`PikaImageEditor`       – Pika asynchronous image-to-image API
* :class:`FalImageEditor`        – fal.ai (FLUX.1 Kontext, Qwen-Image-Edit, Seedream,
  Nano Banana, GPT-Image, Step1X-Edit … any fal model that takes an image + prompt)
* :class:`DashScopeImageEditor`  – Alibaba Cloud Model Studio ``qwen-image-edit``
* :class:`ArkImageEditor`        – Volcengine Ark / BytePlus ModelArk Seedream

All editors raise ``RuntimeError`` on failure so the router can fall back to the
next editor; none of them ever returns the input image unchanged on error.
"""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import logging
import re
import socket
import ssl
import time
from contextlib import closing
from http.client import HTTPSConnection
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import requests
from PIL import Image

from photoagent.sub_agents.execution_common import (
    extract_prompt,
    image_to_png_bytes,
    resolve_config_text,
    resolve_credential_and_endpoint,
)

logger = logging.getLogger(__name__)


def _data_uri(image: Image.Image, max_side: int = 2048) -> str:
    im = image.convert("RGB")
    if max_side and max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    return "data:image/png;base64," + base64.b64encode(image_to_png_bytes(im)).decode()


def _load_image_ref(ref: str, timeout: float = 120) -> Image.Image:
    """Load an image from a public HTTPS URL, a data URI or raw base64."""
    if ref.startswith("http://") or ref.startswith("https://"):
        raw = _media_request("GET", ref, headers={}, timeout=timeout)
    else:
        if ref.startswith("data:"):
            ref = ref.split(",", 1)[1]
        raw = base64.b64decode(ref, validate=True)
        if len(raw) > _MAX_IMAGE_BYTES:
            raise MediaError("Media response too large")
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


class _HostedEditorBase:
    NAME = "hosted"
    KEY_ENVS: tuple = ()
    BASE_ENVS: tuple = ()
    OFFICIAL_BASES: tuple = ()

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = dict(config or {})
        self.api_key = ""
        self.base_url = ""
        self.timeout = float(self.config.get("timeout", 300))
        self.max_retries = int(self.config.get("max_retries", 2))
        self.max_side = int(self.config.get("max_input_side", 2048))

    def _resolve_base_url(self, default_base_url: str) -> str:
        self.api_key, base_url = resolve_credential_and_endpoint(
            self.config,
            default_key_envs=self.KEY_ENVS,
            default_base_url=default_base_url,
            default_base_envs=self.BASE_ENVS,
            official_base_urls=self.OFFICIAL_BASES,
            base_fields=("base_url", "api_base"),
            allow_official_for_literal_key=True,
            require_explicit_base=bool(self.config.get("require_base_url")),
        )
        return base_url

    def is_available(self) -> bool:
        return bool(self.api_key and self.base_url)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        if not self.api_key:
            raise RuntimeError(f"{self.NAME}: no API key (set {' or '.join(self.KEY_ENVS)})")
        if not self.base_url:
            raise RuntimeError(f"{self.NAME}: gateway base_url is required but not configured")
        prompt = extract_prompt(action)
        last: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                t0 = time.time()
                out = self._edit_once(image, prompt)
                logger.info("%s edit done in %.1fs", self.NAME, time.time() - t0)
                return out
            except requests.HTTPError as e:
                code = e.response.status_code if e.response is not None else 0
                last = RuntimeError(f"HTTP {code}")
                logger.warning("%s attempt %d failed: HTTP %s", self.NAME, attempt, code)
                if code in (400, 401, 403, 404, 422):
                    break  # not retryable
            except Exception as e:  # network / parse errors
                last = e if isinstance(e, MediaError) else RuntimeError(
                    type(e).__name__
                )
                logger.warning("%s attempt %d failed: %s", self.NAME, attempt, last)
            if attempt < self.max_retries:
                time.sleep(min(2 * attempt, 8))
        raise RuntimeError(f"{self.NAME}: edit failed: {last}") from last

    def _edit_once(self, image: Image.Image, prompt: str) -> Image.Image:  # pragma: no cover
        raise NotImplementedError


class FalImageEditor(_HostedEditorBase):
    """fal.ai synchronous endpoint ``POST https://fal.run/<model_id>``.

    ``api_config``:
      model_id:    e.g. ``fal-ai/flux-pro/kontext`` (default), ``fal-ai/qwen-image-edit``,
                   ``fal-ai/bytedance/seedream/v4/edit``, ``fal-ai/nano-banana/edit``
      image_field: ``image_url`` (single) or ``image_urls`` (list); inferred from model_id
      extra_input: dict merged into the request body (guidance_scale, num_inference_steps …)
    """

    NAME = "fal"
    KEY_ENVS = ("FAL_KEY", "FAL_API_KEY")
    BASE_ENVS = ("FAL_BASE_URL",)
    DEFAULT_MODEL = "fal-ai/flux-pro/kontext"
    _LIST_FIELD_HINTS = ("seedream", "nano-banana", "gpt-image", "/edit-multi")

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.model_id = str(self.config.get("model_id") or self.DEFAULT_MODEL).strip("/")
        self.base_url = self._resolve_base_url("https://fal.run")
        field = self.config.get("image_field")
        if not field:
            field = (
                "image_urls"
                if any(h in self.model_id for h in self._LIST_FIELD_HINTS)
                else "image_url"
            )
        self.image_field = field
        self.NAME = f"fal:{self.model_id}"

    def _edit_once(self, image: Image.Image, prompt: str) -> Image.Image:
        uri = _data_uri(image, self.max_side)
        body: Dict[str, Any] = {"prompt": prompt, "num_images": 1}
        body[self.image_field] = [uri] if self.image_field.endswith("s") else uri
        body.update(self.config.get("extra_input") or {})
        r = requests.post(
            f"{self.base_url}/{self.model_id}",
            headers={"Authorization": f"Key {self.api_key}", "Content-Type": "application/json"},
            json=body,
            allow_redirects=False,
            timeout=self.timeout,
        )
        if not 200 <= r.status_code < 300:
            raise requests.HTTPError(response=r)
        data = r.json()
        images: List[Any] = data.get("images") or ([data["image"]] if data.get("image") else [])
        if not images:
            raise MediaError("no image in response")
        first = images[0]
        url = first.get("url") if isinstance(first, dict) else str(first)
        return _load_image_ref(url)


class DashScopeImageEditor(_HostedEditorBase):
    """Alibaba Cloud Model Studio (DashScope) ``qwen-image-edit`` family.

    ``api_config``: model (default ``qwen-image-edit``), region ``cn`` | ``intl``
    (or explicit ``base_url``), extra ``parameters`` (negative_prompt, watermark …).
    """

    NAME = "dashscope"
    KEY_ENVS = ("DASHSCOPE_API_KEY",)
    BASE_ENVS = ("DASHSCOPE_IMAGE_BASE_URL", "DASHSCOPE_BASE_URL")
    DEFAULT_MODEL = "qwen-image-edit"
    _BASES = {
        "cn": "https://dashscope.aliyuncs.com",
        "intl": "https://dashscope-intl.aliyuncs.com",
    }
    OFFICIAL_BASES = (
        "https://dashscope.aliyuncs.com",
        "https://dashscope-intl.aliyuncs.com",
    )

    @classmethod
    def resolve_region(cls, raw: Any) -> str:
        """Normalize DashScope region consistently across adapter, registry, and pools."""
        if raw is None:
            return "cn"
        if not isinstance(raw, str):
            raise ValueError(
                f"Unsupported DashScope region {raw!r}; expected one of: "
                + ", ".join(sorted(cls._BASES))
            )
        s = raw.strip().lower()
        if not s:
            return "cn"
        if s not in cls._BASES:
            raise ValueError(
                f"Unsupported DashScope region {raw!r}; expected one of: "
                + ", ".join(sorted(cls._BASES))
            )
        return s

    @classmethod
    def default_base_for_region(cls, raw: Any) -> str:
        return cls._BASES[cls.resolve_region(raw)]

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.model = str(self.config.get("model") or self.DEFAULT_MODEL)
        self.base_url = self._resolve_base_url(
            self.default_base_for_region(self.config.get("region"))
        )
        self.NAME = f"dashscope:{self.model}"

    def _edit_once(self, image: Image.Image, prompt: str) -> Image.Image:
        params = {"watermark": False}
        params.update(self.config.get("parameters") or {})
        body = {
            "model": self.model,
            "input": {"messages": [{"role": "user", "content": [
                {"image": _data_uri(image, self.max_side)},
                {"text": prompt},
            ]}]},
            "parameters": params,
        }
        r = requests.post(
            f"{self.base_url}/api/v1/services/aigc/multimodal-generation/generation",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=body,
            allow_redirects=False,
            timeout=self.timeout,
        )
        if not 200 <= r.status_code < 300:
            raise requests.HTTPError(response=r)
        data = r.json()
        for choice in (data.get("output") or {}).get("choices") or []:
            for part in (choice.get("message") or {}).get("content") or []:
                if isinstance(part, dict) and part.get("image"):
                    return _load_image_ref(part["image"])
        raise MediaError("no image in response")


class ArkImageEditor(_HostedEditorBase):
    """Volcengine Ark (China) / BytePlus ModelArk (international) Seedream image editing,
    ``POST {base_url}/images/generations`` with an input ``image``.

    ``api_config``: model (default ``doubao-seedream-4-0-250828``), base_url
    (default China endpoint; BytePlus: ``https://ark.ap-southeast.bytepluses.com/api/v3``),
    size (default ``2K``).
    """

    NAME = "ark"
    KEY_ENVS = ("ARK_API_KEY", "VOLCENGINE_API_KEY")
    BASE_ENVS = ("ARK_BASE_URL",)
    OFFICIAL_BASES = ("https://ark.ap-southeast.bytepluses.com/api/v3",)
    DEFAULT_MODEL = "doubao-seedream-4-0-250828"

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.model = resolve_config_text(self.config.get("model"), self.DEFAULT_MODEL)
        self.base_url = self._resolve_base_url("https://ark.cn-beijing.volces.com/api/v3")
        self.NAME = f"ark:{self.model}"

    def _edit_once(self, image: Image.Image, prompt: str) -> Image.Image:
        body = {
            "model": self.model,
            "prompt": prompt,
            "image": _data_uri(image, self.max_side),
            "size": self.config.get("size", "2K"),
            "response_format": "b64_json",
            "watermark": False,
        }
        r = requests.post(
            f"{self.base_url}/images/generations",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json=body,
            allow_redirects=False,
            timeout=self.timeout,
        )
        if not 200 <= r.status_code < 300:
            raise requests.HTTPError(response=r)
        items = r.json().get("data") or []
        if not items:
            raise MediaError("no image in response")
        item = items[0]
        return _load_image_ref(item.get("b64_json") or item.get("url"))


_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_AZURE_PLATFORM_IP = ipaddress.ip_address("168.63.129.16")


class MediaError(ValueError):
    """A diagnostic safe to show without exposing signed URLs or response bodies."""


def _public_https_target(url: str):
    """Validate all DNS answers and return a numeric address for the connection."""
    if not isinstance(url, str) or re.search(r"[\s\\#\x00-\x1f\x7f]", url):
        raise MediaError("Invalid media URL")
    try:
        parts = urlsplit(url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        raise MediaError("Invalid media URL") from None
    if port == 0:
        raise MediaError("Invalid media port")
    if parts.scheme != "https" or not host or parts.username is not None or "%" in host:
        raise MediaError("Expected a public HTTPS URL without credentials")
    port = parts.port or 443
    try:
        answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise MediaError("Unresolvable media host") from None
    if not answers:
        raise MediaError("Unresolvable media host")
    for answer in answers:
        ip = ipaddress.ip_address(answer[4][0])
        if isinstance(ip, ipaddress.IPv6Address):
            ip = ip.ipv4_mapped or ip
        if isinstance(ip, ipaddress.IPv6Address) and (
            ip.is_site_local or ip.sixtofour or ip.teredo
        ):
            raise MediaError("Non-public media host")
        if not ip.is_global or ip.is_multicast or ip.is_reserved or ip == _AZURE_PLATFORM_IP:
            raise MediaError("Non-public media host")
    return parts, answers[0][4][0]


def _media_request(method, url, *, headers, timeout, body=None, limit=_MAX_IMAGE_BYTES):
    """Pin DNS while retaining the original TLS identity and Host. Never auto-redirect."""
    parts, address = _public_https_target(url)
    port = parts.port or 443
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    context = ssl.create_default_context()
    with closing(HTTPSConnection(parts.hostname, port, timeout=timeout, context=context)) as conn:
        with socket.create_connection((address, port), timeout=timeout) as sock:
            conn.sock = context.wrap_socket(sock, server_hostname=parts.hostname)
            conn.request(method, target, body=body, headers=headers)
            with conn.getresponse() as response:
                if not 200 <= response.status < 300:
                    raise MediaError(f"Media request failed (HTTP {response.status})")
                if response.length is not None and response.length > limit:
                    raise MediaError("Media response too large")
                raw = response.read(limit)
                if len(raw) == limit and not response.isclosed():
                    raise MediaError("Media response too large")
                return raw


def relay_post(base_url: str, endpoint: str, key: str, timeout: float, **kwargs) -> dict:
    """Use Requests for multipart encoding only. Pin the destination as for Pika."""
    if "?" in base_url or "#" in base_url:
        raise MediaError("Invalid relay base URL")
    url = f"{base_url}/{endpoint}"
    try:
        req = requests.Request("POST", url, **kwargs).prepare()
        headers = {**req.headers, "Authorization": f"Bearer {key}"}
        raw = _media_request(
            "POST", url, headers=headers, body=req.body, timeout=timeout,
            limit=2 * _MAX_IMAGE_BYTES,
        )
        return json.loads(raw)
    except MediaError:
        raise
    except (ValueError, OSError, requests.RequestException) as exc:
        raise MediaError(f"Relay request failed ({type(exc).__name__})") from None


def _pika_output_url(result: dict) -> Optional[str]:
    """Handle nested media jobs and gateways returning flat image fields."""
    output = result.get("output") or {}
    if isinstance(output, str):
        return output
    url = result.get("output_url") or result.get("image_url") or output.get("url")
    if url:
        return url
    images = output.get("images") or result.get("images") or []
    image = output.get("image") or (images[0] if images else None)
    return image.get("url") if isinstance(image, dict) else image


class PikaImageEditor(_HostedEditorBase):
    """Pika media jobs. Only requests constructed against the API root get the key."""

    NAME = "pika_api"
    KEY_ENVS = ("PIKA_API_KEY",)
    BASE_ENVS = ("PIKA_API_BASE",)
    DEFAULT_MODEL = "google/gemini-nano-banana-3"
    DEFAULT_BASE = "https://api.dev.pika.art"

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        # Replaying a submitted job can incur a second charge.
        self.max_retries = 1
        self.poll_interval = float(self.config.get("poll_interval", 1.5))
        self.base_url = self._resolve_base_url(self.DEFAULT_BASE)
        if "?" in self.base_url or "#" in self.base_url:
            raise ValueError("Invalid Pika base URL")
        model = self.config.get("model", self.DEFAULT_MODEL)
        if not isinstance(model, str) or ".." in model or not all(
            re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part) for part in model.split("/")
        ):
            raise ValueError("Invalid Pika model path")
        if model in ("nano-banana-3", "nano-banana-2.1"):
            model = f"google/gemini-{model}"
        self.model = model

    def _edit_once(self, image: Image.Image, prompt: str) -> Image.Image:
        deadline = time.monotonic() + self.timeout
        root = f"{self.base_url}/v1/media"
        auth = {"X-API-Key": self.api_key}

        def remaining():
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise MediaError("Pika job timed out")
            return seconds

        def api(path, payload=None):
            headers = dict(auth)
            body = None
            if payload is not None:
                headers["Content-Type"] = "application/json"
                body = json.dumps(payload).encode()
            return json.loads(_media_request(
                "POST" if body else "GET", root + path, headers=headers,
                timeout=remaining(), body=body, limit=1024 * 1024,
            ))

        if self.max_side and max(image.size) > self.max_side:
            image = image.copy()
            image.thumbnail((self.max_side, self.max_side), Image.Resampling.LANCZOS)
        image_bytes = image_to_png_bytes(image)
        upload = api("/uploads", {"content_type": "image/png", "size_bytes": len(image_bytes)})
        source = upload.get("url") or upload.get("media_url") or upload.get("file_url")
        _public_https_target(source)
        _media_request(
            "PUT", upload.get("upload_url"), headers={"Content-Type": "image/png"},
            timeout=remaining(), body=image_bytes, limit=1024 * 1024,
        )
        payload = dict(self.config.get("extra_input") or {})
        payload.update(prompt=prompt, source_images=[source])
        job = api(f"/{self.model}/image-to-image", payload)
        job_id = job.get("request_id", job.get("id"))
        if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
            raise MediaError("Invalid Pika request_id")
        path = f"/jobs/{job_id}"
        while True:
            result = api(path)
            status = str(result.get("status", "")).lower()
            if status in ("completed", "succeeded", "done"):
                break
            if status not in (
                "queued",
                "pending",
                "processing",
                "running",
                "in_progress",
                "submitted",
            ):
                raise MediaError("Pika job failed or returned an unknown status")
            time.sleep(min(self.poll_interval, remaining()))

        url = _pika_output_url(result)
        if not url:
            raw = _media_request("GET", root + path + "/content", headers=auth, timeout=remaining())
            if raw.lstrip().startswith(b"{"):
                content = json.loads(raw)
                url = content.get("url") or content.get("output_url")
                if not url:
                    raw = base64.b64decode(content["b64_json"], validate=True)
        if url:
            raw = _media_request("GET", url, headers={}, timeout=remaining())
        with Image.open(io.BytesIO(raw)) as output:
            return output.convert("RGB")
