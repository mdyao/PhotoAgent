#!/usr/bin/env python3
"""PhotoAgent Switch Hub — Multi-Select Provider Router, Cloud API Adapters & Local CPU Lossless Engine.

Inspired by `cc-switch`, upgraded for multi-provider concurrent image editing:
  - Multiple provider profiles can be enabled simultaneously (Local services + N Cloud APIs).
  - Enabled image-edit models across all checked providers merge into one unified candidate pool.
  - VLM roles (Planner/Chat & Judge) automatically fail over across checked providers in priority order.
  - Visitor keys live in tab memory and request/job memory only. Browser storage retains
    non-secret settings. Explicitly saved owner
    profiles are stored at 0600 permissions with masked key responses.
  - Pure local Pillow/NumPy CPU implementations back `pil_light`, Pro Color Studio, 3D LUTs,
    Smart Crop, and 2x Upscale so lossless tools work in <0.25s even when all GPUs are offline.
"""
import base64
import concurrent.futures
import contextvars
import io
import functools
import http.client
import ipaddress
import socket
import json
import math
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

_STUDIO_HOME = Path(
    os.environ.get("PHOTOAGENT_STUDIO_HOME")
    or (
        Path(os.environ.get("PHOTOAGENT_HOME") or (Path.home() / ".cache" / "photoagent"))
        / "studio"
    )
)
STATE_DIR = Path(os.environ.get("PHOTOAGENT_STATE_DIR") or (_STUDIO_HOME / "state"))
OWNER_PROFILES_PATH = STATE_DIR / "switch_owner_profiles.json"
_OWNER_LOCK = threading.Lock()

CURRENT_SWITCH_CTX: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "photoagent_switch_ctx", default=None
)

API_EDITOR_PREFIX = "api::"

# ---------------- Built-in Provider Preset Templates (cc-switch style) ----------------
SWITCH_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "openai_relay",
        "name": "NewAPI / OneAPI / AIHubMix / 任意中转站",
        "badge": "⚡ 一键通吃",
        "protocol": "openai_compat",
        "base_url": "https://aihubmix.com/v1",
        "placeholder_url": "https://你的中转域名/v1",
        "vlm_planner_model": "gpt-4o",
        "vlm_judge_model": "gpt-4o-mini",
        "edit_models": [
            {"id": "gpt-image-1", "short": "GPT-Image-1", "adapter": "auto"},
            {"id": "gemini-2.5-flash-image-preview", "short": "Nano Banana", "adapter": "chat_image"},
            {"id": "flux-kontext-pro", "short": "Kontext Pro", "adapter": "auto"},
        ],
        "desc": "填写 OpenAI 兼容网关地址和密钥，按中转站实际命名批量添加任意模型 ID，并逐个选择适配器",
    },
    {
        "id": "pika_official",
        "name": "Pika 官方 API (Nano Banana 3 / 2.1)",
        "badge": "🍌 Pika API",
        "protocol": "pika_api",
        "base_url": "https://api.dev.pika.art",
        "placeholder_url": "https://api.dev.pika.art",
        "vlm_planner_model": "",
        "vlm_judge_model": "",
        "edit_models": [
            {"id": "google/gemini-nano-banana-3", "short": "Nano Banana 3", "adapter": "pika_api"},
            {"id": "google/gemini-nano-banana-2.1", "short": "Nano Banana 2.1", "adapter": "pika_api"},
        ],
        "desc": "Pika 官方开发者接口 (X-API-Key)，原生支持 Nano Banana 3 / 2.1 异步高清修图，可自由增填任意 Pika 模型路径",
    },
    {
        "id": "libtv",
        "name": "LibTV / LiblibAI 网关",
        "badge": "🎬 LibTV",
        "protocol": "openai_compat",
        "base_url": "",
        "placeholder_url": "https://api.libtv.ai/v1 (按控制台实际网关填写)",
        "vlm_planner_model": "",
        "vlm_judge_model": "",
        "edit_models": [
            {"id": "nano-banana-3", "short": "Nano Banana 3", "adapter": "auto"},
            {"id": "seedream-5.5", "short": "Seedream 5.5", "adapter": "auto"},
        ],
        "desc": "填入 LibTV Access Token 与网关地址，并按实际接口名自由填写多个改图模型（支持 Bearer Token 与 /v1/images/edits）",
    },
    {
        "id": "gemini_official",
        "name": "Google Gemini 官方直连",
        "badge": "♊ Nano Banana",
        "protocol": "gemini_native",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "placeholder_url": "https://generativelanguage.googleapis.com/v1beta",
        "vlm_planner_model": "gemini-2.5-pro",
        "vlm_judge_model": "gemini-2.5-flash",
        "edit_models": [
            {"id": "gemini-2.5-flash-image", "short": "Nano Banana", "adapter": "gemini_native"},
            {"id": "gemini-2.0-flash-exp-image-generation", "short": "Gemini 2.0 改图", "adapter": "gemini_native"},
        ],
        "desc": "Google AI Studio 官方 Key (AIza...)，原生支持 Gemini 视觉评委与 Nano Banana 图像精修",
    },
    {
        "id": "openrouter",
        "name": "OpenRouter 全球聚合",
        "badge": "🌐 多模聚合",
        "protocol": "openai_compat",
        "base_url": "https://openrouter.ai/api/v1",
        "placeholder_url": "https://openrouter.ai/api/v1",
        "vlm_planner_model": "google/gemini-2.5-pro",
        "vlm_judge_model": "google/gemini-2.5-flash",
        "edit_models": [
            {"id": "google/gemini-2.5-flash-image-preview", "short": "OR Nano Banana", "adapter": "chat_image"},
        ],
        "desc": "OpenRouter 一个 Key 调用全球主流 VLM 大脑及多模态图像生成/编辑模型",
    },
    {
        "id": "openai_official",
        "name": "OpenAI 官方直连",
        "badge": "🟢 GPT-Image",
        "protocol": "openai_compat",
        "base_url": "https://api.openai.com/v1",
        "placeholder_url": "https://api.openai.com/v1",
        "vlm_planner_model": "gpt-4o",
        "vlm_judge_model": "gpt-4o-mini",
        "edit_models": [
            {"id": "gpt-image-1", "short": "GPT-Image-1", "adapter": "openai_edits"},
        ],
        "desc": "OpenAI 官方接口，支持 GPT-4o 视觉规划评判与 gpt-image-1 图像精修/局部蒙版",
    },
    {
        "id": "volcengine_ark",
        "name": "火山方舟 (豆包 SeedEdit / Seedream)",
        "badge": "🌋 豆包改图",
        "protocol": "openai_compat",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "placeholder_url": "https://ark.cn-beijing.volces.com/api/v3",
        "vlm_planner_model": "doubao-1-5-vision-pro-32k-250115",
        "vlm_judge_model": "doubao-1-5-vision-pro-32k-250115",
        "edit_models": [
            {"id": "doubao-seededit-3-0-i2i-250628", "short": "豆包 SeedEdit 3", "adapter": "json_i2i"},
        ],
        "desc": "字节火山引擎方舟 API，支持豆包视觉大模型与 SeedEdit / Seedream 指令修图",
    },
    {
        "id": "siliconflow",
        "name": "硅基流动 SiliconFlow",
        "badge": "🟣 国内高速",
        "protocol": "openai_compat",
        "base_url": "https://api.siliconflow.cn/v1",
        "placeholder_url": "https://api.siliconflow.cn/v1",
        "vlm_planner_model": "Qwen/Qwen2.5-VL-72B-Instruct",
        "vlm_judge_model": "Qwen/Qwen2.5-VL-32B-Instruct",
        "edit_models": [
            {"id": "Qwen/Qwen-Image-Edit", "short": "SF QwenEdit", "adapter": "json_i2i"},
        ],
        "desc": "国内直连低延迟，高性价比 Qwen2.5-VL 视觉大脑/评委 + Qwen-Image-Edit 改图",
    },
    {
        "id": "dashscope",
        "name": "阿里百炼 DashScope",
        "badge": "🟠 通义千问",
        "protocol": "openai_compat",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "placeholder_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "vlm_planner_model": "qwen-vl-max-latest",
        "vlm_judge_model": "qwen-vl-plus-latest",
        "edit_models": [],
        "desc": "阿里云百炼 OpenAI 兼容接口，适合作为稳定高速的中文视觉大脑与评委（可与其他改图卡多选搭配）",
    },
    {
        "id": "fal_ai",
        "name": "fal.ai (FLUX Kontext Pro / Max)",
        "badge": "🎨 专精改图",
        "protocol": "fal_ai",
        "base_url": "https://fal.run",
        "placeholder_url": "https://fal.run",
        "vlm_planner_model": "",
        "vlm_judge_model": "",
        "edit_models": [
            {"id": "fal-ai/flux-pro/kontext", "short": "Kontext Pro", "adapter": "fal_ai"},
            {"id": "fal-ai/flux-pro/kontext/max", "short": "Kontext Max", "adapter": "fal_ai"},
        ],
        "desc": "专精闭源图像编辑（无 VLM，多选模式下与任意含 VLM 的供应商同时勾选即可组合使用）",
    },
]


# ---------------- Context Management ----------------
def set_switch_context(ctx: Optional[dict]) -> contextvars.Token:
    return CURRENT_SWITCH_CTX.set(ctx)


def reset_switch_context(token: contextvars.Token) -> None:
    CURRENT_SWITCH_CTX.reset(token)


def get_switch_context() -> Optional[dict]:
    return CURRENT_SWITCH_CTX.get()


def submit_with_ctx(pool: concurrent.futures.Executor, fn: Callable, *args, **kwargs) -> concurrent.futures.Future:
    """Propagate current `contextvars` (including active Switch config) into worker pool threads."""
    ctx = contextvars.copy_context()
    return pool.submit(ctx.run, fn, *args, **kwargs)


# ---------------- Security & Sanitization Helpers ----------------
Image.MAX_IMAGE_PIXELS = 40_000_000
IMAGE_TRANSFORMS = threading.Semaphore(4)


class ImageTooLarge(ValueError):
    pass


def check_image_size(width, height):
    if min(width, height) <= 0:
        raise ValueError("图片尺寸无效")
    if max(width, height) > 8192 or width * height > Image.MAX_IMAGE_PIXELS:
        raise ImageTooLarge("图片长边不能超过 8192 像素，总像素不能超过 4000 万")


def open_checked_image(source):
    try:
        image = Image.open(source, formats=("JPEG", "PNG", "WEBP"))
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageTooLarge("图片解码尺寸超限") from None
    except (OSError, SyntaxError, ValueError):
        raise ValueError("图片损坏或格式不受支持") from None
    try:
        check_image_size(*image.size)
        return image
    except ValueError:
        image.close()
        raise


def bounded_transform(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with IMAGE_TRANSFORMS:
            return fn(*args, **kwargs)
    return run


@bounded_transform
def validate_image_bytes(data):
    try:
        with open_checked_image(io.BytesIO(data)) as im:
            im.verify()
        with open_checked_image(io.BytesIO(data)) as im:
            im.load()
            return im.format, im.width, im.height
    except ImageTooLarge:
        raise
    except Exception:
        raise ValueError("仅支持有效的 PNG / JPEG / WebP 图片文件") from None


MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_IMAGE_JSON_BYTES = 32 * 1024 * 1024


def _resolve(host, port, allow_private):
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise ValueError("无法解析供应商地址") from None
    if not addresses:
        raise ValueError("无可用的供应商地址")
    for *_, addr in addresses:
        ip = ipaddress.ip_address(addr[0])
        if isinstance(ip, ipaddress.IPv6Address):
            ip = ip.ipv4_mapped or ip
        if not allow_private and (
            not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback
            or ip.is_link_local or ip.is_unspecified or getattr(ip, "is_site_local", False)
        ):
            raise ValueError("不允许访问非公网地址")
    return addresses


def validate_outbound_url(url, *, allow_private=False, resolve=True):
    if not isinstance(url, str) or re.search(r"[\\\x00-\x20\x7f]", url):
        raise ValueError("无效的目标 URL")
    try:
        parsed = urllib.parse.urlsplit(url)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        raise ValueError("无效的目标 URL") from None
    http_ok = allow_private or os.getenv("PHOTOAGENT_ALLOW_HTTP_PROVIDERS") == "1"
    if parsed.scheme != "https" and not (parsed.scheme == "http" and http_ok):
        raise ValueError("供应商必须使用 HTTPS")
    if not host or parsed.username is not None or "%" in host or port == 0:
        raise ValueError("无效的目标主机")
    if resolve:
        _resolve(host, port or (443 if parsed.scheme == "https" else 80), allow_private)
    return url


def validate_provider_url(raw_url: str, *, api_key="", resolve=True) -> str:
    url = str(raw_url or "").strip().rstrip("/")
    decoded = urllib.parse.unquote(url)
    if (any(c in decoded for c in "?#@") or (api_key and api_key in decoded)
            or re.search(r"/(?:sk-|AIza|(?:api[_-]?key|token|secret|bearer)(?:[/:=_-]|$))", decoded, re.I)
            or re.search(r"/[A-Za-z0-9_-]{32,}(?:/|$)", decoded)):
        raise ValueError("Base URL 不能包含凭据、查询参数或片段")
    return validate_outbound_url(url, resolve=resolve)


def read_bounded(resp, max_bytes):
    if max_bytes < 0:
        raise ValueError("响应上限无效")
    size = getattr(resp, "headers", {}).get("Content-Length")
    if size and int(size) > max_bytes:
        raise ValueError("响应体积超限")
    data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("响应体积超限")
    return data


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 3

    def __init__(self, allow_private=False):
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newurl = urllib.parse.urljoin(req.full_url, newurl)
        validate_outbound_url(newurl, allow_private=self.allow_private)
        count = getattr(req, "_redirect_count", 0) + 1
        if count > self.max_redirections:
            raise ValueError("重定向次数超限")
        src, dst = map(urllib.parse.urlsplit, (req.full_url, newurl))
        if (src.scheme, src.netloc) != (dst.scheme, dst.netloc):
            if self.allow_private or req.data is not None or any(
                k.lower() in ("authorization", "x-goog-api-key", "cookie", "x-api-key")
                for k, _ in req.header_items()
            ):
                raise ValueError("拒绝跨站重定向凭据或请求体")
        target = super().redirect_request(req, fp, code, msg, headers, newurl)
        target._redirect_count = count
        return target

    def http_error_302(self, req, fp, code, msg, headers):
        # urllib's default handler drains the entire redirect body.
        try:
            location = headers.get("Location") or headers.get("URI")
            if not location:
                raise ValueError("无效的重定向")
            target = self.redirect_request(req, fp, code, msg, headers, location)
        finally:
            fp.close()
        return self.parent.open(target, timeout=req.timeout)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _public_connection(address, timeout, source_address=None):
    # Resolve again at connect time, dial only validated IPs and preserve TLS SNI.
    for family, kind, proto, _, addr in _resolve(*address, allow_private=False):
        sock = socket.socket(family, kind, proto)
        try:
            sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(addr)
            return sock
        except OSError:
            sock.close()
    raise OSError("无法连接供应商")


class _PublicConnectionMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._create_connection = _public_connection


class _PublicHTTP(_PublicConnectionMixin, http.client.HTTPConnection):
    pass


class _PublicHTTPS(_PublicConnectionMixin, http.client.HTTPSConnection):
    pass


class _HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_PublicHTTP, req)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_PublicHTTPS, req)


def open_outbound(req, *, timeout, allow_private=False):
    validate_outbound_url(req.full_url, allow_private=allow_private)
    handlers = [urllib.request.ProxyHandler({}), SafeRedirectHandler(allow_private)]
    if not allow_private:
        handlers.extend([_HTTPHandler(), _HTTPSHandler()])
    return urllib.request.build_opener(*handlers).open(req, timeout=timeout)


def mask_api_key(key: str) -> str:
    k = str(key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "••••"
    return f"{k[:4]}••••{k[-4:]}"


def _redact_secrets(msg: str, secrets: List[str]) -> str:
    out = str(msg or "")
    for s in secrets:
        s_clean = str(s or "").strip()
        if s_clean and s_clean in out:
            out = out.replace(s_clean, mask_api_key(s_clean))
    return out


def make_api_editor_id(profile_id: str, model_id: str) -> str:
    return f"{API_EDITOR_PREFIX}{profile_id}::{model_id}"


def is_api_editor_id(editor_id: str) -> bool:
    return str(editor_id or "").startswith(API_EDITOR_PREFIX)


def parse_api_editor_id(editor_id: str) -> Tuple[str, str]:
    rest = str(editor_id or "")[len(API_EDITOR_PREFIX):]
    if "::" not in rest:
        return "", rest
    pid, mid = rest.split("::", 1)
    return pid, mid


PROTOCOLS = ("openai_compat", "gemini_native", "fal_ai", "pika_api")
EDITOR_ADAPTERS = ("auto", "openai_edits", "chat_image", "json_i2i", "gemini_native", "fal_ai", "pika_api")


def parse_bulk_model_names(text: str, default_adapter: str = "auto") -> List[dict]:
    """Keep the first alias and the original order of case-sensitive model IDs."""
    models = {}
    for entry in re.split(r"[,，;；\r\n]+", text or ""):
        parts = re.split(r"[|=]", entry, maxsplit=1)
        mid = parts[0].strip()
        alias = parts[1].strip() if len(parts) > 1 else ""
        if mid and mid not in models:
            models[mid] = {"id": mid, "short": alias or mid.split("/")[-1], "adapter": default_adapter}
    return list(models.values())


def _pika_model_path(mid: str) -> str:
    if not isinstance(mid, str) or ".." in mid or not all(
        re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part) for part in mid.split("/")
    ):
        raise ValueError("Pika 模型路径无效")
    if mid in ("nano-banana-3", "nano-banana-2.1"):
        return "google/gemini-" + mid
    return mid


# ---------------- Server-Side Owner Profiles (0600, masked on GET) ----------------
def normalize_provider_profile(raw: dict, allow_empty_key: bool = True, *, resolve=True) -> dict:
    pid = re.sub(r"[^A-Za-z0-9_-]", "", str(raw.get("id") or ""))[:40] or f"prov_{uuid.uuid4().hex[:8]}"
    protocol = str(raw.get("protocol") or "openai_compat").strip()
    if protocol not in PROTOCOLS:
        protocol = "openai_compat"
    api_key = str(raw.get("api_key") or "").strip()
    if api_key and not re.fullmatch(r"[!-~]+", api_key):
        raise ValueError("API Key 格式无效")
    base_url = str(raw.get("base_url") or "")
    if not allow_empty_key and not api_key:
        raise ValueError("API Key 不能为空")

    base_url = validate_provider_url(base_url, api_key=api_key, resolve=resolve)
    default_adapter = "auto" if protocol == "openai_compat" else protocol
    models = raw.get("edit_models") or []
    if isinstance(models, str):
        models = parse_bulk_model_names(models, default_adapter)
    if not isinstance(models, list):
        raise ValueError("改图模型应为列表或批量模型名")
    edit_models_clean = {}
    for em in models:
        if isinstance(em, str):
            em = {"id": em}
        if not isinstance(em, dict) or not em.get("id"):
            continue
        adapter = str(em.get("adapter") or default_adapter).strip()
        if adapter not in EDITOR_ADAPTERS:
            adapter = default_adapter
        mid = str(em["id"])
        if "pika_api" in (protocol, adapter):
            _pika_model_path(mid)
        mid = mid.strip()
        if mid and mid not in edit_models_clean:
            short = str(em.get("short") or mid.split("/")[-1]).strip() or mid
            edit_models_clean[mid] = {"id": mid, "short": short, "adapter": adapter}

    return {
        "id": pid,
        "name": str(raw.get("name") or "API 供应商").strip()[:48] or "API 供应商",
        "preset": str(raw.get("preset") or "custom").strip()[:32],
        "protocol": protocol,
        "base_url": base_url,
        "api_key": api_key,
        "enabled": raw.get("enabled", True) is True,
        "vlm_planner_model": str(raw.get("vlm_planner_model") or "").strip(),
        "vlm_judge_model": str(raw.get("vlm_judge_model") or "").strip(),
        "edit_models": list(edit_models_clean.values()),
        "scope": "owner" if raw.get("scope") == "owner" else "browser",
    }


def load_owner_profiles(include_secrets: bool = False) -> List[dict]:
    with _OWNER_LOCK:
        if not OWNER_PROFILES_PATH.is_file():
            return []
        try:
            data = json.loads(OWNER_PROFILES_PATH.read_text(encoding="utf-8"))
            items = data.get("profiles") if isinstance(data, dict) else []
        except Exception:
            return []
    out = []
    for raw in (items or []):
        if not isinstance(raw, dict):
            continue
        rec = dict(raw)
        rec["scope"] = "owner"
        secret = str(rec.get("api_key") or "").strip()
        rec["has_saved_key"] = bool(secret)
        rec["masked_key"] = mask_api_key(secret)
        try:
            validate_provider_url(rec.get("base_url"), api_key=secret, resolve=False)
        except ValueError:
            continue
        if not include_secrets:
            rec["api_key"] = ""
            rec = sanitize_response(rec, [secret])
        out.append(rec)
    return out


def _write_owners(profiles):
    # Create the staging file privately even when used outside the launcher.
    stream = tempfile.NamedTemporaryFile("w", dir=STATE_DIR, encoding="utf-8", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump({"updated_at": time.time(), "profiles": profiles}, stream, ensure_ascii=False)
        tmp.replace(OWNER_PROFILES_PATH)
    finally:
        tmp.unlink(missing_ok=True)


def save_owner_profile(raw_profile: dict) -> dict:
    norm = normalize_provider_profile({**raw_profile, "scope": "owner"}, allow_empty_key=True, resolve=False)
    with _OWNER_LOCK:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        existing: List[dict] = []
        if OWNER_PROFILES_PATH.is_file():
            try:
                existing = json.loads(OWNER_PROFILES_PATH.read_text(encoding="utf-8")).get("profiles") or []
            except Exception:
                raise ValueError("无法读取本机配置，已取消保存") from None
        by_id = {p.get("id"): p for p in existing if isinstance(p, dict) and p.get("id")}
        old = by_id.get(norm["id"])
        if not norm["api_key"] and old and old.get("api_key"):
            if any(norm[k] != old.get(k) for k in ("base_url", "protocol")):
                raise ValueError("变更供应商地址或协议时必须重新填写 API Key")
            norm["api_key"] = str(old["api_key"])
        if not norm["api_key"]:
            raise ValueError("首次保存本机默认供应商时请填写 API Key")
        by_id[norm["id"]] = norm
        _write_owners(list(by_id.values()))
    pub = dict(norm)
    pub["has_saved_key"] = True
    pub["masked_key"] = mask_api_key(norm["api_key"])
    pub["api_key"] = ""
    return sanitize_response(pub, [norm["api_key"]])


def delete_owner_profile(profile_id: str) -> bool:
    pid = str(profile_id or "").strip()
    if not pid:
        return False
    with _OWNER_LOCK:
        if not OWNER_PROFILES_PATH.is_file():
            return False
        try:
            existing = json.loads(OWNER_PROFILES_PATH.read_text(encoding="utf-8")).get("profiles") or []
        except Exception:
            return False
        kept = [p for p in existing if isinstance(p, dict) and p.get("id") != pid]
        if len(kept) == len(existing):
            return False
        _write_owners(kept)
    return True


def _resolve_profile(item, owner_map):
    pid = str(item.get("profile_id") or item.get("id") or "")
    if pid in owner_map:
        owner = owner_map[pid]
        if owner.get("enabled", True) is not True:
            raise ValueError("本机供应商已停用")
        return normalize_provider_profile({**owner, "scope": "owner"})
    if item.get("scope") == "owner" and not item.get("api_key"):
        raise ValueError("未找到本机供应商")
    return normalize_provider_profile({**item, "scope": "browser"})


def hydrate_switch_config(raw_cfg: Optional[dict], *, use_owner_profiles: bool = True) -> Optional[dict]:
    """Build a safe in-memory Switch context from request `switch_config` + owner stored secrets.

    Only summarize_switch_for_db(ctx) may be persisted in job metadata.
    """
    owner_map = {p["id"]: p for p in load_owner_profiles(include_secrets=True)} if use_owner_profiles else {}
    if not isinstance(raw_cfg, dict):
        owners = [p for p in owner_map.values() if p.get("enabled") and p.get("api_key")]
        if not owners:
            return None
        raw_cfg = {
            "local_enabled": True,
            "primary_vlm_id": "local_h100",
            "profiles": owners,
        }

    local_enabled = raw_cfg.get("local_enabled", True) is True
    primary_vlm_id = str(raw_cfg.get("primary_vlm_id") or "local_h100").strip()

    hydrated_profiles: List[dict] = []
    seen_ids = set()
    for item in (raw_cfg.get("profiles") or []):
        if not isinstance(item, dict):
            continue
        if item.get("enabled", True) is not True:
            continue
        try:
            norm = _resolve_profile(item, owner_map)
        except ValueError:
            if not use_owner_profiles:
                raise
            continue
        if not norm["api_key"]:
            continue
        if norm["id"] in seen_ids:
            continue
        seen_ids.add(norm["id"])
        hydrated_profiles.append(norm)

    # Build active cloud editor map: api::<profile_id>::<model_id> -> spec
    cloud_editors: Dict[str, dict] = {}
    for prof in hydrated_profiles:
        for em in prof["edit_models"]:
            ed_id = make_api_editor_id(prof["id"], em["id"])
            cloud_editors[ed_id] = {
                "id": ed_id,
                "label": f"{em['short']} ({prof['name']})",
                "short": f"☁ {em['short']}",
                "provider_id": prof["id"],
                "provider_name": prof["name"],
                "protocol": prof["protocol"],
                "model_id": em["id"],
                "adapter": em["adapter"],
                "profile": prof,
                "is_cloud": True,
                "cpu_only": False,
            }

    return {
        "local_enabled": local_enabled,
        "primary_vlm_id": primary_vlm_id,
        "profiles": hydrated_profiles,
        "cloud_editors": cloud_editors,
    }


def summarize_switch_for_db(ctx: Optional[dict]) -> dict:
    """Zero-secret summary safe for SQLite `jobs.params_json`."""
    if not ctx:
        return {"local_enabled": True, "cloud_providers": []}
    return sanitize_response({
        "local_enabled": bool(ctx.get("local_enabled", True)),
        "primary_vlm_id": ctx.get("primary_vlm_id") or "local_h100",
        "cloud_providers": [
            {
                "id": p["id"],
                "name": p["name"],
                "protocol": p["protocol"],
                "vlm_planner_model": p.get("vlm_planner_model", ""),
                "edit_count": len(p.get("edit_models") or []),
            }
            for p in (ctx.get("profiles") or [])
        ],
    }, [p.get("api_key") for p in ctx.get("profiles", [])])


# ---------------- HTTP Helpers for Cloud Providers ----------------
class UnsupportedImageEndpoint(RuntimeError):
    """The image submission endpoint rejected the request format before execution."""


def _cloud_http_request(
    url: str,
    *,
    method: str = "POST",
    headers: Optional[Dict[str, str]] = None,
    body_bytes: Optional[bytes] = None,
    json_payload: Optional[dict] = None,
    timeout: float = 120.0,
    secrets: Optional[List[str]] = None,
    max_bytes: int = MAX_JSON_BYTES,
    image_submission: bool = False,
) -> Tuple[bytes, str]:
    hdrs = {
        "User-Agent": "PhotoAgent-Studio/4.0",
        "Accept": "application/json, */*",
        **(headers or {}),
    }
    data = body_bytes
    if json_payload is not None:
        data = json.dumps(json_payload, ensure_ascii=False).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    try:
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        with open_outbound(req, timeout=timeout) as resp:
            content_type = resp.headers.get("Content-Type", "")
            # Pika /content can be either a binary image or a JSON envelope.
            if max_bytes == MAX_IMAGE_BYTES and url.endswith("/content") and "json" in content_type.lower():
                max_bytes = MAX_IMAGE_JSON_BYTES
            return read_bounded(resp, max_bytes), content_type
    except urllib.error.HTTPError as exc:
        exc.close()
        if (image_submission and method == "POST" and exc.code in (404, 405, 415, 422)
                and (not exc.url or exc.url == url)):
            raise UnsupportedImageEndpoint(f"供应商 HTTP {exc.code}") from None
        raise RuntimeError(f"供应商 HTTP {exc.code}") from None
    except ValueError:
        if max_bytes == MAX_IMAGE_BYTES:
            raise ValueError("供应商图片地址无效或响应超限") from None
        raise RuntimeError("供应商地址无效或响应超限") from None
    except Exception:
        raise RuntimeError("供应商请求失败") from None


def sanitize_response(value, secrets):
    if isinstance(value, str):
        return _redact_secrets(value, secrets)
    if isinstance(value, dict):
        return {k: sanitize_response(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_response(v, secrets) for v in value]
    return value


def _cloud_http_json(
    url: str,
    *,
    method: str = "POST",
    headers: Optional[Dict[str, str]] = None,
    json_payload: Optional[dict] = None,
    body_bytes: Optional[bytes] = None,
    timeout: float = 120.0,
    secrets: Optional[List[str]] = None,
    image_submission: bool = False,
) -> dict:
    raw, _ = _cloud_http_request(
        url,
        method=method,
        headers=headers,
        body_bytes=body_bytes,
        json_payload=json_payload,
        timeout=timeout,
        secrets=secrets,
        max_bytes=MAX_IMAGE_JSON_BYTES if image_submission else MAX_JSON_BYTES,
        image_submission=image_submission,
    )
    txt = raw.decode("utf-8", errors="replace").strip()
    if not txt:
        return {}
    try:
        result = json.loads(txt)
        if not isinstance(result, dict):
            raise ValueError()
        if secrets:
            return sanitize_response(result, secrets)
        return result
    except ValueError:
        raise RuntimeError("供应商 JSON 格式无效") from None


# ---------------- Cloud VLM Adapters (OpenAI-Compat + Gemini Native) ----------------
def _data_uri_to_mime_and_b64(uri: str) -> Tuple[str, str]:
    m = re.match(r"^data:([^;]+);base64,(.+)$", str(uri or "").strip(), flags=re.DOTALL)
    if m:
        return m.group(1), m.group(2)
    return "image/jpeg", str(uri or "")


def _call_openai_compat_vlm(
    prof: dict,
    model_id: str,
    messages: List[dict],
    temperature: float,
    max_tokens: int,
    top_p: Optional[float] = None,
) -> str:
    url = f"{prof['base_url']}/chat/completions"
    headers = {"Authorization": f"Bearer {prof['api_key']}"}
    if "openrouter.ai" in prof["base_url"]:
        headers["X-Title"] = "PhotoAgent Studio"
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    res = _cloud_http_json(url, headers=headers, json_payload=payload, timeout=120.0, secrets=[prof["api_key"]])
    choices = res.get("choices") or []
    if not choices:
        raise RuntimeError(f"{prof['name']} 未返回 choices")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
    return re.sub(r"<think>.*?</think>", "", str(content), flags=re.DOTALL).strip()


def _call_gemini_native_vlm(
    prof: dict,
    model_id: str,
    messages: List[dict],
    temperature: float,
    max_tokens: int,
    top_p: Optional[float] = None,
) -> str:
    clean_model = model_id[7:] if model_id.startswith("models/") else model_id
    url = f"{prof['base_url']}/models/{urllib.parse.quote(clean_model)}:generateContent"
    headers = {"x-goog-api-key": prof["api_key"]}

    sys_texts: List[str] = []
    contents: List[dict] = []
    for msg in messages:
        role = msg.get("role", "user")
        raw_c = msg.get("content", "")
        if role == "system":
            if isinstance(raw_c, str) and raw_c.strip():
                sys_texts.append(raw_c.strip())
            continue
        g_role = "model" if role == "assistant" else "user"
        parts: List[dict] = []
        if isinstance(raw_c, str):
            if raw_c.strip():
                parts.append({"text": raw_c})
        elif isinstance(raw_c, list):
            for item in raw_c:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "text" and item.get("text"):
                    parts.append({"text": str(item["text"])})
                elif item.get("type") == "image_url":
                    u = (item.get("image_url") or {}).get("url", "")
                    if u.startswith("data:"):
                        mime, b64 = _data_uri_to_mime_and_b64(u)
                        parts.append({"inline_data": {"mime_type": mime, "data": b64}})
        if parts:
            contents.append({"role": g_role, "parts": parts})

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if top_p is not None:
        payload["generationConfig"]["topP"] = top_p
    if sys_texts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(sys_texts)}]}

    res = _cloud_http_json(url, headers=headers, json_payload=payload, timeout=120.0, secrets=[prof["api_key"]])
    cands = res.get("candidates") or []
    if not cands:
        raise RuntimeError("Gemini 未返回结果")
    parts = (cands[0].get("content") or {}).get("parts") or []
    txt = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
    return re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()


def build_vlm_failover_chain(
    ctx: Optional[dict],
    role: str,
    local_vlm_caller: Callable[[], str],
) -> List[Tuple[str, Callable[[], str]]]:
    """Return ordered `[(label, callable), ...]` across all enabled Switch providers for auto-failover."""
    if not ctx:
        return [("本地 Qwen3-VL-32B", local_vlm_caller)]

    local_enabled = ctx.get("local_enabled", True) is True
    primary_id = str(ctx.get("primary_vlm_id") or "local_h100")
    profiles = ctx.get("profiles") or []

    entries: List[Tuple[str, str, Callable[[], str]]] = []
    if local_enabled:
        entries.append(("local_h100", "本地 (Qwen3-VL-32B)", local_vlm_caller))

    for prof in profiles:
        if prof.get("enabled", True) is not True or prof.get("protocol") in ("fal_ai", "pika_api"):
            continue
        m_plan = prof.get("vlm_planner_model") or ""
        m_judge = prof.get("vlm_judge_model") or m_plan
        chosen_model = m_judge if role == "judge" else (m_plan or m_judge)
        if not chosen_model:
            continue

        def _make_cloud_call(p: dict, mid: str) -> Callable[[List[dict], float, int], str]:
            if p["protocol"] == "gemini_native":
                return lambda msgs, temp, mtok, top_p=None: _call_gemini_native_vlm(p, mid, msgs, temp, mtok, top_p)
            return lambda msgs, temp, mtok, top_p=None: _call_openai_compat_vlm(p, mid, msgs, temp, mtok, top_p)

        fn = _make_cloud_call(prof, chosen_model)
        fn.provider_id = prof["id"]
        entries.append((prof["id"], f"{prof['name']} ({chosen_model})", fn))

    # Primary VLM goes first; remaining checked providers serve as automatic failover queue!
    entries.sort(key=lambda x: 0 if x[0] == primary_id else 1)
    return [(lbl, fn) for _, lbl, fn in entries]


# ---------------- Cloud Image Editing Adapters ----------------
@bounded_transform
def _prepare_api_input_png(path: Path, max_side: int = 1536) -> Tuple[bytes, Tuple[int, int]]:
    with open_checked_image(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        orig_size = im.size
        if max(im.size) > max_side:
            im = im.copy()
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=2)
        return buf.getvalue(), orig_size


def _extract_image_bytes_from_url_or_b64(val: str, secrets: Optional[List[str]] = None) -> bytes:
    s = str(val or "").strip()
    if not s:
        raise RuntimeError("API 返回图像内容为空")
    if s.startswith("data:"):
        _, b64 = _data_uri_to_mime_and_b64(s)
        return base64.b64decode(b64)
    if s.startswith("http://") or s.startswith("https://"):
        validate_outbound_url(s)
        raw, _ = _cloud_http_request(s, method="GET", timeout=90.0, secrets=secrets, max_bytes=MAX_IMAGE_BYTES)
        return raw
    return base64.b64decode(s)


@bounded_transform
def _build_openai_rgba_mask_png(mask_b64: str, target_size: Tuple[int, int], invert: bool = False) -> bytes:
    """Convert binary white-painted mask to OpenAI `/images/edits` RGBA PNG (alpha=0 where edited)."""
    check_image_size(*target_size)
    raw_b64 = mask_b64.split(",", 1)[1] if "," in mask_b64 else mask_b64
    with open_checked_image(io.BytesIO(base64.b64decode(raw_b64))) as m_im:
        gray = m_im.convert("L").resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    if invert:
        arr = 1.0 - arr
    # OpenAI edits where alpha == 0; keep unedited region opaque (255)
    alpha = np.clip((1.0 - arr) * 255.0, 0, 255).astype(np.uint8)
    rgba = np.zeros((target_size[1], target_size[0], 4), dtype=np.uint8)
    rgba[..., 3] = alpha
    out = io.BytesIO()
    Image.fromarray(rgba).save(out, format="PNG")
    return out.getvalue()


def _composite_with_local_mask(
    orig_path: Path,
    edited_bytes: bytes,
    mask_b64: str,
    feather: int = 18,
    invert: bool = False,
) -> bytes:
    """Guarantee 100% pixel lock outside user-painted mask for EVERY cloud API model."""
    with open_checked_image(orig_path) as o_im:
        orig_rgb = ImageOps.exif_transpose(o_im).convert("RGB")
    with open_checked_image(io.BytesIO(edited_bytes)) as e_im:
        edit_rgb = ImageOps.exif_transpose(e_im).convert("RGB")
        if edit_rgb.size != orig_rgb.size:
            edit_rgb = edit_rgb.resize(orig_rgb.size, Image.Resampling.LANCZOS)

    raw_b64 = mask_b64.split(",", 1)[1] if "," in mask_b64 else mask_b64
    with open_checked_image(io.BytesIO(base64.b64decode(raw_b64))) as m_im:
        mask_l = m_im.convert("L").resize(orig_rgb.size, Image.Resampling.BILINEAR)
    if invert:
        mask_l = ImageOps.invert(mask_l)
    if feather > 0:
        mask_l = mask_l.filter(ImageFilter.GaussianBlur(radius=max(1.0, float(feather) * 0.5)))

    comp = Image.composite(edit_rgb, orig_rgb, mask_l)
    buf = io.BytesIO()
    comp.save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


@bounded_transform
def _normalize_output_png(
    raw_img_bytes: bytes,
    orig_path: Path,
    restore_size: bool = True,
    mask_b64: str = "",
    mask_feather: int = 18,
    mask_invert: bool = False,
) -> Tuple[bytes, int, int, int, int, bool]:
    with open_checked_image(io.BytesIO(raw_img_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        infer_w, infer_h = im.size

        if mask_b64:
            comp_bytes = _composite_with_local_mask(
                orig_path, raw_img_bytes, mask_b64, feather=mask_feather, invert=mask_invert
            )
            with open_checked_image(io.BytesIO(comp_bytes)) as cim:
                out_w, out_h = cim.size
            return comp_bytes, infer_w, infer_h, out_w, out_h, True

        restored = False
        if restore_size:
            with open_checked_image(orig_path) as o_im:
                o_im = ImageOps.exif_transpose(o_im)
                ow, oh = o_im.size
            ar_orig = ow / max(1, oh)
            ar_new = infer_w / max(1, infer_h)
            if (ow, oh) != (infer_w, infer_h) and abs(ar_orig - ar_new) / max(ar_orig, ar_new) < 0.08:
                im = im.resize((ow, oh), Image.Resampling.LANCZOS)
                restored = True
        out_w, out_h = im.size
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=2)
        return buf.getvalue(), infer_w, infer_h, out_w, out_h, restored


def _image_http_json(url, **kwargs):
    return _cloud_http_json(url, image_submission=True, **kwargs)


def _edit_via_gemini_native(
    prof: dict,
    model_id: str,
    img_png: bytes,
    ref_pngs: List[bytes],
    prompt: str,
) -> bytes:
    clean_model = model_id[7:] if model_id.startswith("models/") else model_id
    url = f"{prof['base_url']}/models/{urllib.parse.quote(clean_model)}:generateContent"
    headers = {"x-goog-api-key": prof["api_key"]}

    parts: List[dict] = [
        {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(img_png).decode("ascii")}}
    ]
    for rp in ref_pngs[:2]:
        parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(rp).decode("ascii")}})
    parts.append({"text": f"Edit this photograph accurately while preserving the subject's identity and composition: {prompt}"})

    last_err = None
    for modalities in (["TEXT", "IMAGE"], ["IMAGE"]):
        try:
            res = _image_http_json(
                url,
                headers=headers,
                json_payload={
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": {"responseModalities": modalities},
                },
                timeout=180.0,
                secrets=[prof["api_key"]],
            )
            for cand in (res.get("candidates") or []):
                for p in ((cand.get("content") or {}).get("parts") or []):
                    inl = p.get("inlineData") or p.get("inline_data")
                    if isinstance(inl, dict) and inl.get("data"):
                        return base64.b64decode(inl["data"])
            raise RuntimeError("Gemini 未返回图像数据")
        except UnsupportedImageEndpoint as exc:
            last_err = exc
    raise RuntimeError(str(last_err or "Gemini 图像编辑调用失败"))


def _edit_via_fal(
    prof: dict,
    model_id: str,
    img_png: bytes,
    ref_pngs: List[bytes],
    prompt: str,
) -> bytes:
    clean_model = model_id.lstrip("/")
    url = f"{prof['base_url']}/{clean_model}"
    headers = {"Authorization": f"Key {prof['api_key']}"}
    main_uri = f"data:image/png;base64,{base64.b64encode(img_png).decode('ascii')}"
    all_uris = [main_uri] + [f"data:image/png;base64,{base64.b64encode(r).decode('ascii')}" for r in ref_pngs[:2]]
    payload: Dict[str, Any] = {
        "prompt": prompt,
        "image_url": main_uri,
    }
    if len(all_uris) > 1 or "multi" in clean_model or "banana" in clean_model:
        payload["image_urls"] = all_uris
    res = _image_http_json(url, headers=headers, json_payload=payload, timeout=240.0, secrets=[prof["api_key"]])
    if isinstance(res.get("images"), list) and res["images"]:
        first = res["images"][0]
        u = first.get("url") if isinstance(first, dict) else str(first)
        return _extract_image_bytes_from_url_or_b64(u, secrets=[prof["api_key"]])
    if isinstance(res.get("image"), dict) and res["image"].get("url"):
        return _extract_image_bytes_from_url_or_b64(res["image"]["url"], secrets=[prof["api_key"]])
    raise RuntimeError("fal.ai 未返回图像")


def _edit_via_openai_multipart(
    prof: dict,
    model_id: str,
    img_png: bytes,
    prompt: str,
    mask_b64: str = "",
    mask_invert: bool = False,
) -> bytes:
    url = f"{prof['base_url']}/images/edits"
    boundary = f"----PhotoAgentBoundary{uuid.uuid4().hex}"
    chunks: List[bytes] = []

    def _add_field(name: str, val: str):
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode("utf-8"))

    def _add_file(name: str, filename: str, content_type: str, raw: bytes):
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
        )
        chunks.append(raw)
        chunks.append(b"\r\n")

    _add_field("model", model_id)
    _add_field("prompt", prompt)
    _add_file("image", "image.png", "image/png", img_png)
    if mask_b64:
        with open_checked_image(io.BytesIO(img_png)) as pim:
            msize = pim.size
        mask_png = _build_openai_rgba_mask_png(mask_b64, msize, invert=mask_invert)
        _add_file("mask", "mask.png", "image/png", mask_png)

    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    headers = {
        "Authorization": f"Bearer {prof['api_key']}",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    res = _image_http_json(url, headers=headers, body_bytes=body, timeout=240.0, secrets=[prof["api_key"]])
    items = res.get("data") or []
    if not items:
        raise RuntimeError("images/edits 未返回 data")
    item = items[0]
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"])
    if item.get("url"):
        return _extract_image_bytes_from_url_or_b64(item["url"], secrets=[prof["api_key"]])
    raise RuntimeError("images/edits 响应缺少 b64_json 或 url")


def _edit_via_json_i2i(
    prof: dict,
    model_id: str,
    img_png: bytes,
    prompt: str,
) -> bytes:
    url = f"{prof['base_url']}/images/generations"
    headers = {"Authorization": f"Bearer {prof['api_key']}"}
    data_uri = f"data:image/png;base64,{base64.b64encode(img_png).decode('ascii')}"
    payload: Dict[str, Any] = {
        "model": model_id,
        "prompt": prompt,
        "image": data_uri,
        "response_format": "b64_json",
    }
    if "volces.com" in prof["base_url"]:
        payload["watermark"] = False
    res = _image_http_json(url, headers=headers, json_payload=payload, timeout=240.0, secrets=[prof["api_key"]])
    items = res.get("data") or res.get("images") or []
    if not items:
        raise RuntimeError("images/generations 未返回图像")
    item = items[0]
    if isinstance(item, dict):
        if item.get("b64_json"):
            return base64.b64decode(item["b64_json"])
        if item.get("url"):
            return _extract_image_bytes_from_url_or_b64(item["url"], secrets=[prof["api_key"]])
    raise RuntimeError("无法解析 JSON i2i 图像响应")


def _edit_via_chat_multimodal_image(
    prof: dict,
    model_id: str,
    img_png: bytes,
    ref_pngs: List[bytes],
    prompt: str,
) -> bytes:
    url = f"{prof['base_url']}/chat/completions"
    headers = {"Authorization": f"Bearer {prof['api_key']}"}
    if "openrouter.ai" in prof["base_url"]:
        headers["X-Title"] = "PhotoAgent Studio"

    content: List[dict] = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64.b64encode(img_png).decode('ascii')}"},
        }
    ]
    for rp in ref_pngs[:2]:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64.b64encode(rp).decode('ascii')}"},
        })
    content.append({
        "type": "text",
        "text": f"Edit the provided photograph according to this instruction and return the edited image only: {prompt}",
    })
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
    }
    if "openrouter.ai" in prof["base_url"]:
        payload["modalities"] = ["image", "text"]

    res = _image_http_json(url, headers=headers, json_payload=payload, timeout=240.0, secrets=[prof["api_key"]])
    choices = res.get("choices") or []
    if not choices:
        raise RuntimeError("chat_image 未返回 choices")
    msg = choices[0].get("message") or {}

    # 1. OpenRouter / NewAPI `message.images` array
    if isinstance(msg.get("images"), list) and msg["images"]:
        im0 = msg["images"][0]
        if isinstance(im0, dict):
            u = (im0.get("image_url") or {}).get("url") or im0.get("url") or im0.get("b64_json")
            if u:
                return _extract_image_bytes_from_url_or_b64(u, secrets=[prof["api_key"]])

    # 2. Structured content blocks
    raw_c = msg.get("content")
    if isinstance(raw_c, list):
        for blk in raw_c:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") in ("image_url", "image"):
                u = (blk.get("image_url") or {}).get("url") or blk.get("url") or blk.get("data")
                if u:
                    return _extract_image_bytes_from_url_or_b64(u, secrets=[prof["api_key"]])
            inl = blk.get("inline_data") or blk.get("inlineData")
            if isinstance(inl, dict) and inl.get("data"):
                return base64.b64decode(inl["data"])

    # 3. Markdown data URI or URL inside string content
    txt = str(raw_c or "")
    m_data = re.search(r"(data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=\r\n]+)", txt)
    if m_data:
        return _extract_image_bytes_from_url_or_b64(m_data.group(1).replace("\r", "").replace("\n", ""))
    m_url = re.search(r"!\[[^\]]*\]\((https?://[^\s)]+)\)", txt) or re.search(r"(https?://[^\s)\"']+\.(?:png|jpg|jpeg|webp)(?:\?[^\s)\"']*)?)", txt, re.I)
    if m_url:
        return _extract_image_bytes_from_url_or_b64(m_url.group(1), secrets=[prof["api_key"]])

    raise RuntimeError("模型未在对话响应中输出图片")


def _call_pika_image_edit(
    profile: dict, model_id: str, image_bytes: bytes, prompt: str, *,
    ref_images: Optional[List[bytes]] = None, mime: str = "image/png",
    aspect_ratio: str = "", resolution: str = "", cancel_event=None, timeout: float = 240.0,
) -> bytes:
    """Only API requests receive credentials. Signed upload and result URLs stand alone."""
    model_path = _pika_model_path(model_id)
    key = profile.get("api_key")
    if not key:
        raise ValueError("Pika API Key 不能为空")
    headers = {"X-API-Key": key}
    deadline = time.monotonic() + min(float(timeout), 600.0)

    def remaining():
        if cancel_event is not None and cancel_event.is_set():
            raise concurrent.futures.CancelledError("Pika 任务已取消")
        seconds = deadline - time.monotonic()
        if not seconds > 0:
            raise TimeoutError("Pika 任务超时")
        return seconds

    remaining()
    root = validate_provider_url(profile.get("base_url"), api_key=key) + "/v1/media"

    def api(path, payload=None):
        return _image_http_json(root + path, method="GET" if payload is None else "POST",
                                headers=headers, json_payload=payload, timeout=min(30, remaining()), secrets=[key])

    def download(url):
        validate_outbound_url(url)
        return _cloud_http_request(url, method="GET", timeout=min(90, remaining()), max_bytes=MAX_IMAGE_BYTES)[0]

    sources = []
    for image in [image_bytes, *(ref_images or [])]:
        upload = api("/uploads", {"content_type": mime, "size_bytes": len(image)})
        target = validate_outbound_url(upload.get("upload_url"))
        source = upload.get("url") or upload.get("media_url") or upload.get("file_url")
        sources.append(validate_outbound_url(source))
        _cloud_http_request(target, method="PUT", body_bytes=image, headers={"Content-Type": mime},
                            timeout=min(90, remaining()))

    payload = {"prompt": prompt, "source_images": sources}
    if aspect_ratio:
        payload["aspect_ratio"] = aspect_ratio
    if resolution:
        payload["resolution"] = resolution
    job = api(f"/{model_path}/image-to-image", payload)
    jid = job.get("request_id") or job.get("job_id") or job.get("id")
    if not isinstance(jid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", jid):
        raise RuntimeError("Pika 返回了无效的任务 ID")
    path = f"/jobs/{jid}"
    delay = 1.5
    while True:
        result = api(path)
        status = str(result.get("status", "")).lower()
        if status in ("completed", "succeeded", "done"):
            break
        if status in ("failed", "cancelled", "canceled", "error"):
            raise RuntimeError(f"Pika 任务未完成 ({status})")
        wait = min(delay, remaining())
        if cancel_event is None:
            time.sleep(wait)
        else:
            cancel_event.wait(wait)
        delay = min(2.5, delay + .5)

    url = result.get("output_url") or result.get("image_url")
    images = result.get("images")
    if not url and isinstance(images, list) and images:
        url = images[0].get("url") if isinstance(images[0], dict) else images[0]
    if url:
        return download(url)

    raw, content_type = _cloud_http_request(root + path + "/content", method="GET", headers=headers,
                                            timeout=min(90, remaining()), max_bytes=MAX_IMAGE_BYTES)
    if "json" not in (content_type or "").lower() and not raw.lstrip().startswith(b"{"):
        return raw
    try:
        content = json.loads(raw)
    except (ValueError, RecursionError):
        raise RuntimeError("Pika 返回了无效的 JSON") from None
    if isinstance(content, dict):
        if content.get("url"):
            return download(content["url"])
        if isinstance(content.get("b64_json"), str):
            try:
                decoded = base64.b64decode(content["b64_json"], validate=True)
            except ValueError:
                raise ValueError("Pika 返回了无效的图片编码") from None
            if len(decoded) > MAX_IMAGE_BYTES:
                raise ImageTooLarge("云端图片过大")
            return decoded
    raise RuntimeError("Pika 返回了无效的图片内容")


def call_cloud_image_editor(
    ed_spec: dict,
    image_path: Path,
    prompt: str,
    *,
    ref_image_paths: Optional[List[Path]] = None,
    mask_base64: str = "",
    mask_feather: int = 18,
    mask_invert: bool = False,
    restore_size: bool = True,
    cancel_event=None,
    aspect_ratio: str = "",
    resolution: str = "",
) -> Tuple[bytes, dict]:
    t0 = time.monotonic()
    prof = ed_spec["profile"]
    model_id = ed_spec["model_id"]
    protocol = prof["protocol"]
    adapter = ed_spec.get("adapter") or "auto"

    img_png, _ = _prepare_api_input_png(image_path, max_side=1536)
    ref_pngs = []
    for rp in (ref_image_paths or [])[:2]:
        if rp != image_path and rp.is_file():
            r_bytes, _ = _prepare_api_input_png(rp, max_side=1280)
            ref_pngs.append(r_bytes)

    eff_prompt = prompt
    if mask_base64 and adapter not in ("openai_edits",) and protocol != "openai_compat":
        eff_prompt = f"{prompt}. Keep unedited regions strictly identical to the original photograph."

    raw_out: Optional[bytes] = None
    ml = model_id.lower()
    bl = prof["base_url"].lower()

    if "pika_api" in (protocol, adapter):
        raw_out = _call_pika_image_edit(prof, model_id, img_png, eff_prompt, ref_images=ref_pngs,
                                        aspect_ratio=aspect_ratio, resolution=resolution, cancel_event=cancel_event)
    elif protocol == "gemini_native" or adapter == "gemini_native":
        raw_out = _edit_via_gemini_native(prof, model_id, img_png, ref_pngs, eff_prompt)
    elif protocol == "fal_ai" or adapter == "fal_ai":
        raw_out = _edit_via_fal(prof, model_id, img_png, ref_pngs, eff_prompt)
    elif adapter == "chat_image":
        raw_out = _edit_via_chat_multimodal_image(prof, model_id, img_png, ref_pngs, eff_prompt)
    elif adapter == "json_i2i":
        raw_out = _edit_via_json_i2i(prof, model_id, img_png, eff_prompt)
    elif adapter == "openai_edits":
        raw_out = _edit_via_openai_multipart(prof, model_id, img_png, eff_prompt, mask_b64=mask_base64, mask_invert=mask_invert)
    else:
        # Smart `auto` dispatch + graceful fallback across relay flavors
        if any(k in ml for k in ("gemini", "banana", "4o-image", "gpt-5-image")) or "openrouter.ai" in bl:
            order = ["chat_image", "openai_edits", "json_i2i"]
        elif any(k in ml for k in ("seededit", "seedream", "qwen-image", "kolors", "wanx")) or any(k in bl for k in ("volces.com", "siliconflow", "dashscope")):
            order = ["json_i2i", "openai_edits", "chat_image"]
        else:
            order = ["openai_edits", "json_i2i", "chat_image"]

        errors = []
        for mode in order:
            try:
                if mode == "openai_edits":
                    raw_out = _edit_via_openai_multipart(prof, model_id, img_png, eff_prompt, mask_b64=mask_base64, mask_invert=mask_invert)
                elif mode == "json_i2i":
                    raw_out = _edit_via_json_i2i(prof, model_id, img_png, eff_prompt)
                else:
                    raw_out = _edit_via_chat_multimodal_image(prof, model_id, img_png, ref_pngs, eff_prompt)
                break
            except UnsupportedImageEndpoint as exc:
                errors.append(f"{mode}: {exc}")
        if raw_out is None:
            raise RuntimeError(" / ".join(errors)[:360])

    if len(raw_out) > MAX_IMAGE_BYTES:
        raise ImageTooLarge("云端图片过大")
    validate_image_bytes(raw_out)
    out_png, iw, ih, ow, oh, restored = _normalize_output_png(
        raw_out,
        image_path,
        restore_size=restore_size,
        mask_b64=mask_base64,
        mask_feather=mask_feather,
        mask_invert=mask_invert,
    )
    elapsed = round(time.monotonic() - t0, 2)
    return out_png, {
        "editor": ed_spec["id"],
        "editor_label": ed_spec["label"],
        "provider_name": prof["name"],
        "is_cloud": True,
        "elapsed_sec": elapsed,
        "seed": None,
        "steps": None,
        "infer_width": iw,
        "infer_height": ih,
        "width": ow,
        "height": oh,
        "restored_to_orig": restored,
        "masked": bool(mask_base64),
    }


# ---------------- Provider Speed Test & `/models` Discovery ----------------
def test_provider_profile(raw_profile: dict, *, use_owner_profiles: bool = True, allow_chat_probe: bool = False) -> dict:
    """Measure real endpoint latency and discover available models without persisting BYOK keys."""
    owner_map = {p["id"]: p for p in load_owner_profiles(include_secrets=True)} if use_owner_profiles else {}
    try:
        norm = _resolve_profile(raw_profile, owner_map)
    except ValueError as exc:
        return {"ok": False, "id": raw_profile.get("id"), "error": str(exc)}
    return discover_models(norm, allow_chat_probe=allow_chat_probe is True, limit=250)


def discover_models(norm: dict, *, allow_chat_probe: bool = False, limit: Optional[int] = None) -> dict:
    """Discover models for a normalized profile. CLI discovery never falls back to inference."""
    if not norm["api_key"]:
        return {"ok": False, "id": norm["id"], "error": "请先填写 API Key"}

    t0 = time.monotonic()
    models: List[str] = []
    try:
        pika_only = norm["edit_models"] and all(m["adapter"] == "pika_api" for m in norm["edit_models"])
        if norm["protocol"] == "pika_api" or (pika_only and not (norm["vlm_planner_model"] or norm["vlm_judge_model"])):
            models = [m["id"] for m in norm["edit_models"]]
            return {"ok": True, "id": norm["id"], "models": models[:limit], "model_count": len(models),
                    "readiness_only": True, "message": "Pika 地址与模型格式已检查，未验证密钥或生成图片"}
        if norm["protocol"] == "gemini_native":
            res = _cloud_http_json(
                f"{norm['base_url']}/models?pageSize=100",
                method="GET",
                headers={"x-goog-api-key": norm["api_key"]},
                timeout=12.0,
                secrets=[norm["api_key"]],
            )
            for m in (res.get("models") or []):
                name = str(m.get("name") or "")
                if name.startswith("models/"):
                    name = name[7:]
                if name:
                    models.append(name)
        elif norm["protocol"] == "fal_ai":
            # No metadata endpoint. Never probe a generation route.
            models = [m["id"] for m in norm["edit_models"]]
            return {"ok": True, "id": norm["id"], "models": models[:limit], "model_count": len(models),
                    "readiness_only": True, "message": "FAL 仅检查配置，未验证密钥或生成图片"}
        else:
            # OpenAI-compatible: try GET /models; if relay blocks /models (e.g. Volcengine Ark), probe minimal chat/ping
            headers = {"Authorization": f"Bearer {norm['api_key']}"}
            try:
                res = _cloud_http_json(
                    f"{norm['base_url']}/models",
                    method="GET",
                    headers=headers,
                    timeout=12.0,
                    secrets=[norm["api_key"]],
                )
                for m in (res.get("data") or []):
                    if isinstance(m, dict) and m.get("id"):
                        models.append(str(m["id"]))
            except Exception as exc:
                if any(code in str(exc) for code in ("HTTP 401", "HTTP 403")):
                    raise
                if not allow_chat_probe:
                    raise
                probe_m = norm["vlm_planner_model"] or norm["vlm_judge_model"]
                if probe_m:
                    _call_openai_compat_vlm(
                        norm,
                        probe_m,
                        [{"role": "user", "content": "ping"}],
                        0.0,
                        8,
                    )
                    models = [probe_m]
                else:
                    raise

        ms = int(round((time.monotonic() - t0) * 1000))
        return {
            "ok": True,
            "id": norm["id"],
            "latency_ms": ms,
            "models": models[:limit],
            "model_count": len(models),
        }
    except Exception as exc:
        ms = int(round((time.monotonic() - t0) * 1000))
        return {
            "ok": False,
            "id": norm["id"],
            "latency_ms": ms,
            "models": [],
            "error": _redact_secrets(str(exc), [norm["api_key"]])[:240],
        }


# ---------------- Pure Local CPU Lossless Tools & 19 Film 3D LUTs ----------------
_LUT_CACHE_LOCK = threading.Lock()
_LUT_CACHE: Dict[str, ImageFilter.Color3DLUT] = {}

STYLE_TO_DEFAULT_LUT: Dict[str, str] = {
    "none": "clean",
    "auto": "kodak_portra_400",
    "fresh_japanese": "fuji_pro_400h",
    "warm_film": "kodak_gold_200",
    "clear_blue": "fuji_velvia_50",
    "moody_night": "cinestill_800t",
    "soft_portrait": "slay_portrait",
    "cinematic": "slay_film",
    "xhs_clean_skin": "fuji_provia_100f",
    "french_vintage": "slay_fade",
    "minimal_arch": "fuji_classic_chrome",
    "gourmet_warm": "cinestill_400d",
    "golden_sunset": "slay_amber",
    "bw_editorial": "fuji_acros",
}


@bounded_transform
def cpu_resize_bytes_to_jpeg_uri(raw_bytes: bytes, max_side: int = 1280, quality: int = 85) -> str:
    with open_checked_image(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _scurve(x: float, strength: float) -> float:
    if abs(strength) < 1e-5:
        return x
    centered = x - 0.5
    y = 0.5 + centered * (1.0 + strength) - strength * 2.2 * (centered ** 3)
    return max(0.0, min(1.0, y))


def _get_film_3d_lut(lut_id: str) -> Optional[ImageFilter.Color3DLUT]:
    if not lut_id or lut_id in ("clean", "auto"):
        return None
    with _LUT_CACHE_LOCK:
        if lut_id in _LUT_CACHE:
            return _LUT_CACHE[lut_id]

    # Film profile specs: (contrast,lift,sat, r_gain,g_gain,b_gain, sh_r,sh_g,sh_b, hi_r,hi_g,hi_b, bw)
    specs: Dict[str, Tuple[float, ...]] = {
        "fuji_classic_chrome": (0.22, 0.02, 0.80, 0.99, 1.00, 0.98, -0.02, 0.01, 0.02, 0.02, 0.01, -0.02, 0.0),
        "fuji_classic_neg":    (0.32, 0.03, 0.96, 1.02, 0.99, 0.97, -0.02, 0.02, 0.01, 0.04, 0.00, -0.03, 0.0),
        "fuji_pro_400h":       (0.08, 0.04, 0.94, 0.98, 1.02, 1.03, -0.01, 0.02, 0.03, 0.01, 0.02, 0.01, 0.0),
        "fuji_provia_100f":    (0.14, 0.01, 1.04, 1.00, 1.00, 1.02, 0.00, 0.00, 0.01, 0.01, 0.01, 0.02, 0.0),
        "fuji_velvia_50":      (0.28, 0.00, 1.26, 1.02, 1.01, 1.04, -0.01, 0.00, 0.02, 0.02, 0.01, 0.03, 0.0),
        "fuji_superia_400":    (0.18, 0.02, 1.02, 0.99, 1.02, 0.99, -0.01, 0.03, 0.00, 0.03, 0.00, -0.01, 0.0),
        "kodak_portra_400":    (0.12, 0.03, 0.98, 1.03, 1.00, 0.97, 0.01, 0.00, -0.01, 0.04, 0.02, -0.02, 0.0),
        "kodak_portra_160":    (0.06, 0.03, 0.92, 1.02, 1.00, 0.98, 0.01, 0.00, 0.00, 0.03, 0.02, -0.01, 0.0),
        "kodak_gold_200":      (0.20, 0.02, 1.08, 1.06, 1.01, 0.93, 0.02, 0.01, -0.03, 0.06, 0.03, -0.05, 0.0),
        "kodak_ektar_100":     (0.26, 0.00, 1.20, 1.04, 1.00, 0.98, -0.01, -0.01, 0.01, 0.04, 0.01, -0.02, 0.0),
        "cinestill_800t":      (0.24, 0.02, 1.04, 0.95, 1.00, 1.07, -0.04, 0.01, 0.06, 0.04, 0.01, -0.02, 0.0),
        "cinestill_400d":      (0.18, 0.02, 1.04, 1.04, 1.00, 0.96, -0.01, 0.01, 0.02, 0.05, 0.02, -0.03, 0.0),
        "slay_portrait":       (0.10, 0.04, 0.96, 1.02, 1.01, 1.01, 0.01, 0.01, 0.01, 0.03, 0.02, 0.01, 0.0),
        "slay_amber":          (0.22, 0.02, 1.10, 1.07, 1.01, 0.91, 0.02, 0.00, -0.03, 0.07, 0.03, -0.06, 0.0),
        "slay_fade":           (0.08, 0.07, 0.86, 1.02, 1.00, 0.97, 0.02, 0.02, 0.00, 0.03, 0.02, -0.02, 0.0),
        "slay_film":           (0.28, 0.02, 1.05, 1.01, 1.00, 1.00, -0.05, 0.01, 0.05, 0.06, 0.02, -0.04, 0.0),
        "derby_sunshine":      (0.14, 0.03, 1.10, 1.04, 1.02, 0.96, 0.01, 0.01, -0.01, 0.05, 0.04, -0.03, 0.0),
        "fuji_acros":          (0.28, 0.01, 0.00, 1.00, 1.00, 1.00, 0.00, 0.00, 0.00, 0.01, 0.01, 0.01, 1.0),
        "ilford_hp5":          (0.20, 0.04, 0.00, 1.00, 1.00, 1.00, 0.01, 0.01, 0.01, 0.00, 0.00, 0.00, 1.0),
    }
    sp = specs.get(lut_id)
    if not sp:
        return None

    ct, lift, sat, rg, gg, bg, sr, sg, sb, hr, hg, hb, bw = sp

    def _transform(r: float, g: float, b: float) -> Tuple[float, float, float]:
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        if bw > 0.5:
            v = _scurve(lum, ct)
            v = lift + v * (1.0 - lift * 0.7)
            return (max(0.0, min(1.0, v + hr)), max(0.0, min(1.0, v + hg)), max(0.0, min(1.0, v + hb)))
        r1 = lum + (r - lum) * sat
        g1 = lum + (g - lum) * sat
        b1 = lum + (b - lum) * sat
        r1 = _scurve(max(0.0, min(1.0, r1 * rg)), ct)
        g1 = _scurve(max(0.0, min(1.0, g1 * gg)), ct)
        b1 = _scurve(max(0.0, min(1.0, b1 * bg)), ct)
        sh_w = (1.0 - lum) ** 1.6
        hi_w = lum ** 1.6
        r2 = lift + r1 * (1.0 - lift * 0.65) + sr * sh_w + hr * hi_w
        g2 = lift + g1 * (1.0 - lift * 0.65) + sg * sh_w + hg * hi_w
        b2 = lift + b1 * (1.0 - lift * 0.65) + sb * sh_w + hb * hi_w
        return (max(0.0, min(1.0, r2)), max(0.0, min(1.0, g2)), max(0.0, min(1.0, b2)))

    lut_obj = ImageFilter.Color3DLUT.generate(17, _transform)
    with _LUT_CACHE_LOCK:
        _LUT_CACHE[lut_id] = lut_obj
    return lut_obj


def _cpu_output(image, return_image):
    # Keep MCTS rollouts in memory. Existing Studio callers receive PNG bytes.
    if return_image:
        return image
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


def _cpu_input(source):
    if isinstance(source, Image.Image):
        check_image_size(*source.size)
        return source.convert("RGB")
    with open_checked_image(source) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


@bounded_transform
def cpu_pro_color_adjust(image_path, params: dict, *, return_image=False):
    """Pure local CPU Lightroom-grade lossless tonal & 3D LUT engine (<0.25s, zero GPU)."""
    t0 = time.monotonic()
    p = params or {}
    exposure = float(p.get("exposure") or 0.0)
    contrast = float(p.get("contrast") or 0.0)
    highlights = float(p.get("highlights") or 0.0)
    shadows = float(p.get("shadows") or 0.0)
    temperature = float(p.get("temperature") or 0.0)
    tint = float(p.get("tint") or 0.0)
    vibrance = float(p.get("vibrance") or 0.0)
    clarity = float(p.get("clarity") or 0.0)
    sharpen = float(p.get("sharpen") or 0.0)
    vignette = float(p.get("vignette") or 0.0)
    lut_id = str(p.get("lut") or "clean").strip()
    lut_strength = max(0.0, min(1.0, float(p.get("lut_strength") if p.get("lut_strength") is not None else 0.6)))

    im = _cpu_input(image_path)
    w, h = im.size

    # Bound NumPy intermediates independently of image height. Apply spatial filters
    # to the assembled frame so there are no seams between strips.
    def adjust_strip(top, bottom):
        arr = np.asarray(im.crop((0, top, w, bottom)), dtype=np.float32) / 255.0

        # 1. Exposure (EV stops)
        if abs(exposure) > 1e-3:
            arr = arr * (2.0 ** max(-2.5, min(2.5, exposure * 0.75)))

        # 2. White balance (Temperature & Tint)
        if abs(temperature) > 0.2 or abs(tint) > 0.2:
            t_norm = max(-1.0, min(1.0, temperature / 100.0))
            m_norm = max(-1.0, min(1.0, tint / 100.0))
            arr[..., 0] *= (1.0 + t_norm * 0.22 + m_norm * 0.08)
            arr[..., 1] *= (1.0 - m_norm * 0.12)
            arr[..., 2] *= (1.0 - t_norm * 0.22 + m_norm * 0.08)

        arr = np.clip(arr, 0.0, 1.0)

        # 3. Shadows & Highlights recovery
        if abs(shadows) > 0.5 or abs(highlights) > 0.5:
            lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            if abs(shadows) > 0.5:
                sh_amt = (shadows / 100.0) * 0.42
                sh_mask = ((1.0 - lum) ** 1.8)[..., None]
                arr = arr + sh_amt * sh_mask * (1.0 - arr)
            if abs(highlights) > 0.5:
                hi_amt = (highlights / 100.0) * 0.40
                hi_mask = (lum ** 1.8)[..., None]
                arr = arr + hi_amt * hi_mask * arr
            arr = np.clip(arr, 0.0, 1.0)

        # 4. Smooth S-curve Contrast
        if abs(contrast) > 0.5:
            c_amt = (contrast / 100.0) * 0.65
            centered = arr - 0.5
            arr = np.clip(0.5 + centered * (1.0 + c_amt) - c_amt * 2.0 * (centered ** 3), 0.0, 1.0)

        # 5. Skin-safe Vibrance
        if abs(vibrance) > 0.5:
            v_amt = (vibrance / 100.0) * 0.85
            max_c = arr.max(axis=-1, keepdims=True)
            min_c = arr.min(axis=-1, keepdims=True)
            cur_sat = max_c - min_c
            lum = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])[..., None]
            weight = 1.0 + v_amt * (1.0 - cur_sat * 0.75)
            arr = np.clip(lum + (arr - lum) * weight, 0.0, 1.0)

        # 6. Gentle Vignette
        if vignette > 0.5:
            vig_amt = min(0.65, (vignette / 100.0) * 0.85)
            yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[top:bottom, None]
            xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            r2 = xx * xx + yy * yy
            vig = 1.0 - vig_amt * np.clip((r2 - 0.35) / 1.15, 0.0, 1.0)
            arr = np.clip(arr * vig[..., None], 0.0, 1.0)

        return Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8))

    out_im = Image.new("RGB", (w, h))
    rows = max(1, 512_000 // w)
    for top in range(0, h, rows):
        out_im.paste(adjust_strip(top, min(h, top + rows)), (0, top))
    im.close()

    # 7. Clarity (midtone local contrast) & Sharpen
    if abs(clarity) > 0.5:
        radius = max(4.0, min(w, h) * 0.012)
        if clarity > 0:
            out_im = out_im.filter(ImageFilter.UnsharpMask(radius=radius, percent=int(clarity * 1.4), threshold=3))
        else:
            blurred = out_im.filter(ImageFilter.GaussianBlur(radius=radius * 0.5))
            out_im = Image.blend(out_im, blurred, min(0.45, abs(clarity) / 100.0))

    if sharpen > 0.5:
        out_im = out_im.filter(ImageFilter.UnsharpMask(radius=1.3, percent=int(sharpen * 2.2), threshold=2))

    # 8. 3D Film LUT blend
    lut_filter = _get_film_3d_lut(lut_id)
    if lut_filter is not None and lut_strength > 0.01:
        lut_im = out_im.filter(lut_filter)
        out_im = Image.blend(out_im, lut_im, lut_strength) if lut_strength < 0.995 else lut_im

    output = _cpu_output(out_im, return_image)
    elapsed = round(time.monotonic() - t0, 3)
    return output, {
        "editor": "pro_color",
        "editor_label": "专业无损调色台 (本地 CPU)",
        "lut": lut_id,
        "elapsed_sec": elapsed,
        "width": w,
        "height": h,
        "adjustments": {k: p[k] for k in (
            "exposure", "contrast", "highlights", "shadows", "temperature", "tint", "vibrance",
            "clarity", "sharpen", "vignette", "lut", "lut_strength"
        ) if k in p},
    }


def cpu_retouch_light(
    image_path: Path,
    style: str = "auto",
    lut: str = "auto",
    strength: float = 0.80,
    *, return_image=False,
):
    chosen_lut = lut if (lut and lut != "auto") else STYLE_TO_DEFAULT_LUT.get(style, "kodak_portra_400")
    params = {
        "exposure": 0.06,
        "contrast": 6,
        "highlights": -10,
        "shadows": 14,
        "vibrance": 8,
        "clarity": 6,
        "sharpen": 10,
        "lut": chosen_lut,
        "lut_strength": float(strength),
    }
    img_bytes, meta = cpu_pro_color_adjust(image_path, params, return_image=return_image)
    meta["editor"] = "pil_light"
    meta["editor_label"] = "无损调色 / 3D LUT (CPU)"
    meta["lut"] = chosen_lut
    meta["lut_strength"] = float(strength)
    meta["seed"] = 0
    meta["steps"] = 1
    meta["infer_width"] = meta["width"]
    meta["infer_height"] = meta["height"]
    meta["restored_to_orig"] = False
    return img_bytes, meta


def _estimate_horizon_tilt_deg(im: Image.Image) -> float:
    """Fast gradient-orientation peak estimator in [-4.5°, +4.5°] for auto horizon leveling."""
    small = im.convert("L")
    small.thumbnail((384, 384), Image.Resampling.BILINEAR)
    g = np.asarray(small, dtype=np.float32)
    if g.shape[0] < 32 or g.shape[1] < 32:
        return 0.0
    gx = g[1:-1, 2:] - g[1:-1, :-2]
    gy = g[2:, 1:-1] - g[:-2, 1:-1]
    mag = np.hypot(gx, gy)
    thresh = np.percentile(mag, 85)
    mask = mag > max(12.0, thresh)
    if mask.sum() < 80:
        return 0.0
    # Horizontal edges have gradient pointing near +-90 deg -> edge angle = atan2(gx, -gy) near 0
    angles = np.degrees(np.arctan2(gx[mask], np.abs(gy[mask]) + 1e-6))
    near_horiz = angles[np.abs(angles) <= 6.0]
    if near_horiz.size < 50:
        return 0.0
    hist, bins = np.histogram(near_horiz, bins=48, range=(-6.0, 6.0))
    peak_idx = int(np.argmax(hist))
    if hist[peak_idx] < near_horiz.size * 0.09:
        return 0.0
    tilt = float((bins[peak_idx] + bins[peak_idx + 1]) * 0.5)
    return round(tilt, 2) if abs(tilt) >= 0.35 else 0.0


@bounded_transform
def cpu_smart_crop(image_path, params: dict, *, return_image=False):
    """Pure local CPU lossless horizon level + aspect-ratio saliency/offset crop (<0.2s)."""
    t0 = time.monotonic()
    p = params or {}
    aspect = str(p.get("aspect") or "original").strip()
    keep_ratio = max(0.60, min(1.0, float(p.get("keep_ratio") if p.get("keep_ratio") is not None else 0.92)))
    manual_rot = float(p.get("rotate_deg") or 0.0)
    auto_level = bool(p.get("auto_level", True))
    off_x = max(-1.0, min(1.0, float(p.get("offset_x") or 0.0)))
    off_y = max(-1.0, min(1.0, float(p.get("offset_y") or 0.0)))

    im = _cpu_input(image_path)

    rot_deg = manual_rot
    if abs(rot_deg) < 0.05 and auto_level:
        rot_deg = -_estimate_horizon_tilt_deg(im)
    rot_deg = max(-15.0, min(15.0, rot_deg))

    if abs(rot_deg) >= 0.1:
        w0, h0 = im.size
        im = im.rotate(rot_deg, resample=Image.Resampling.BICUBIC, expand=False)
        # Inscribed clean rectangle crop so rotated borders leave zero black triangles
        rad = abs(math.radians(rot_deg))
        shrink = max(0.76, 1.0 - (math.sin(rad) * (max(w0, h0) / max(1, min(w0, h0))) * 0.55))
        cw = max(32, int(round(w0 * shrink)))
        ch = max(32, int(round(h0 * shrink)))
        lx = (w0 - cw) // 2
        ly = (h0 - ch) // 2
        im = im.crop((lx, ly, lx + cw, ly + ch))

    w, h = im.size
    ar_map = {"3:4": 3.0 / 4.0, "4:5": 4.0 / 5.0, "1:1": 1.0, "16:9": 16.0 / 9.0, "9:16": 9.0 / 16.0}
    target_ar = ar_map.get(aspect, w / max(1.0, float(h)))
    cur_ar = w / max(1.0, float(h))

    if cur_ar > target_ar:
        max_h = float(h)
        max_w = max_h * target_ar
    else:
        max_w = float(w)
        max_h = max_w / target_ar

    box_w = max(32, min(w, int(round(max_w * keep_ratio))))
    box_h = max(32, min(h, int(round(max_h * keep_ratio))))
    slack_x = max(0, w - box_w)
    slack_y = max(0, h - box_h)

    if abs(off_x) > 1e-3 or abs(off_y) > 1e-3:
        cx_left = int(round((slack_x * 0.5) * (1.0 + off_x)))
        cy_top = int(round((slack_y * 0.5) * (1.0 + off_y)))
    else:
        # Saliency center-of-mass bias so main subject / head isn't clipped
        sm = im.convert("L")
        sm.thumbnail((192, 192), Image.Resampling.BILINEAR)
        arr = np.asarray(sm, dtype=np.float32)
        gy = np.abs(arr[2:, 1:-1] - arr[:-2, 1:-1])
        gx = np.abs(arr[1:-1, 2:] - arr[1:-1, :-2])
        energy = gx + gy + 1e-3
        total_e = float(energy.sum())
        ys = np.linspace(0.0, 1.0, energy.shape[0], dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, energy.shape[1], dtype=np.float32)[None, :]
        sal_x = float((energy * xs).sum() / total_e)
        sal_y = float((energy * ys).sum() / total_e)
        cx_left = int(round(sal_x * w - box_w * 0.5))
        cy_top = int(round(sal_y * h - box_h * 0.5))

    x0 = max(0, min(slack_x, cx_left))
    y0 = max(0, min(slack_y, cy_top))
    cropped = im.crop((x0, y0, x0 + box_w, y0 + box_h))

    output = _cpu_output(cropped, return_image)
    elapsed = round(time.monotonic() - t0, 3)
    return output, {
        "editor": "smart_crop",
        "editor_label": "智能构图裁切 (本地 CPU)",
        "elapsed_sec": elapsed,
        "width": box_w,
        "height": box_h,
        "rotate_deg": round(rot_deg, 2),
        "crop_box": [x0, y0, x0 + box_w, y0 + box_h],
    }


@bounded_transform
def cpu_upscale(image_path: Path, scale: float = 2.0, sharpen: float = 0.40) -> Tuple[bytes, dict]:
    """Pure local CPU high-precision Lanczos detail upscale (<0.3s)."""
    t0 = time.monotonic()
    with open_checked_image(image_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
    w0, h0 = im.size
    eff_scale = max(1.1, min(4.0, float(scale)))
    if max(w0, h0) * eff_scale > 8192:
        eff_scale = max(1.0, 8192.0 / max(w0, h0))
    nw = max(32, int(round(w0 * eff_scale)))
    nh = max(32, int(round(h0 * eff_scale)))
    check_image_size(nw, nh)
    up = im.resize((nw, nh), Image.Resampling.LANCZOS)
    if sharpen > 0.02:
        up = up.filter(ImageFilter.UnsharpMask(radius=1.35, percent=int(round(sharpen * 130)), threshold=2))
        up = ImageEnhance.Contrast(up).enhance(1.02)
    buf = io.BytesIO()
    up.save(buf, format="PNG", compress_level=2)
    elapsed = round(time.monotonic() - t0, 3)
    return buf.getvalue(), {
        "editor": "upscale",
        "editor_label": f"{scale:g}× 高清放大 (本地 CPU)",
        "elapsed_sec": elapsed,
        "width": nw,
        "height": nh,
        "scale": round(eff_scale, 2),
    }
