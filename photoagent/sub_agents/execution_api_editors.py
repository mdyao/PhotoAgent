"""API-backed execution editors extracted from `execution.py`."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from typing import Any, Dict

import requests
from PIL import Image

from photoagent.sub_agents.execution_common import (
    cleanup_temp_file,
    extract_prompt,
    image_to_png_bytes,
    resolve_config_text,
    save_temp_image,
)
from photoagent.sub_agents.hosted_image_editors import _load_image_ref, relay_post

logger = logging.getLogger(__name__)


class BaseAPIImageEditor:
    """
    HTTP API 图像编辑器基类。

    子类只需覆盖:
    - EDITOR_NAME
    - DEFAULT_API_BASE
    - DEFAULT_TIMEOUT
    - ENDPOINT
    - _build_request_data(prompt)
    - _parse_edit_response(resp_json, orig_image)
    """

    EDITOR_NAME = "BaseAPI"
    DEFAULT_API_BASE = "http://localhost:8080"
    DEFAULT_TIMEOUT = 300
    ENDPOINT = "/run_file"

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        explicit_base = resolve_config_text(self.config.get("api_base"), "")
        if explicit_base:
            self.api_base = explicit_base.rstrip("/")
        else:
            self.api_base = self._load_api_base_from_json(self.DEFAULT_API_BASE)
        self.proxies = self.config.get("proxies", {"http": None, "https": None})
        self.timeout = int(self.config.get("timeout", self.DEFAULT_TIMEOUT))
        logger.info("🔍 %s: 验证 API 连通性", self.EDITOR_NAME)
        self._validate_api_connectivity()
        logger.info("✅ %s 初始化完成", self.EDITOR_NAME)

    def _load_api_base_from_json(self, default: str) -> str:
        cfg_path = self.config.get("server_info_path")
        if cfg_path:
            try:
                if os.path.exists(cfg_path):
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    base_url = data.get("base_url")
                    if isinstance(base_url, str) and base_url.startswith("http"):
                        logger.info(
                            "%s: 从 %s 读取 API 配置", self.EDITOR_NAME, cfg_path
                        )
                        return base_url.rstrip("/")
            except Exception as e:
                logger.debug(
                    "%s: 读取配置 %s 失败: %s", self.EDITOR_NAME, cfg_path, type(e).__name__
                )

        logger.debug("%s: 使用默认 API 配置", self.EDITOR_NAME)
        return default.rstrip("/")

    def get_api_info(self) -> Dict[str, Any]:
        try:
            resp = requests.get(f"{self.api_base}/info", proxies=self.proxies, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _validate_api_connectivity(self):
        info = self.get_api_info()
        if info.get("status") == "error":
            raise RuntimeError(
                f"{self.EDITOR_NAME} API 不可达 {self.api_base}: {info.get('message')}"
            )

    def edit(self, image: Image.Image, action: Dict[str, Any] = None) -> Image.Image:
        action = action or {}
        prompt = extract_prompt(action)
        tmp = save_temp_image(image)
        try:
            result = self._call_edit_api(prompt, tmp)
            if isinstance(result, dict) and result.get("status") == "error":
                raise RuntimeError(result.get("message", "API returned error status"))
            return self._parse_edit_response(result, image)
        except Exception as e:
            logger.error("%s 编辑失败: %s", self.EDITOR_NAME, e)
            raise
        finally:
            cleanup_temp_file(tmp)

    def _build_request_data(self, prompt: str) -> Dict[str, Any]:
        return {"prompt": prompt}

    def _call_edit_api(self, prompt: str, image_path: str) -> Dict[str, Any]:
        url = f"{self.api_base}{self.ENDPOINT}"
        data = self._build_request_data(prompt)
        try:
            with open(image_path, "rb") as f:
                start = time.time()
                resp = requests.post(
                    url,
                    data=data,
                    files={"file": f},
                    proxies=self.proxies,
                    timeout=self.timeout,
                )
                logger.info("⏱️ %s 调用耗时: %.2fs", self.EDITOR_NAME, time.time() - start)
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.Timeout:
            return {"status": "error", "message": "API timeout"}
        except requests.exceptions.RequestException as e:
            return {"status": "error", "message": str(e)}

    def _parse_edit_response(self, result: Dict[str, Any], orig_image: Image.Image) -> Image.Image:
        if result.get("status") == "success":
            output_path = result.get("output_path")
            if output_path and os.path.exists(output_path):
                with Image.open(output_path) as image:
                    return image.convert("RGB")
            logger.error("%s: 返回路径不存在 %s", self.EDITOR_NAME, output_path)
        else:
            logger.error("%s: API 返回失败 %s", self.EDITOR_NAME, result)
        return orig_image.copy()


class _PromptAPIEditor(BaseAPIImageEditor):
    """带 prompt 和编辑参数的 API 编辑器中间类。"""

    _DEFAULT_EDIT_PARAMS: Dict[str, Any] = {
        "negative_prompt": "",
        "height": 1024,
        "width": 1024,
        "num_steps": 28,
        "cfg_guidance": 6.0,
        "seed": 42,
        "task_type": "edit",
    }

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.default_params = {
            k: self.config.get(k, v)
            for k, v in self._DEFAULT_EDIT_PARAMS.items()
        }
        super().__init__(config)

    def _build_request_data(self, prompt: str) -> Dict[str, Any]:
        return {"prompt": prompt, **self.default_params}


class Step1XImageEditor(_PromptAPIEditor):
    EDITOR_NAME = "Step1X-Edit"
    DEFAULT_API_BASE = "http://127.0.0.1:23448"
    DEFAULT_TIMEOUT = 300


class ICEditImageEditor(_PromptAPIEditor):
    EDITOR_NAME = "ICEdit"
    DEFAULT_API_BASE = "http://127.0.0.1:23450"
    DEFAULT_TIMEOUT = 600

    _DEFAULT_EDIT_PARAMS = {
        "negative_prompt": "",
        "height": 512,
        "width": 512,
        "num_steps": 50,
        "cfg_guidance": 50.0,
        "seed": 0,
        "task_type": "edit",
    }

    def _load_api_base_from_json(self, default: str) -> str:
        base = super()._load_api_base_from_json(default)
        override = resolve_config_text(os.environ.get("ICEDIT_API_BASE"), "")
        if override.startswith("http"):
            u = override.rstrip("/")
            if u != base:
                logger.info(
                    "%s: 使用环境变量 ICEDIT_API_BASE=%s（覆盖 JSON/默认）", self.EDITOR_NAME, u
                )
            return u
        return base


class LuminaDiMOOImageEditor(_PromptAPIEditor):
    EDITOR_NAME = "Lumina-DiMOO"
    DEFAULT_API_BASE = "http://127.0.0.1:23448"
    DEFAULT_TIMEOUT = 600

    _DEFAULT_EDIT_PARAMS = {
        "negative_prompt": "",
        "height": 512,
        "width": 512,
        "num_steps": 64,
        "cfg_guidance": 2.5,
        "seed": 0,
        "task_type": "edit",
    }


class RotationCorrectionImageEditor(BaseAPIImageEditor):
    EDITOR_NAME = "RotationCorrection"
    DEFAULT_API_BASE = "http://127.0.0.1:23448"
    DEFAULT_TIMEOUT = 600
    ENDPOINT = "/correct_file"

    def _build_request_data(self, prompt: str) -> Dict[str, Any]:
        del prompt
        return {}


class CropImageEditor(BaseAPIImageEditor):
    EDITOR_NAME = "Crop"
    DEFAULT_API_BASE = "http://127.0.0.1:23450"
    DEFAULT_TIMEOUT = 600
    ENDPOINT = "/crop_file"

    def _build_request_data(self, prompt: str) -> Dict[str, Any]:
        del prompt
        return {}


class FluxAPIImageEditor:
    """Black Forest Labs 官方 Flux API。"""

    DEFAULT_BASE = "https://api.bfl.ai"
    DEFAULT_MODEL = "flux-kontext-pro"

    def __init__(self, config: Dict[str, Any] = None):
        from .execution_common import resolve_credential_and_endpoint

        self.config = config or {}
        self.api_key, self.base_url = resolve_credential_and_endpoint(
            self.config,
            default_key_envs=("BFL_API_KEY",),
            default_base_url=self.DEFAULT_BASE,
            default_base_envs=(),
            base_fields=("base_url", "api_base"),
            allow_official_for_literal_key=True,
            require_explicit_base=bool(self.config.get("require_base_url")),
        )
        self.model = self.config.get("model", self.DEFAULT_MODEL)
        self.timeout = int(self.config.get("timeout", 600))
        self.poll_interval = float(self.config.get("poll_interval", 2.0))
        if not self.api_key:
            logger.warning("FluxAPIImageEditor: BFL_API_KEY is not set; this editor is unavailable")
        elif not self.base_url:
            logger.warning("FluxAPIImageEditor: gateway base_url is required but not configured")
        logger.info("✅ FluxAPIImageEditor 初始化: model=%s", self.model)

    def is_available(self) -> bool:
        return bool(self.api_key and self.base_url)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        if not self.api_key:
            raise RuntimeError("FluxAPIImageEditor: BFL_API_KEY is not set")
        if not self.base_url:
            raise RuntimeError(
                "FluxAPIImageEditor: gateway base_url is required but not configured"
            )
        prompt = extract_prompt(action)
        img_b64 = self._image_to_b64(image)

        try:
            create_url = f"{self.base_url}/v1/{self.model}"
            body = {
                "prompt": prompt,
                "input_image": img_b64,
                "output_format": self.config.get("output_format", "png"),
                "safety_tolerance": int(self.config.get("safety_tolerance", 2)),
            }
            for k in ("seed", "aspect_ratio", "prompt_upsampling"):
                if k in self.config:
                    body[k] = self.config[k]
            r = requests.post(
                create_url,
                headers={"x-key": self.api_key, "Content-Type": "application/json"},
                json=body,
                allow_redirects=False,
                timeout=self.timeout,
            )
            if not 200 <= r.status_code < 300:
                raise RuntimeError(f"BFL HTTP {r.status_code}")
            created = r.json()
            task_id = created.get("id")
            if not task_id:
                raise RuntimeError("BFL: response has no id")

            # BFL returns a region-specific polling_url; fall back to the global endpoint.
            poll_url = created.get("polling_url") or f"{self.base_url}/v1/get_result"
            from urllib.parse import urlsplit

            origin = urlsplit(self.base_url)
            target = urlsplit(poll_url)
            # Only the configured origin or BFL's regional API may receive the key.
            if (target.scheme, target.netloc) != (origin.scheme, origin.netloc):
                if not (
                    origin.hostname == "api.bfl.ai"
                    and target.scheme == "https"
                    and re.fullmatch(r"api\.(us|eu)[0-9]*\.bfl\.ai", target.netloc)
                ):
                    raise RuntimeError("Untrusted BFL polling origin")
            start = time.time()
            while time.time() - start < self.timeout:
                pr = requests.get(
                    poll_url,
                    params=None if target.query else {"id": task_id},
                    headers={"x-key": self.api_key},
                    timeout=30,
                    allow_redirects=False,
                )
                if not 200 <= pr.status_code < 300:
                    raise RuntimeError(f"BFL polling HTTP {pr.status_code}")
                data = pr.json()
                status = data.get("status", "")
                if status == "Ready":
                    sample_url = (data.get("result") or {}).get("sample")
                    if not sample_url:
                        raise RuntimeError("BFL Ready 但缺少 sample url")
                    return _load_image_ref(sample_url)
                if status in ("Error", "Failed", "Content Moderated"):
                    raise RuntimeError(f"BFL 任务失败: {status} - {data}")
                time.sleep(self.poll_interval)
            raise RuntimeError(f"BFL 任务超时: {task_id}")
        except Exception as e:
            logger.error("FluxAPIImageEditor failed (%s)", type(e).__name__)
            raise RuntimeError(
                "FluxAPIImageEditor: API 编辑失败（将尝试路由链中的下一个编辑器）"
            ) from e

    def _image_to_b64(self, image: Image.Image) -> str:
        return base64.b64encode(image_to_png_bytes(image)).decode("utf-8")


class RelayImageEditor:
    """OpenAI-compatible relay with credentials scoped to the configured gateway."""

    def __init__(self, config: Dict[str, Any], provider: str = "openai_compat"):
        from photoagent.providers import PROVIDERS
        from photoagent.sub_agents.execution_common import resolve_credential_and_endpoint

        if provider == "libtv":
            spec = PROVIDERS[provider]
            base_envs = (spec.base_url_env,) if spec.base_url_env else ()
            key_envs = spec.key_envs
        else:
            base_envs = ("PHOTOAGENT_CUSTOM_EDIT_BASE_URL",)
            key_envs = ("PHOTOAGENT_CUSTOM_EDIT_API_KEY",)
        self.api_key, self.base_url = resolve_credential_and_endpoint(
            config,
            default_key_envs=key_envs,
            default_base_url="",
            default_base_envs=base_envs,
            base_fields=("base_url", "api_base"),
            allow_official_for_literal_key=False,
            allow_default_on_unset_standard_base_env=False,
            require_explicit_base=bool(config.get("require_base_url")),
        )
        self.model = resolve_config_text(
            config.get("model"), "nano-banana-3" if provider == "libtv" else ""
        )
        self.chat = bool(config.get("use_chat_completions", False))
        self.timeout = float(config.get("timeout", 300))
        self.extra = dict(config.get("extra_input") or {})

    def is_available(self) -> bool:
        return bool(self.base_url.lower().startswith("https://") and self.api_key and self.model)

    def edit(self, image: Image.Image, action: Dict[str, Any]) -> Image.Image:
        if not self.is_available():
            raise RuntimeError("Relay editor needs a public HTTPS base_url, api_key and model")
        prompt = extract_prompt(action)
        raw = image_to_png_bytes(image)
        fields = {**self.extra, "model": self.model}
        if self.chat:
            endpoint = "chat/completions"
            uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
            fields["messages"] = [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": uri}},
            ]}]
            fields.setdefault("modalities", ["text", "image"])
            kwargs = {"json": fields}
        else:
            endpoint = "images/edits"
            fields["prompt"] = prompt
            kwargs = {"data": fields, "files": {"image": ("input.png", raw, "image/png")}}
        result = relay_post(self.base_url, endpoint, self.api_key, self.timeout, **kwargs)
        if self.chat:
            message = result["choices"][0]["message"]
            content = message.get("images") or message.get("content") or [message]
            items = content if isinstance(content, list) else [content]
        else:
            items = result["data"]
        for item in items:
            if isinstance(item, dict):
                item = item.get("b64_json") or item.get("image_url") or item.get("url")
                if isinstance(item, dict):
                    item = item.get("url")
            if not isinstance(item, str):
                continue
            if self.chat and not item.startswith(("https://", "http://", "data:image/")):
                if not re.fullmatch(r"[a-zA-Z0-9+/]+={0,2}", item) or len(item) % 4:
                    continue  # chat content may also contain text
            return _load_image_ref(item, self.timeout)
        raise RuntimeError("No image in relay response")
