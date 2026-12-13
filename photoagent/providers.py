"""Unified vision-language chat client for every LLM/VLM call in PhotoAgent.

The perceiver, the instruction-following judge and the text planner all go
through :class:`VLMClient`, so supporting a new provider is a one-line entry in
:data:`PROVIDERS`.

Providers
---------
``provider: auto`` (the default) picks the first provider whose API key is set,
in the order of :data:`AUTO_ORDER`. Explicit names:

* ``openai``      – OpenAI (``OPENAI_API_KEY``; ``OPENAI_API_BASE`` overrides the URL)
* ``anthropic``   – Anthropic Claude, native Messages API (``ANTHROPIC_API_KEY``)
* ``gemini``      – Google Gemini via its OpenAI-compatible endpoint (``GEMINI_API_KEY``)
* ``azure``       – Azure OpenAI (``AZURE_OPENAI_API_KEY`` + ``AZURE_OPENAI_ENDPOINT``)
* ``openrouter``  – OpenRouter (``OPENROUTER_API_KEY``)
* ``dashscope``   – Alibaba Qwen-VL (``DASHSCOPE_API_KEY``)
* ``ark``         – Volcengine Ark / Doubao (``ARK_API_KEY``)
* ``zhipu``       – Zhipu GLM-V (``ZHIPUAI_API_KEY``)
* ``siliconflow`` – SiliconFlow (``SILICONFLOW_API_KEY``)
* ``xai``         – xAI Grok (``XAI_API_KEY``)
* ``together``    – Together AI (``TOGETHER_API_KEY``)
* ``groq``        – Groq (``GROQ_API_KEY``)
* ``ollama``      – local Ollama server (no key; ``OLLAMA_BASE_URL``)
* ``vllm``        – any local OpenAI-compatible server, e.g. vLLM / LM Studio / SGLang
  (``VLLM_BASE_URL``, default ``http://localhost:8000/v1``)
* ``libtv``       – LibTV gateway (``LIBTV_BASE_URL`` and ``LIBTV_ACCESS_KEY`` or ``LIBTV_API_KEY``)
* ``openai_compat`` – any other OpenAI-compatible gateway (``base_url`` + ``api_key`` in config)

Every value in a provider config may be a literal, ``env:VAR`` or ``${VAR}``.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    kind: str  # "openai" (chat.completions compatible) | "anthropic" | "azure"
    base_url: str
    key_envs: tuple
    default_model: str
    base_url_env: str = ""
    needs_key: bool = True


PROVIDERS: Dict[str, ProviderSpec] = {
    p.name: p
    for p in (
        ProviderSpec("openai", "openai", "https://api.openai.com/v1",
                     ("OPENAI_API_KEY",), "gpt-6-luna", base_url_env="OPENAI_API_BASE"),
        ProviderSpec("anthropic", "anthropic", "https://api.anthropic.com",
                     ("ANTHROPIC_API_KEY",), "claude-opus-5-5",
                     base_url_env="ANTHROPIC_BASE_URL"),
        ProviderSpec("gemini", "openai",
                     "https://generativelanguage.googleapis.com/v1beta/openai",
                     ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "gemini-3.5-flash-lite"),
        ProviderSpec("azure", "azure", "", ("AZURE_OPENAI_API_KEY",), "gpt-6-luna",
                     base_url_env="AZURE_OPENAI_ENDPOINT"),
        ProviderSpec("openrouter", "openai", "https://openrouter.ai/api/v1",
                     ("OPENROUTER_API_KEY",), "openai/gpt-6-luna"),
        ProviderSpec("dashscope", "openai",
                     "https://dashscope.aliyuncs.com/compatible-mode/v1",
                     ("DASHSCOPE_API_KEY",), "qwen-vl-max", base_url_env="DASHSCOPE_BASE_URL"),
        ProviderSpec("ark", "openai", "https://ark.cn-beijing.volces.com/api/v3",
                     ("ARK_API_KEY", "VOLCENGINE_API_KEY"), "doubao-seed-1-6-vision-250815",
                     base_url_env="ARK_BASE_URL"),
        ProviderSpec("zhipu", "openai", "https://open.bigmodel.cn/api/paas/v4",
                     ("ZHIPUAI_API_KEY", "ZHIPU_API_KEY"), "glm-4.5v"),
        ProviderSpec("siliconflow", "openai", "https://api.siliconflow.cn/v1",
                     ("SILICONFLOW_API_KEY",), "Qwen/Qwen2.5-VL-72B-Instruct",
                     base_url_env="SILICONFLOW_BASE_URL"),
        ProviderSpec("xai", "openai", "https://api.x.ai/v1",
                     ("XAI_API_KEY", "GROK_API_KEY"), "grok-4"),
        ProviderSpec("together", "openai", "https://api.together.xyz/v1",
                     ("TOGETHER_API_KEY",), "Qwen/Qwen2.5-VL-72B-Instruct"),
        ProviderSpec("groq", "openai", "https://api.groq.com/openai/v1",
                     ("GROQ_API_KEY",), "meta-llama/llama-4-scout-17b-16e-instruct"),
        ProviderSpec("ollama", "openai", "http://localhost:11434/v1", (), "qwen2.5vl:7b",
                     base_url_env="OLLAMA_BASE_URL", needs_key=False),
        ProviderSpec("vllm", "openai", "http://localhost:8000/v1", ("VLLM_API_KEY",),
                     "Qwen/Qwen2.5-VL-7B-Instruct", base_url_env="VLLM_BASE_URL",
                     needs_key=False),
        ProviderSpec("libtv", "openai", "", ("LIBTV_ACCESS_KEY", "LIBTV_API_KEY"),
                     "gpt-6-luna", base_url_env="LIBTV_BASE_URL"),
        ProviderSpec("openai_compat", "openai", "", ("OPENAI_API_KEY",), "gpt-6-luna",
                     base_url_env="OPENAI_API_BASE"),
    )
}

# Order used by ``provider: auto``. Local servers are never auto-selected.
AUTO_ORDER = (
    "openai", "anthropic", "gemini", "openrouter", "azure", "dashscope", "ark",
    "zhipu", "siliconflow", "xai", "together", "groq", "libtv",
)

# Old config values that map onto a provider name.
_ALIASES = {
    "liblibai": "libtv",
    "claude": "anthropic",
    "google": "gemini",
    "qwen": "dashscope",
    "volcengine": "ark",
    "doubao": "ark",
    "glm": "zhipu",
    "grok": "xai",
    "lmstudio": "vllm",
    "sglang": "vllm",
    "openai_compat_chat": "openai_compat",
}


class ProviderNotConfiguredError(RuntimeError):
    """Raised when no API key / endpoint is available for the requested provider."""


class CredentialBindingError(ProviderNotConfiguredError):
    """Raised when runtime provider/endpoint drift would rebind an explicit credential."""


@dataclass(frozen=True)
class CredentialBinding:
    """Established provider and destination-origin provenance for an explicit credential."""

    provider: Optional[str]
    origin: Optional[tuple]
    strict_origin: bool
    unresolved: bool = False


def resolve_value(raw: Any) -> str:
    """Resolve ``env:VAR`` / ``${VAR}`` / literal config values to a string."""
    if raw is None:
        return ""
    from photoagent.sub_agents.execution_common import parse_env_ref

    s = str(raw).strip()
    is_ref, env_name = parse_env_ref(s)
    if is_ref:
        return (os.environ.get(env_name, "") or "").strip() if env_name else ""
    return s


def _key_from_env(spec: ProviderSpec) -> str:
    for env in spec.key_envs:
        v = (os.environ.get(env, "") or "").strip()
        if v:
            return v
    return ""


def normalize_provider_name(name: Any) -> str:
    n = str(name or "auto").strip().lower()
    return _ALIASES.get(n, n)


def _configured(spec: ProviderSpec) -> bool:
    has_base = spec.base_url or os.environ.get(spec.base_url_env, "").strip()
    return bool(has_base and (not spec.needs_key or _key_from_env(spec)))


def available_providers() -> List[str]:
    """Providers (in auto order) whose API key is present in the environment."""
    return [n for n in AUTO_ORDER if _configured(PROVIDERS[n])]



def detect_provider() -> str:
    found = available_providers()
    if not found:
        raise ProviderNotConfiguredError(
            "No LLM/VLM API key found. Set one of: "
            + ", ".join(e for n in AUTO_ORDER for e in PROVIDERS[n].key_envs[:1])
            + " (or set perceiver.provider to 'ollama' / 'vllm' for a local server). "
            "See .env.example."
        )
    return found[0]


@dataclass
class ResolvedProvider:
    name: str
    kind: str
    model: str
    api_key: str = field(repr=False)
    base_url: str = field(repr=False)
    extra: Dict[str, Any]


def resolve_provider(cfg: Optional[Mapping[str, Any]] = None) -> ResolvedProvider:
    """Turn a config mapping into concrete endpoint settings.

    Recognised keys: ``provider``, ``model`` (alias ``model_id`` / ``vlm_model`` /
    ``llm_model``), ``api_key``, ``base_url`` (alias ``api_base``), ``api_version``.
    """
    from photoagent.sub_agents.execution_common import (
        env_var_name,
        parse_env_ref,
        resolve_credential,
        resolve_credential_and_endpoint,
        resolve_endpoint,
    )

    cfg = dict(cfg or {})
    env_provider = os.environ.get("PHOTOAGENT_VLM_PROVIDER", "").strip()
    raw_provider_cfg = cfg.get("provider")
    provider_is_env_ref, _ = parse_env_ref(raw_provider_cfg)
    resolved_cfg_provider = resolve_value(raw_provider_cfg)
    raw_provider = resolved_cfg_provider
    provider_from_ambient = False
    if env_provider and normalize_provider_name(raw_provider) == "auto":
        raw_provider = env_provider
        provider_from_ambient = True
    name = normalize_provider_name(raw_provider)

    has_base_field = (
        ("base_url" in cfg and cfg["base_url"] is not None)
        or ("api_base" in cfg and cfg["api_base"] is not None)
    )
    raw_base_spec = (
        cfg["base_url"]
        if ("base_url" in cfg and cfg["base_url"] is not None)
        else cfg.get("api_base")
    )
    explicit_base = (
        resolve_endpoint(
            cfg,
            require_explicit=True,
            allow_default_on_unset_standard_base_env=False,
        )
        if has_base_field
        else ""
    )
    if has_base_field and not explicit_base:
        raise ProviderNotConfiguredError(
            f"Configured base_url ({raw_base_spec!r}) resolved empty; refusing fallback."
        )

    has_key_field = (
        ("api_key" in cfg and cfg["api_key"] is not None)
        or ("api_key_env" in cfg and cfg["api_key_env"] is not None)
    )
    raw_key_spec = (
        cfg["api_key"]
        if ("api_key" in cfg and cfg["api_key"] is not None)
        else cfg.get("api_key_env")
    )
    key_env_hint = env_var_name(raw_key_spec)
    if (
        not key_env_hint
        and ("api_key" not in cfg or cfg["api_key"] is None)
        and cfg.get("api_key_env")
    ):
        key_env_hint = str(cfg["api_key_env"]).strip()

    if name == "auto":
        if explicit_base:
            # A custom base_url without a provider means "some OpenAI-compatible gateway".
            name = "openai_compat"
        elif has_key_field:
            matched = next(
                (p.name for p in PROVIDERS.values() if key_env_hint and key_env_hint in p.key_envs),
                None,
            )
            if matched:
                name = matched
            else:
                raise ProviderNotConfiguredError(
                    "Custom api_key with provider='auto' requires an explicit provider or base_url."
                )
        else:
            name = detect_provider()
    if name not in PROVIDERS:
        raise ValueError(
            f"Unknown provider {name!r}. Choose one of: auto, {', '.join(PROVIDERS)}"
        )
    spec = PROVIDERS[name]

    _, _, is_foreign_key, _ = resolve_credential(cfg, default_key_envs=spec.key_envs)
    if (
        provider_from_ambient
        and has_key_field
        and is_foreign_key
        and (not has_base_field or (provider_is_env_ref and not resolved_cfg_provider))
    ):
        raise ProviderNotConfiguredError(
            f"Explicit api_key cannot be paired with fallback provider {name!r} "
            f"(configured provider={raw_provider_cfg!r} did not resolve explicitly)."
        )
    api_key, base_url = resolve_credential_and_endpoint(
        cfg,
        default_key_envs=spec.key_envs,
        default_base_url=spec.base_url,
        default_base_envs=(spec.base_url_env,) if spec.base_url_env else (),
        allow_official_for_literal_key=(name != "openai_compat"),
        allow_default_on_unset_standard_base_env=False,
        require_explicit_base=(name == "openai_compat" and is_foreign_key),
    )
    model = (
        resolve_value(
            cfg.get("model") or cfg.get("model_id") or cfg.get("vlm_model") or cfg.get("llm_model")
        )
        or os.environ.get("PHOTOAGENT_VLM_MODEL", "").strip()
        or spec.default_model
    )

    if not base_url:
        raise ProviderNotConfiguredError(
            f"provider {name!r} needs a base_url "
            f"({'set ' + spec.base_url_env if spec.base_url_env else 'set base_url in config'})."
        )
    if spec.needs_key and not api_key:
        envs = " or ".join(spec.key_envs) or "api_key in config"
        raise ProviderNotConfiguredError(f"provider {name!r} needs an API key: set {envs}.")
    if not model:
        raise ProviderNotConfiguredError(f"provider {name!r} needs a model name in config.")
    extra = {"api_version": resolve_value(cfg.get("api_version")) or "2024-10-21"}
    return ResolvedProvider(name, spec.kind, model, api_key or "not-needed", base_url, extra)


_INHERITED_VLM_BINDINGS: ContextVar[
    Optional[Mapping[Tuple[str, str, str], "CredentialBinding"]]
] = ContextVar("_INHERITED_VLM_BINDINGS", default=None)


def vlm_credential_signature(cfg: Optional[Mapping[str, Any]]) -> Tuple[str, str, str]:
    """Return declarative ``(provider, credential, endpoint)`` identity for *cfg*."""
    if not isinstance(cfg, Mapping):
        return ("", "", "")
    from photoagent.sub_agents.execution_common import (
        _norm_endpoint_cred,
        _norm_endpoint_url,
        _norm_provider,
    )

    prov = _norm_provider(cfg.get("provider"))
    cred = ""
    for k in ("api_key", "api_key_env"):
        if k in cfg and cfg[k] is not None:
            v = _norm_endpoint_cred(k, cfg[k])
            cred = v if v else "__blank__"
            break
    url = ""
    for k in ("base_url", "api_base"):
        if k in cfg and cfg[k] is not None:
            v = _norm_endpoint_url(cfg[k])
            url = v if v else "__blank__"
            break
    return (prov, cred, url)


@contextmanager
def inherited_vlm_bindings(
    bindings: Optional[Mapping[Tuple[str, str, str], "CredentialBinding"]],
) -> Iterator[None]:
    """Scope inherited VLM credential bindings across delegated request initialization."""
    token = _INHERITED_VLM_BINDINGS.set(bindings)
    try:
        yield
    finally:
        _INHERITED_VLM_BINDINGS.reset(token)


def capture_credential_binding(
    cfg: Optional[Mapping[str, Any]],
) -> Optional[CredentialBinding]:
    """Capture provider and destination-origin provenance for an explicit credential.

    - Returns ``None`` only when *cfg* has no explicit credential field (ambient env keys).
    - When *cfg* declares ``api_key`` or ``api_key_env`` and currently resolves, returns a
      complete :class:`CredentialBinding`.
    - When *cfg* declares an explicit credential that cannot yet resolve, preserves any
      resolvable provider/origin provenance with ``unresolved=True`` so lazy clients fail
      closed rather than falling back to unbound behavior.
    """
    if not isinstance(cfg, Mapping):
        return None
    has_key_field = (
        ("api_key" in cfg and cfg["api_key"] is not None)
        or ("api_key_env" in cfg and cfg["api_key_env"] is not None)
    )
    if not has_key_field:
        return None

    inherited = _INHERITED_VLM_BINDINGS.get()
    sig = vlm_credential_signature(cfg)
    if inherited is not None and sig[1] and sig in inherited:
        return inherited[sig]

    from photoagent.sub_agents.execution_common import (
        _url_origin,
        resolve_credential,
        resolve_endpoint,
    )

    try:
        resolved = resolve_provider(cfg)
    except Exception:
        raw_prov = resolve_value(cfg.get("provider"))
        norm_prov = normalize_provider_name(raw_prov) if raw_prov else ""
        partial_provider = norm_prov if norm_prov in PROVIDERS else None
        has_base = (
            ("base_url" in cfg and cfg["base_url"] is not None)
            or ("api_base" in cfg and cfg["api_base"] is not None)
        )
        partial_origin = None
        if has_base:
            explicit_base = resolve_endpoint(
                cfg,
                require_explicit=True,
                allow_default_on_unset_standard_base_env=False,
            )
            if explicit_base:
                partial_origin = _url_origin(explicit_base)
        elif partial_provider is not None and PROVIDERS[partial_provider].base_url:
            spec = PROVIDERS[partial_provider]
            _, _, is_foreign, key_env = resolve_credential(
                cfg, default_key_envs=spec.key_envs
            )
            if not is_foreign and key_env and spec.base_url_env:
                env_base = (os.environ.get(spec.base_url_env, "") or "").strip()
                partial_origin = _url_origin(env_base or spec.base_url)
            elif not is_foreign or (not key_env):
                partial_origin = _url_origin(spec.base_url)
        binding = CredentialBinding(
            provider=partial_provider,
            origin=partial_origin,
            strict_origin=True,
            unresolved=True,
        )
        if isinstance(inherited, dict) and sig[1]:
            inherited.setdefault(sig, binding)
        return binding

    spec = PROVIDERS[resolved.name]
    _, is_explicit, _, _ = resolve_credential(
        cfg, default_key_envs=spec.key_envs
    )
    if not is_explicit:
        return None
    binding = CredentialBinding(
        provider=resolved.name,
        origin=_url_origin(resolved.base_url),
        strict_origin=True,
        unresolved=False,
    )
    if isinstance(inherited, dict) and sig[1]:
        inherited.setdefault(sig, binding)
    return binding


def _encode_image(img: Image.Image, max_side: int) -> str:
    im = img.convert("RGB")
    if max_side and max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


class VLMClient:
    """Minimal multimodal chat client: ``chat(prompt, images) -> str``."""

    def __init__(
        self,
        cfg: Optional[Mapping[str, Any]] = None,
        *,
        timeout: float = 120.0,
        credential_binding: Optional[Any] = None,
    ):
        from photoagent.sub_agents.execution_common import _url_origin, resolve_credential

        self.cfg = dict(cfg or {})
        self.resolved = resolve_provider(self.cfg)
        self.timeout = float(self.cfg.get("timeout", timeout))
        self.max_image_side = int(self.cfg.get("max_image_side", 1536))
        self._client = None
        self._owned_client = None

        spec = PROVIDERS[self.resolved.name]
        _, is_explicit_key, is_foreign_key, key_env = resolve_credential(
            self.cfg, default_key_envs=spec.key_envs
        )
        # Bind explicit credentials to the established provider and origin so runtime
        # provider or destination changes never misroute them.
        self._has_explicit_cred = bool(is_explicit_key)
        inherited = _INHERITED_VLM_BINDINGS.get()
        sig = vlm_credential_signature(self.cfg) if is_explicit_key else ("", "", "")
        if credential_binding is None and is_explicit_key and inherited is not None:
            if sig[1] and sig in inherited:
                credential_binding = inherited[sig]
        if credential_binding is not None:
            if isinstance(credential_binding, CredentialBinding):
                bound_provider = credential_binding.provider
                bound_origin = credential_binding.origin
                bound_strict = bool(credential_binding.strict_origin)
            else:
                bound_provider, bound_origin, bound_strict = credential_binding
                bound_strict = bool(bound_strict)
            self._has_explicit_cred = True
            self._cred_bound_provider = bound_provider
            self._cred_bound_origin = bound_origin
            self._cred_bound_origin_strict = bound_strict
            if (
                not self._cred_bound_provider
                or self.resolved.name != self._cred_bound_provider
                or (
                    self._cred_bound_origin_strict
                    and (
                        not self._cred_bound_origin
                        or _url_origin(self.resolved.base_url) != self._cred_bound_origin
                    )
                )
            ):
                raise CredentialBindingError(
                    f"Refusing to reuse explicit credential bound to provider "
                    f"{self._cred_bound_provider!r} ({self._cred_bound_origin!r}) for "
                    f"{self.resolved.name!r} ({self.resolved.base_url})."
                )
        else:
            self._cred_bound_origin_strict = bool(is_explicit_key)
            self._cred_bound_provider = self.resolved.name
            self._cred_bound_origin = _url_origin(self.resolved.base_url)
        if self._has_explicit_cred and isinstance(inherited, dict) and sig[1]:
            inherited.setdefault(
                sig,
                CredentialBinding(
                    provider=self._cred_bound_provider,
                    origin=self._cred_bound_origin,
                    strict_origin=bool(self._cred_bound_origin_strict),
                    unresolved=False,
                ),
            )

    def _refresh_resolved(self) -> None:
        """Re-resolve provider credentials/endpoints so rotation and removal take effect."""
        if self._client is not None and self._client is not self._owned_client:
            # Externally injected custom/mock client — preserve untouched.
            return
        from photoagent.sub_agents.execution_common import _url_origin

        try:
            fresh = resolve_provider(self.cfg)
        except Exception:
            self._client = None
            self._owned_client = None
            raise
        if self._has_explicit_cred and (
            fresh.name != self._cred_bound_provider
            or (
                self._cred_bound_origin_strict
                and _url_origin(fresh.base_url) != self._cred_bound_origin
            )
        ):
            self._client = None
            self._owned_client = None
            raise CredentialBindingError(
                f"Refusing to reuse explicit credential bound to provider "
                f"{self._cred_bound_provider!r} for {fresh.name!r} ({fresh.base_url})."
            )
        if (
            fresh.name != self.resolved.name
            or fresh.kind != self.resolved.kind
            or fresh.api_key != self.resolved.api_key
            or fresh.base_url != self.resolved.base_url
            or fresh.model != self.resolved.model
            or fresh.extra != self.resolved.extra
        ):
            self.resolved = fresh
            self._client = None
            self._owned_client = None

    @property
    def provider(self) -> str:
        return self.resolved.name

    @property
    def model(self) -> str:
        return self.resolved.model

    def describe(self) -> str:
        return f"{self.resolved.name}:{self.resolved.model}"

    # ------------------------------------------------------------------ clients
    def _get_client(self):
        self._refresh_resolved()
        if self._client is not None:
            return self._client
        r = self.resolved
        if r.kind == "anthropic":
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover - depends on env
                raise ImportError(
                    "provider 'anthropic' requires `pip install anthropic`"
                ) from e
            client = anthropic.Anthropic(
                api_key=r.api_key, base_url=r.base_url, timeout=self.timeout
            )
        elif r.kind == "azure":
            from openai import AzureOpenAI

            client = AzureOpenAI(
                api_key=r.api_key, azure_endpoint=r.base_url,
                api_version=r.extra["api_version"], timeout=self.timeout,
            )
        else:
            from openai import OpenAI

            client = OpenAI(
                api_key=r.api_key, base_url=r.base_url, timeout=self.timeout,
                max_retries=int(self.cfg.get("max_retries", 2)),
            )
        self._client = client
        self._owned_client = client
        return self._client

    # --------------------------------------------------------------------- chat
    def chat(
        self,
        prompt: str,
        images: Sequence[Image.Image] = (),
        *,
        system: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        """Send ``images`` (in order) followed by ``prompt``; return the text reply."""
        self._refresh_resolved()
        b64s = [_encode_image(im, self.max_image_side) for im in images or ()]
        import time as _time

        t0 = _time.time()
        self._last_usage = (0, 0)
        if self.resolved.kind == "anthropic":
            out = self._chat_anthropic(prompt, b64s, system, max_tokens, temperature, json_mode)
        else:
            out = self._chat_openai(prompt, b64s, system, max_tokens, temperature, json_mode)
        from photoagent import usage

        usage.record_vlm(self.resolved.model, *self._last_usage, _time.time() - t0)
        return out

    def _note_usage(self, resp) -> None:
        u = getattr(resp, "usage", None)
        if u is None:
            return
        inp = getattr(u, "prompt_tokens", None) or getattr(u, "input_tokens", 0) or 0
        out = getattr(u, "completion_tokens", None) or getattr(u, "output_tokens", 0) or 0
        prev = getattr(self, "_last_usage", (0, 0))
        self._last_usage = (prev[0] + int(inp), prev[1] + int(out))

    def _chat_openai(self, prompt, b64s, system, max_tokens, temperature, json_mode) -> str:
        content: List[Dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}}
            for b in b64s
        ]
        content.append({"type": "text", "text": prompt})
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        kwargs: Dict[str, Any] = {
            "model": self.resolved.model,
            "messages": messages,
            "temperature": max(0.0, min(float(temperature), 1.0)),
        }
        # OpenAI reasoning models (o-series, gpt-5, gpt-6) use max_completion_tokens
        # and reject temperature when reasoning is active (default for gpt-6-luna).
        if self.resolved.name in ("openai", "azure"):
            kwargs["max_completion_tokens"] = int(max_tokens)
            if self.resolved.model.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")):
                kwargs.pop("temperature", None)
        else:
            kwargs["max_tokens"] = int(max_tokens)
        if json_mode and self.resolved.name in ("openai", "azure", "openrouter", "gemini"):
            kwargs["response_format"] = {"type": "json_object"}
        if self.resolved.name == "libtv":
            from photoagent.sub_agents.hosted_image_editors import relay_post

            result = relay_post(
                self.resolved.base_url, "chat/completions", self.resolved.api_key,
                self.timeout, json=kwargs,
            )
            usage = result.get("usage") or {}
            self._last_usage = (
                int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
            )
            return (result["choices"][0]["message"]["content"] or "").strip()
        resp = self._get_client().chat.completions.create(**kwargs)
        self._note_usage(resp)
        text = (resp.choices[0].message.content or "").strip()
        if not text and getattr(resp.choices[0], "finish_reason", None) == "length":
            # Reasoning models can spend the whole budget on hidden thinking; retry once
            # with a larger budget instead of returning an empty answer.
            budget_key = (
                "max_completion_tokens" if "max_completion_tokens" in kwargs else "max_tokens"
            )
            kwargs[budget_key] = max(int(kwargs[budget_key]) * 4, 4096)
            resp = self._get_client().chat.completions.create(**kwargs)
            self._note_usage(resp)
            text = (resp.choices[0].message.content or "").strip()
        if not text:
            logger.warning("%s returned an empty reply (finish_reason=%s)", self.describe(),
                           getattr(resp.choices[0], "finish_reason", None))
        return text

    def _chat_anthropic(self, prompt, b64s, system, max_tokens, temperature, json_mode) -> str:
        content: List[Dict[str, Any]] = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b}}
            for b in b64s
        ]
        if json_mode:
            prompt = prompt + "\n\nRespond with a single valid JSON object and nothing else."
        content.append({"type": "text", "text": prompt})
        # Current Claude models always think and reject sampling params (temperature);
        # give them headroom so thinking does not truncate the visible answer.
        kwargs: Dict[str, Any] = {
            "model": self.resolved.model,
            "max_tokens": max(int(max_tokens), 16000),
            "messages": [{"role": "user", "content": content}],
        }
        if system:
            kwargs["system"] = system
        resp = self._get_client().messages.create(**kwargs)
        self._note_usage(resp)
        if getattr(resp, "stop_reason", None) == "refusal":
            raise RuntimeError(f"{self.describe()} declined the request (stop_reason=refusal)")
        return "".join(
            getattr(block, "text", "")
            for block in resp.content
            if getattr(block, "type", "") == "text"
        ).strip()


def provider_status() -> List[Dict[str, Any]]:
    """For ``photoagent doctor``: which providers are usable right now."""
    rows = []
    for name, spec in PROVIDERS.items():
        if name == "openai_compat":
            continue
        rows.append({
            "provider": name,
            "env": spec.key_envs[0] if spec.key_envs else (spec.base_url_env or "-"),
            "configured": _configured(spec),
            "local": not spec.needs_key,
            "default_model": spec.default_model,
        })
    return rows


class _Msg:
    def __init__(self, content: str):
        self.content = content


class _Choice:
    def __init__(self, content: str):
        self.message = _Msg(content)


class _Resp:
    def __init__(self, content: str):
        self.choices = [_Choice(content)]


class _Completions:
    def __init__(self, client: "VLMClient"):
        self._client = client

    def create(self, *, messages, max_tokens=None, max_completion_tokens=None,
               temperature=0.2, response_format=None, **_ignored):
        system = None
        texts: List[str] = []
        for m in messages:
            content = m.get("content")
            if m.get("role") == "system":
                system = content if isinstance(content, str) else str(content)
            elif isinstance(content, str):
                texts.append(content)
            else:
                texts.extend(
                    c.get("text", "") for c in content or [] if c.get("type") == "text"
                )
        out = self._client.chat(
            "\n\n".join(texts), (), system=system,
            max_tokens=int(max_completion_tokens or max_tokens or 1024),
            temperature=temperature,
            json_mode=bool(response_format),
        )
        return _Resp(out)


class _Chat:
    def __init__(self, client: "VLMClient"):
        self.completions = _Completions(client)


class OpenAIStyleTextClient:
    """Adapter exposing ``client.chat.completions.create(...)`` (text-only) on top of
    :class:`VLMClient`, so legacy call sites work with every provider."""

    def __init__(self, client: VLMClient):
        self.client = client
        self.chat = _Chat(client)
