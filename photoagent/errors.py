"""Turn common setup errors into one actionable sentence for the CLI / HTTP API."""

from __future__ import annotations

from asyncio import QueueFull
from queue import Full
from typing import Optional


def describe_user_error(exc: BaseException) -> Optional[str]:
    """Return a short fix-it message for known setup errors, else ``None``."""
    name = type(exc).__name__
    text = str(exc)
    if name in ("ProviderNotConfiguredError", "WeightsNotReadyError"):
        return text
    if name == "AuthenticationError":
        return "the API rejected the key. Check the key in .env / your environment."
    if name == "PermissionDeniedError":
        return "the API key has no access to this model."
    if name == "NotFoundError":
        return (
            "model or endpoint not found. Check the model name "
            "(PHOTOAGENT_VLM_MODEL / config) and the base URL."
        )
    if name == "InternalServerError":
        return (
            "the provider returned a server error. Check that the configured vision model "
            "is available to this account, or retry later."
        )
    if name == "APITimeoutError":
        return "the provider timed out. Check connectivity or try a faster model."
    if name == "RateLimitError":
        return "the provider rate-limited the request. Check quota or retry later."
    if name == "APIConnectionError":
        return "cannot reach the API endpoint. Check the network / base URL."
    if isinstance(exc, FileNotFoundError):
        return text
    if isinstance(exc, ImportError) and ("pip install" in text):
        return text
    return None


_FATAL_NAMES = (
    "ProviderNotConfiguredError", "WeightsNotReadyError", "AuthenticationError",
    "PermissionDeniedError", "NotFoundError",
)


def is_fatal_setup_error(exc: BaseException) -> bool:
    """Errors that retrying or skipping a candidate cannot fix (bad key, unknown model...)."""
    return type(exc).__name__ in _FATAL_NAMES


class InvalidRequest(ValueError):
    """Invalid client options or image."""


class UploadTooLarge(InvalidRequest):
    """The streamed upload exceeded its byte limit."""


class ServerBusy(Exception):
    """No pending request slots available."""


def http_error(exc: Exception) -> tuple[int, str]:
    """Only return static public details, including for configuration and provider errors."""
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(exc, UploadTooLarge):
        return 413, "Upload too large."
    if isinstance(exc, (ServerBusy, Full, QueueFull)):
        return 429, "Server busy. Try again later."
    if name == "RateLimitError" or status == 429:
        return 429, "Provider rate limit reached."
    if isinstance(exc, TimeoutError) or name in (
        "APITimeoutError", "Timeout", "ReadTimeout", "ConnectTimeout"
    ) or status in (408, 504):
        return 504, "Provider timed out."
    if name in (
        "APIConnectionError", "InternalServerError", "APIStatusError", "AuthenticationError",
        "PermissionDeniedError", "NotFoundError",
    ) or isinstance(status, int) and 400 <= status < 600:
        return 502, "Provider request failed."
    if isinstance(exc, InvalidRequest):
        return 400, "Invalid edit options or image."
    return 500, "Edit failed. Check server setup."
