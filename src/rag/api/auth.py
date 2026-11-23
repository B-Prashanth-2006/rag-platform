"""API Key authentication dependency."""

from __future__ import annotations

import hmac

from fastapi import Header, Request

from rag.api.errors import AuthenticationError
from rag.config import Settings, get_settings


def verify_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    """Validate X-API-Key header against configured keys using constant-time comparison."""
    if not x_api_key:
        raise AuthenticationError("Missing X-API-Key header.")

    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    valid_keys = settings.api_keys

    is_valid = False
    req_bytes = x_api_key.encode("utf-8")
    for key in valid_keys:
        key_bytes = key.encode("utf-8")
        if hmac.compare_digest(req_bytes, key_bytes):
            is_valid = True
            break

    if not is_valid:
        raise AuthenticationError("Invalid API key.")

    return x_api_key
