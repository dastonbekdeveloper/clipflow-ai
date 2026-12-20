"""Reusable FastAPI dependencies including optional X-API-Key webhook authentication."""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, status

from app.config import get_settings


def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce ``X-API-Key`` header when ``WEBHOOK_API_KEY`` is configured.

    When ``WEBHOOK_API_KEY`` is empty, authentication is disabled for effortless local/demo use.
    """
    expected = get_settings().WEBHOOK_API_KEY.strip()
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )
