"""Shared-secret API key dependency for document routes."""

import hmac
import logging
from typing import Annotated, Final

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader

from proviso_core.config import Settings, get_settings

API_KEY_HEADER: Final = "X-Proviso-Key"
_LOCAL_ENV: Final = "local"

_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)
_log = logging.getLogger(__name__)
_warned_unconfigured_local = False


async def require_api_key(
    api_key: Annotated[str | None, Depends(_api_key_header)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Verify the shared secret in ``X-Proviso-Key`` on document routes.

    Fails closed (503) when no key is configured outside the local environment.
    In ``local`` env without a configured key, allows requests and logs a
    warning once per process.

    Args:
        api_key: Key extracted from the ``X-Proviso-Key`` request header.
        settings: Application settings.

    Raises:
        HTTPException: 503 if no key is configured outside ``local``; 401 if
            the header is missing or does not match the configured key.
    """
    configured = (
        settings.upload_api_key.get_secret_value()
        if settings.upload_api_key is not None
        else ""
    )
    if not configured:
        if settings.env != _LOCAL_ENV:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="upload API key is not configured",
            )
        global _warned_unconfigured_local
        if not _warned_unconfigured_local:
            _log.warning(
                "upload API key is not configured; allowing unauthenticated "
                "document requests in local env"
            )
            _warned_unconfigured_local = True
        return

    if api_key is None or not hmac.compare_digest(
        api_key.encode("utf-8"), configured.encode("utf-8")
    ):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
        )
