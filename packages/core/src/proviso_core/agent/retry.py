"""LangGraph node retry policy for the claims-dispute agent.

LangGraph's default retry predicate retries any exception not on a small stdlib blacklist,
which would retry non-transient OpenRouter 400/401/403 responses. ``should_retry`` is an
explicit allowlist so retries happen in one layer only and only for transient failures.
"""

from __future__ import annotations

from typing import Final

import httpx
from langgraph.errors import NodeTimeoutError
from langgraph.types import RetryPolicy
from openrouter.errors import NoResponseError, OpenRouterError

# 524: edge network timeout; 529: provider overloaded (both mapped by the OpenRouter SDK).
RETRYABLE_STATUS: Final = frozenset({408, 429, 500, 502, 503, 504, 524, 529})

NODE_RETRY_MAX_ATTEMPTS: Final = 3
NODE_RETRY_INITIAL_INTERVAL_S: Final = 1.0
NODE_RETRY_BACKOFF_FACTOR: Final = 2.0
NODE_RETRY_MAX_INTERVAL_S: Final = 20.0

_RETRYABLE_ERRORS: Final[tuple[type[BaseException], ...]] = (
    httpx.TimeoutException,
    httpx.NetworkError,
    NoResponseError,
    NodeTimeoutError,
    TimeoutError,
    ConnectionError,
)


def should_retry(exc: BaseException) -> bool:
    """Return whether a LangGraph node should retry after raising ``exc``.

    Retries only transient HTTP statuses (``RETRYABLE_STATUS``), transport timeouts and
    network failures, and LangGraph node timeouts. Fails closed on ``StructuredOutputError``,
    ``pydantic.ValidationError``, ``ValueError``, non-retryable 4xx responses and all other
    exceptions.

    Args:
        exc: Exception raised by a graph node.

    Returns:
        ``True`` if the failure is transient and safe to retry; ``False`` otherwise.
    """
    if isinstance(exc, OpenRouterError):
        return exc.status_code in RETRYABLE_STATUS
    return isinstance(exc, _RETRYABLE_ERRORS)


NODE_RETRY: Final = RetryPolicy(
    max_attempts=NODE_RETRY_MAX_ATTEMPTS,
    initial_interval=NODE_RETRY_INITIAL_INTERVAL_S,
    backoff_factor=NODE_RETRY_BACKOFF_FACTOR,
    max_interval=NODE_RETRY_MAX_INTERVAL_S,
    jitter=True,
    retry_on=should_retry,
)
