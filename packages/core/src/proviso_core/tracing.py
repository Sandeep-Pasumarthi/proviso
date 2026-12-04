"""Langfuse Cloud tracing setup for agent runs.

Every agent run can be traced with one LangChain :class:`CallbackHandler` and
propagated trace attributes (``run_id``, ``case_id`` as ``session_id``, model
IDs per role, and tags). Tracing is completely disabled — no client is
constructed and no network calls occur — unless both ``LANGFUSE_PUBLIC_KEY``
and ``LANGFUSE_SECRET_KEY`` are set in the environment.

Targets ``langfuse`` 5.3.0 (OpenTelemetry-backed SDK reading
``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY``, ``LANGFUSE_BASE_URL``, and
``LANGFUSE_TRACING_ENVIRONMENT``).
"""

import json
import logging
import os
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler

logger = logging.getLogger(__name__)

LANGFUSE_PUBLIC_KEY_ENV: Final = "LANGFUSE_PUBLIC_KEY"
LANGFUSE_SECRET_KEY_ENV: Final = "LANGFUSE_SECRET_KEY"
TRACE_RUN_NAME: Final = "case-run"
# Langfuse drops propagated metadata entries whose serialized value exceeds 200 chars.
MAX_METADATA_VALUE_CHARS: Final = 200

_lock = threading.Lock()
_client: Langfuse | None = None
_disabled_logged = False


@dataclass(frozen=True, slots=True)
class RunTrace:
    """Tracing handles for one agent run.

    Attributes:
        callbacks: LangChain callback handlers to attach to the run (empty when
            tracing is disabled).
        trace_id: Deterministic 32-hex Langfuse trace ID derived from
            ``run_id``, or ``None`` when tracing is disabled or unavailable.
    """

    callbacks: list[BaseCallbackHandler]
    trace_id: str | None


def tracing_configured() -> bool:
    """Return whether both Langfuse API key environment variables are non-empty.

    Returns:
        ``True`` when both ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY``
        are present and contain non-whitespace characters.
    """
    public_key = os.environ.get(LANGFUSE_PUBLIC_KEY_ENV, "").strip()
    secret_key = os.environ.get(LANGFUSE_SECRET_KEY_ENV, "").strip()
    return bool(public_key and secret_key)


def init_tracing() -> bool:
    """Initialise the module-level Langfuse client once when keys are present.

    Idempotent: subsequent calls reuse the existing client. When keys are
    absent, logs once at INFO that tracing is off and returns ``False`` without
    constructing a client. API keys are never logged.

    Returns:
        ``True`` if tracing is active, ``False`` otherwise.
    """
    global _client, _disabled_logged
    with _lock:
        if _client is not None:
            return True
        if not tracing_configured():
            if not _disabled_logged:
                logger.info(
                    "tracing disabled: %s and %s are not both configured",
                    LANGFUSE_PUBLIC_KEY_ENV,
                    LANGFUSE_SECRET_KEY_ENV,
                )
                _disabled_logged = True
            return False
        _client = Langfuse()
        logger.info("tracing enabled")
        return True


def _truncate_metadata_value(
    value: str, *, max_chars: int = MAX_METADATA_VALUE_CHARS
) -> str:
    """Truncate a metadata string so its JSON-encoded form fits within ``max_chars``.

    Langfuse 5.x JSON-encodes propagated metadata strings (adding surrounding
    quotes and escape sequences) before enforcing the 200-character limit and
    dropping overlong entries.
    """
    if len(json.dumps(value, ensure_ascii=False)) <= max_chars:
        return value
    # Encoded string always includes two surrounding quotes.
    hi = min(len(value), max(0, max_chars - 2))
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(json.dumps(value[:mid], ensure_ascii=False)) <= max_chars:
            lo = mid
        else:
            hi = mid - 1
    return value[:lo]


@contextmanager
def trace_run(
    *,
    run_id: str,
    case_id: str,
    models: Mapping[str, str],
    tags: Sequence[str] = (),
) -> Iterator[RunTrace]:
    """Scope one agent run's Langfuse callback and propagated trace attributes.

    When tracing is disabled, yields ``RunTrace(callbacks=[], trace_id=None)``
    without creating a client or mutating OpenTelemetry context. When enabled,
    creates one new :class:`CallbackHandler` inside
    :func:`langfuse.propagate_attributes` with ``trace_name="case-run"``,
    ``session_id=case_id``, sorted ``tags``, and truncated metadata carrying
    ``run_id``, ``case_id`` and ``model_<role>`` entries.

    Args:
        run_id: Unique identifier for the run.
        case_id: Case identifier (attached as ``session_id`` and metadata).
        models: Mapping of role name to model identifier.
        tags: Optional sequence of tags to attach to the trace.

    Yields:
        A :class:`RunTrace` for passing to :func:`run_config`.
    """
    if not init_tracing():
        yield RunTrace(callbacks=[], trace_id=None)
        return

    with _lock:
        client = _client
    if client is None:
        yield RunTrace(callbacks=[], trace_id=None)
        return

    create_trace_id = getattr(client, "create_trace_id", None)
    trace_id: str | None = (
        str(create_trace_id(seed=run_id)) if callable(create_trace_id) else None
    )

    raw_metadata: dict[str, str] = {
        "run_id": run_id,
        "case_id": case_id,
        **{f"model_{role}": model_id for role, model_id in models.items()},
    }
    metadata = {
        key: _truncate_metadata_value(value) for key, value in raw_metadata.items()
    }

    with propagate_attributes(
        trace_name=TRACE_RUN_NAME,
        session_id=case_id,
        tags=sorted(tags),
        metadata=metadata,
    ):
        handler: BaseCallbackHandler = (
            CallbackHandler(trace_context={"trace_id": trace_id})
            if trace_id is not None
            else CallbackHandler()
        )
        yield RunTrace(callbacks=[handler], trace_id=trace_id)


def run_config(trace: RunTrace, *, recursion_limit: int) -> dict[str, object]:
    """Build the LangGraph config dict for an agent run.

    Args:
        trace: :class:`RunTrace` produced by :func:`trace_run`.
        recursion_limit: Positive integer cap on graph super-steps.

    Returns:
        Dict with ``callbacks``, ``recursion_limit`` and ``run_name``.

    Raises:
        ValueError: If ``recursion_limit`` is not a positive integer.
    """
    if isinstance(recursion_limit, bool) or recursion_limit < 1:
        raise ValueError(
            f"recursion_limit must be a positive integer, got {recursion_limit!r}"
        )
    return {
        "callbacks": list(trace.callbacks),
        "recursion_limit": recursion_limit,
        "run_name": TRACE_RUN_NAME,
    }


def shutdown_tracing() -> None:
    """Flush pending spans and shut down the module-level Langfuse client.

    Safe to call when tracing is disabled or called multiple times.
    """
    global _client
    with _lock:
        client = _client
        _client = None
    if client is None:
        return
    try:
        client.flush()
    finally:
        client.shutdown()
