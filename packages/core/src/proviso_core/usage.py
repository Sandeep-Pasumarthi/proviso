"""Run-scoped usage correlation and JSONL usage summarization.

Model and rerank usage writers append one JSON object per real provider call to
``<cache_dir>/usage.jsonl``. Binding the active ``run_id`` with :func:`bind_run_id`
tags every call made during an agent run (including calls inside ``asyncio.to_thread``
workers and parallel LangGraph branches), so :func:`summarize_usage` can compute
per-run token and spend totals.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

current_run_id: ContextVar[str | None] = ContextVar("proviso_run_id", default=None)
"""Active agent ``run_id`` propagated across async tasks and ``asyncio.to_thread``."""


@dataclass(frozen=True, slots=True)
class UsageSummary:
    """Aggregated provider calls, token counts and spend for one agent run.

    Attributes:
        llm_calls: Number of LLM usage records attributed to the run.
        rerank_calls: Number of rerank usage records attributed to the run.
        input_tokens: Total LLM input tokens recorded across the run.
        output_tokens: Total LLM output tokens recorded across the run.
        cache_read_tokens: Total cached prompt tokens read across the run.
        reasoning_tokens: Total reasoning tokens recorded across the run.
        cost_usd: Sum of known USD costs across LLM and rerank calls, or ``None``
            when no call in the run reported a cost.
        unknown_cost_calls: Count of LLM and rerank calls whose ``cost`` was
            absent or ``None``.
        malformed_lines: Count of non-empty lines skipped because they were not
            valid JSON objects or carried an unrecognised/invalid payload.
    """

    llm_calls: int = 0
    rerank_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float | None = None
    unknown_cost_calls: int = 0
    malformed_lines: int = 0


@contextmanager
def bind_run_id(run_id: str | None) -> Iterator[None]:
    """Bind ``run_id`` to :data:`current_run_id` for the duration of a ``with`` block.

    Args:
        run_id: Run identifier to tag onto usage lines written inside the block,
            or ``None`` to clear any inherited binding.

    Yields:
        Control to the ``with`` block; restores the previous value on exit.
    """
    token = current_run_id.set(run_id)
    try:
        yield
    finally:
        current_run_id.reset(token)


def _optional_int(value: object) -> tuple[bool, int]:
    """Validate an optional integer field (rejecting booleans)."""
    if value is None:
        return True, 0
    if isinstance(value, int) and not isinstance(value, bool):
        return True, value
    return False, 0


def _optional_float(value: object) -> tuple[bool, float | None]:
    """Validate an optional numeric cost field (rejecting booleans)."""
    if value is None:
        return True, None
    if isinstance(value, int | float) and not isinstance(value, bool):
        return True, float(value)
    return False, None


def summarize_usage(path: Path, run_id: str) -> UsageSummary:
    """Summarize all usage records in ``path`` tagged with ``run_id``.

    Tolerates a missing usage file (returning zeroed totals) and skips malformed
    JSONL lines while counting them in :attr:`UsageSummary.malformed_lines`.

    Args:
        path: Path to the JSONL usage log (typically ``<cache_dir>/usage.jsonl``).
        run_id: Run identifier to filter records by.

    Returns:
        Aggregated :class:`UsageSummary` for ``run_id``.
    """
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return UsageSummary()

    llm_calls = 0
    rerank_calls = 0
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    reasoning_tokens = 0
    known_cost = 0.0
    has_known_cost = False
    unknown_cost_calls = 0
    malformed_lines = 0

    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            malformed_lines += 1
            continue
        if not isinstance(parsed, dict):
            malformed_lines += 1
            continue

        if parsed.get("run_id") != run_id:
            continue

        kind = parsed.get("kind")
        cost_ok, cost_val = _optional_float(parsed.get("cost"))
        if not cost_ok:
            malformed_lines += 1
            continue

        if kind == "llm":
            in_ok, in_tok = _optional_int(parsed.get("input_tokens"))
            out_ok, out_tok = _optional_int(parsed.get("output_tokens"))
            cache_ok, cache_tok = _optional_int(parsed.get("cache_read"))
            reason_ok, reason_tok = _optional_int(parsed.get("reasoning_tokens"))
            if not (in_ok and out_ok and cache_ok and reason_ok):
                malformed_lines += 1
                continue
            llm_calls += 1
            input_tokens += in_tok
            output_tokens += out_tok
            cache_read_tokens += cache_tok
            reasoning_tokens += reason_tok
        elif kind == "rerank":
            rerank_calls += 1
        else:
            malformed_lines += 1
            continue

        if cost_val is not None:
            known_cost += cost_val
            has_known_cost = True
        else:
            unknown_cost_calls += 1

    if malformed_lines:
        logger.warning(
            "skipped malformed lines while summarizing usage",
            extra={"run_id": run_id, "malformed_lines": malformed_lines},
        )

    return UsageSummary(
        llm_calls=llm_calls,
        rerank_calls=rerank_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        reasoning_tokens=reasoning_tokens,
        cost_usd=known_cost if has_known_cost else None,
        unknown_cost_calls=unknown_cost_calls,
        malformed_lines=malformed_lines,
    )
