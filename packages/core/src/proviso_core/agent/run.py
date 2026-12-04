"""End-to-end case runner, auditable run record and atomic JSON writer.

:func:`run_case` executes the compiled LangGraph workflow under a bound
``run_id`` (for per-run usage aggregation and structured log correlation) and
a Langfuse :func:`trace_run` scope. Limit exceptions (``GraphRecursionError``,
``TimeoutError`` and LangGraph's ``NodeTimeoutError``) produce an
``"incomplete"`` record preserving partial state and adding a ``limit:*`` flag;
all other unexpected failures produce a ``"failed"`` record carrying only the
exception type name so document text can never leak through error messages.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, Literal, cast
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError, NodeTimeoutError

from proviso_core.agent.config import PROMPTS, model_specs
from proviso_core.agent.deps import AgentContext
from proviso_core.agent.graph import build_graph
from proviso_core.agent.prompts import load_prompt
from proviso_core.agent.state import (
    CaseFacts,
    CaseMode,
    CaseSnapshot,
    CaseState,
    EvidenceItem,
    EvidenceSource,
    GoverningWording,
    Grade,
    Issue,
    IssueOutcome,
)
from proviso_core.logs import log_context
from proviso_core.tracing import run_config, trace_run
from proviso_core.usage import UsageSummary, bind_run_id, summarize_usage

logger = logging.getLogger(__name__)

RunStatus = Literal["complete", "incomplete", "failed"]

RUN_RECORD_SCHEMA_VERSION: Final = 1
USAGE_LOG_FILENAME: Final = "usage.jsonl"
FLAG_LIMIT_RECURSION: Final = "limit:recursion"
FLAG_LIMIT_TIMEOUT: Final = "limit:timeout"
FLAG_LIMIT_DEADLINE: Final = "limit:deadline"
_MS_PER_SECOND: Final = 1_000.0


@dataclass(frozen=True, slots=True)
class PromptRecord:
    """Version and content hash of one prompt used by a run."""

    version: int
    sha256: str


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """Auditable evidence metadata stored in a :class:`RunRecord` without chunk text.

    Attributes:
        issue_id: Disputed issue identifier.
        source: ``"policy"`` or ``"case"``.
        chunk_id: Pinecone record ID.
        attempt: 1-based retrieval attempt number.
        rank: 1-based pooled rank within the attempt.
        grade: Relevance grade assigned by the grader.
        clause_id: Policy clause ID for policy chunks, else ``None``.
        doc_id: Case document ID for case chunks, else ``None``.
        pages: Formatted page span (e.g. ``"3"`` or ``"3-4"``), or ``None``.
    """

    issue_id: str
    source: EvidenceSource
    chunk_id: str
    attempt: int
    rank: int
    grade: Grade
    clause_id: str | None
    doc_id: str | None
    pages: str | None


def _format_pages(page_start: int | None, page_end: int | None) -> str | None:
    """Format an optional inclusive page span as ``'N'`` or ``'N-M'``."""
    if page_start is not None and page_end is not None:
        return f"{page_start}" if page_start == page_end else f"{page_start}-{page_end}"
    if page_start is not None:
        return str(page_start)
    if page_end is not None:
        return str(page_end)
    return None


def _to_evidence_record(item: EvidenceItem) -> EvidenceRecord:
    """Strip chunk text from an :class:`EvidenceItem` for safe persistence."""
    return EvidenceRecord(
        issue_id=item.issue_id,
        source=item.source,
        chunk_id=item.chunk_id,
        attempt=item.attempt,
        rank=item.rank,
        grade=item.grade,
        clause_id=item.clause_id,
        doc_id=item.doc_id,
        pages=_format_pages(item.page_start, item.page_end),
    )


def _to_json_value(value: object) -> Any:
    """Convert dataclasses, tuples, mappings and ISO dates into JSON primitives."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, datetime | date):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _to_json_value(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {str(k): _to_json_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_to_json_value(item) for item in value]
    raise TypeError(f"Unsupported value in RunRecord: {type(value).__name__}")


@dataclass(frozen=True, slots=True, kw_only=True)
class RunRecord:
    """Complete auditable summary of one agent run over one case.

    Carries no raw chunk text: ``evidence`` stores metadata-only
    :class:`EvidenceRecord` entries and ``case_chunks`` are omitted.
    """

    schema_version: int = RUN_RECORD_SCHEMA_VERSION
    run_id: str
    case_id: str
    status: RunStatus
    started_at: str
    finished_at: str
    latency_ms: float
    case_mode: CaseMode | None
    forced_search: bool
    case_tokens: int | None
    snapshot: CaseSnapshot | None
    facts: CaseFacts | None
    wordings: tuple[GoverningWording, ...]
    complaint_type: str | None
    issues: tuple[Issue, ...]
    outcomes: tuple[IssueOutcome, ...]
    evidence: tuple[EvidenceRecord, ...]
    flags: tuple[str, ...]
    models: Mapping[str, str]
    prompts: Mapping[str, PromptRecord]
    trace_id: str | None
    usage: UsageSummary
    error: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize the run record into a plain JSON-compatible dictionary.

        Dates are encoded as ISO-8601 strings, nested dataclasses as dicts, and
        tuples as lists.

        Returns:
            Dictionary ready for ``json.dumps``.
        """
        return cast(dict[str, Any], _to_json_value(self))


def _load_prompt_records() -> dict[str, PromptRecord]:
    """Load version and SHA-256 metadata for every configured agent prompt."""
    records: dict[str, PromptRecord] = {}
    for name, ref in PROMPTS.items():
        loaded = load_prompt(ref)
        records[name] = PromptRecord(version=loaded.version, sha256=loaded.sha256)
    return records


async def run_case(
    case_id: str,
    *,
    context_factory: Callable[[float], AgentContext],
    run_id: str | None = None,
    forced_search: bool = False,
    on_update: Callable[[str, Mapping[str, object]], None] | None = None,
) -> RunRecord:
    """Execute the agent workflow for ``case_id`` and return an auditable record.

    Calls ``context_factory(started_mono)`` once with the run's monotonic start
    timestamp (``time.monotonic()``). Production factories pass
    ``clock=time.monotonic`` and ``deadline=started_mono + settings.agent_deadline_s``;
    test factories with an injectable fake clock compute ``deadline`` from that
    clock.

    Streams the compiled graph using ``stream_mode=["updates", "values"]`` so
    progress callbacks fire after every node update while LangGraph's own
    channel reducers (including ``Overwrite`` in ``merge_evidence``) maintain
    the accumulated state snapshot even if a limit exception interrupts the run.

    Args:
        case_id: Identifier of the case to investigate.
        context_factory: Factory taking the monotonic run start timestamp and
            returning the run's :class:`AgentContext`.
        run_id: Optional explicit run ID; defaults to a fresh ``uuid4().hex``.
        forced_search: Whether search mode was forced by an overridden token cap.
        on_update: Optional callback invoked with ``(node_name, update)`` for
            each streamed node update.

    Returns:
        Frozen :class:`RunRecord` describing the completed, incomplete or failed
        run, including per-run usage totals from ``<cache_dir>/usage.jsonl``.
    """
    resolved_run_id = run_id if run_id is not None else uuid4().hex
    started_at = datetime.now(UTC)
    started_mono = time.monotonic()

    with (
        bind_run_id(resolved_run_id),
        log_context(run_id=resolved_run_id, case_id=case_id),
    ):
        context = context_factory(started_mono)
        settings = context.settings
        clock_start = context.clock()
        models = {role: spec.model for role, spec in model_specs(settings).items()}
        prompts = _load_prompt_records()
        tags = [settings.env, "forced-search"] if forced_search else [settings.env]
        graph = build_graph()

        initial_state: CaseState = {"run_id": resolved_run_id, "case_id": case_id}
        state: CaseState = cast(CaseState, dict(initial_state))
        status: RunStatus = "complete"
        extra_flags: list[str] = []
        error_type: str | None = None
        trace_id: str | None = None

        with trace_run(
            run_id=resolved_run_id,
            case_id=case_id,
            models=models,
            tags=tags,
        ) as trace:
            trace_id = trace.trace_id
            config = cast(
                RunnableConfig,
                run_config(trace, recursion_limit=settings.agent_recursion_limit),
            )
            try:
                async for mode, chunk in graph.astream(
                    initial_state,
                    config=config,
                    context=context,
                    stream_mode=["updates", "values"],
                ):
                    if mode == "values" and isinstance(chunk, Mapping):
                        state = cast(CaseState, dict(chunk))
                    elif mode == "updates" and isinstance(chunk, Mapping):
                        for node_name, update in chunk.items():
                            if on_update is not None:
                                payload: Mapping[str, object] = (
                                    update if isinstance(update, Mapping) else {}
                                )
                                on_update(str(node_name), payload)
            except GraphRecursionError:
                status = "incomplete"
                extra_flags.append(FLAG_LIMIT_RECURSION)
                logger.warning(
                    "agent run hit recursion limit",
                    extra={
                        "run_id": resolved_run_id,
                        "case_id": case_id,
                        "recursion_limit": settings.agent_recursion_limit,
                    },
                )
            except (TimeoutError, NodeTimeoutError) as exc:
                status = "incomplete"
                extra_flags.append(FLAG_LIMIT_TIMEOUT)
                logger.warning(
                    "agent run timed out",
                    extra={
                        "run_id": resolved_run_id,
                        "case_id": case_id,
                        "error_type": type(exc).__name__,
                    },
                )
            # Top-level run boundary: convert any unexpected failure into a
            # failed RunRecord without logging str(exc), which may hold doc text.
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                error_type = type(exc).__name__
                logger.error(
                    "agent run failed",
                    extra={
                        "run_id": resolved_run_id,
                        "case_id": case_id,
                        "error_type": error_type,
                    },
                )

        finished_at = datetime.now(UTC)
        latency_ms = round(
            max(0.0, (context.clock() - clock_start) * _MS_PER_SECOND),
            2,
        )
        usage = await asyncio.to_thread(
            summarize_usage,
            settings.cache_dir / USAGE_LOG_FILENAME,
            resolved_run_id,
        )

    facts = state.get("facts")
    wordings: tuple[GoverningWording, ...] = (
        facts.policy.wordings if facts is not None else ()
    )
    issues = tuple(state.get("issues", ()))
    outcomes = tuple(state.get("outcomes", ()))
    evidence = tuple(_to_evidence_record(item) for item in state.get("evidence", ()))

    flags: set[str] = set(state.get("flags", ()))
    flags.update(extra_flags)
    if any(outcome.status == "deadline" for outcome in outcomes):
        flags.add(FLAG_LIMIT_DEADLINE)
        if status == "complete":
            status = "incomplete"

    return RunRecord(
        schema_version=RUN_RECORD_SCHEMA_VERSION,
        run_id=resolved_run_id,
        case_id=case_id,
        status=status,
        started_at=started_at.isoformat(),
        finished_at=finished_at.isoformat(),
        latency_ms=latency_ms,
        case_mode=state.get("case_mode"),
        forced_search=forced_search,
        case_tokens=state.get("case_tokens"),
        snapshot=state.get("snapshot"),
        facts=facts,
        wordings=wordings,
        complaint_type=state.get("complaint_type"),
        issues=issues,
        outcomes=outcomes,
        evidence=evidence,
        flags=tuple(sorted(flags)),
        models=models,
        prompts=prompts,
        trace_id=trace_id,
        usage=usage,
        error=error_type,
    )


def write_record(record: RunRecord, out_dir: Path) -> Path:
    """Atomically write ``record`` as indented UTF-8 JSON under ``out_dir``.

    Writes ``<out_dir>/<case_id>-<run_id>.json`` via a sibling temporary file
    and ``os.replace`` so readers never observe a partial file.

    Args:
        record: Run record to persist.
        out_dir: Destination directory (created if missing).

    Returns:
        Path to the written JSON file.

    Raises:
        ValueError: If ``record.case_id`` or ``record.run_id`` would escape
            ``out_dir``.
        OSError: If writing or replacing the file fails.
    """
    filename = f"{record.case_id}-{record.run_id}.json"
    if Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError(f"invalid record filename {filename!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    payload = json.dumps(record.to_json_dict(), indent=2, ensure_ascii=False) + "\n"

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_dir,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(payload)
        os.replace(tmp_path, path)
    except OSError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    return path
