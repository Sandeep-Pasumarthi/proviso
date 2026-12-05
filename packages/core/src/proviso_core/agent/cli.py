"""Handler-facing CLI for running the claims-dispute agent (``proviso run``).

Loads ``.env`` variables, configures masked structured logging, enforces the
eval split guard (refusing ``test`` split cases unless ``--allow-test`` is
passed), streams per-node progress, writes an auditable JSON run record and
prints a plain-text summary report. Chunk text is never printed, and printed
quoted values or notes are truncated to 120 characters with an ellipsis.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

from proviso_core.agent.deps import AgentContext
from proviso_core.agent.facts import DocumentPolicyLookup
from proviso_core.agent.llm import OpenRouterModelFactory
from proviso_core.agent.run import EvidenceRecord, RunRecord, run_case, write_record
from proviso_core.agent.state import (
    CaseFacts,
    Issue,
    IssueOutcome,
    SourcedAmount,
    SourcedDate,
    SourcedText,
)
from proviso_core.config import Settings, get_settings
from proviso_core.logs import configure_logging, stop_logging
from proviso_core.rerank import Reranker
from proviso_core.tracing import shutdown_tracing
from proviso_core.vectorstore import get_client

EXIT_COMPLETE: Final = 0
EXIT_FAILED: Final = 1
EXIT_USAGE: Final = 2
EXIT_INCOMPLETE: Final = 3

CASE_ID_RE: Final = re.compile(r"^C\d{3}$")
DEFAULT_OUT_DIR: Final = Path(".cache/runs")
DEFAULT_SPLIT_FILE: Final = Path("evals/split.json")
MAX_QUOTE_CHARS: Final = 120
_ELLIPSIS: Final = "..."


def _build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``proviso`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="proviso",
        description="Run the Proviso claims-dispute investigation agent.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Run the agent end to end on one case and write a run record.",
    )
    run_parser.add_argument(
        "--case",
        required=True,
        dest="case_id",
        help="Case ID matching C001..C999.",
    )
    run_parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for run records (default: {DEFAULT_OUT_DIR}).",
    )
    run_parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Allow running a case belonging to the frozen test split.",
    )
    run_parser.add_argument(
        "--max-case-tokens",
        type=int,
        default=None,
        help=(
            "Override PROVISO_AGENT_MAX_CASE_TOKENS; values below the configured "
            "limit mark the run as forced_search=True."
        ),
    )
    run_parser.add_argument(
        "--split-file",
        type=Path,
        default=DEFAULT_SPLIT_FILE,
        help=f"Path to the dataset split file (default: {DEFAULT_SPLIT_FILE}).",
    )
    return parser


def _check_split_guard(
    case_id: str,
    split_file: Path,
    *,
    allow_test: bool,
) -> str | None:
    """Validate that ``case_id`` exists in ``split_file`` and is permitted to run.

    Args:
        case_id: Case identifier (already validated against :data:`CASE_ID_RE`).
        split_file: Path to ``evals/split.json`` (or a test override).
        allow_test: Whether ``split == "test"`` cases are explicitly allowed.

    Returns:
        An error message when the case must be refused, or ``None`` when allowed.
    """
    try:
        raw = split_file.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return f"Error: unable to read split file {split_file}"

    if not isinstance(data, dict):
        return f"Error: invalid split file format in {split_file}"

    cases = data.get("cases")
    if not isinstance(cases, dict):
        return f"Error: missing 'cases' mapping in {split_file}"

    entry = cases.get(case_id)
    if not isinstance(entry, dict):
        return f"Error: case {case_id} is not listed in {split_file}"

    split = entry.get("split")
    if split == "test" and not allow_test:
        return (
            f"Error: case {case_id} is in the 'test' split; pass --allow-test to run it"
        )
    return None


def _truncate_text(text: str, limit: int = MAX_QUOTE_CHARS) -> str:
    """Collapse whitespace and truncate ``text`` to at most ``limit`` characters."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    cutoff = max(0, limit - len(_ELLIPSIS))
    return cleaned[:cutoff].rstrip() + _ELLIPSIS


def _format_evidence_ref(item: EvidenceRecord) -> str:
    """Format the citation reference for an evidence item (clause ID or doc pX)."""
    if item.clause_id:
        return item.clause_id
    doc_label = item.doc_id or item.chunk_id
    if item.pages:
        return f"{doc_label} p{item.pages}"
    return doc_label


def _iter_fact_lines(facts: CaseFacts) -> list[str]:
    """Render verified fact entries as ``field: value [chunk]`` lines."""
    policy = facts.policy
    fields_in_order: list[
        tuple[str, SourcedText | SourcedDate | SourcedAmount | None]
    ] = [
        ("policy_number", policy.policy_number),
        ("holder", policy.holder),
        ("product", policy.product),
        ("policy_period_start", policy.policy_period_start),
        ("first_inception", policy.first_inception),
        ("event_date", facts.event_date),
        ("claim_date", facts.claim_date),
        ("decision_date", facts.decision_date),
        ("claimed_amount", facts.claimed_amount),
        ("settled_amount", facts.settled_amount),
        ("diagnosis", facts.diagnosis),
        ("decision_reason", facts.decision_reason),
    ]
    lines: list[str] = []
    for name, item in fields_in_order:
        if item is None:
            continue
        if isinstance(item, SourcedDate):
            formatted = item.value.isoformat()
        elif isinstance(item, SourcedAmount):
            formatted = str(item.value)
        else:
            formatted = _truncate_text(item.value)
        chunk_ref = item.source.chunk_id or item.source.system
        lines.append(f"  {name}: {formatted} [{chunk_ref}]")
    return lines


def format_progress(node_name: str, update: Mapping[str, object]) -> str:
    """Format one streamed LangGraph node update as a plain-text progress line.

    Args:
        node_name: Name of the graph node that emitted ``update``.
        update: Partial state update dict produced by the node.

    Returns:
        Single-line progress summary containing no chunk text.
    """
    outcomes = update.get("outcomes")
    if isinstance(outcomes, Sequence) and not isinstance(outcomes, str | bytes):
        labels = [
            f"{item.issue_id} ({item.status})"
            for item in outcomes
            if isinstance(item, IssueOutcome)
        ]
        if labels:
            return f"[{node_name}] {', '.join(labels)}"

    issues = update.get("issues")
    if isinstance(issues, Sequence) and not isinstance(issues, str | bytes):
        issue_ids = [item.issue_id for item in issues if isinstance(item, Issue)]
        return f"[{node_name}] planned: {', '.join(issue_ids) if issue_ids else 'none'}"

    case_mode = update.get("case_mode")
    if isinstance(case_mode, str):
        tokens = update.get("case_tokens")
        return f"[{node_name}] mode={case_mode} tokens={tokens}"

    return f"[{node_name}] done"


def format_report(record: RunRecord, record_path: Path) -> str:
    """Render a plain-text summary report for a completed, incomplete or failed run.

    Never prints chunk text and truncates quoted values or notes to
    :data:`MAX_QUOTE_CHARS` characters with an ellipsis.

    Args:
        record: Auditable :class:`RunRecord` returned by :func:`run_case`.
        record_path: Path where the JSON run record was written.

    Returns:
        Multi-line plain-text report without ANSI colour codes.
    """
    lines: list[str] = [
        f"Case: {record.case_id}  Run: {record.run_id}  Status: {record.status}",
    ]
    if record.error is not None:
        lines.append(f"Error: {record.error}")

    mode_label = record.case_mode or "unknown"
    if record.forced_search:
        mode_label = f"{mode_label} (forced search)"
    tokens_part = (
        f"  Tokens: {record.case_tokens}" if record.case_tokens is not None else ""
    )
    lines.append(
        f"Mode: {mode_label}{tokens_part}  Latency: {record.latency_ms:.0f} ms"
    )
    if record.complaint_type is not None:
        lines.append(f"Complaint type: {record.complaint_type}")

    lines.append("Facts:")
    if record.facts is not None:
        fact_lines = _iter_fact_lines(record.facts)
        if fact_lines:
            lines.extend(fact_lines)
        else:
            lines.append("  none")
        if record.facts.policy.missing:
            lines.append(f"  missing: {', '.join(record.facts.policy.missing)}")
        if record.facts.policy.conflicts:
            truncated_conflicts = [
                _truncate_text(c) for c in record.facts.policy.conflicts
            ]
            lines.append(f"  conflicts: {'; '.join(truncated_conflicts)}")
    else:
        lines.append("  none")

    lines.append("Wordings:")
    if record.wordings:
        for wording in record.wordings:
            lines.append(f"  {wording.product} {wording.version} ({wording.kind})")
    else:
        lines.append("  none")

    lines.append(f"Flags: {', '.join(record.flags) if record.flags else 'none'}")

    lines.append("Issues:")
    outcomes_by_id = {outcome.issue_id: outcome for outcome in record.outcomes}
    evidence_by_issue: dict[str, list[EvidenceRecord]] = {}
    for item in record.evidence:
        if item.grade in ("relevant", "partial"):
            evidence_by_issue.setdefault(item.issue_id, []).append(item)

    if not record.issues and not record.outcomes:
        lines.append("  none")
    else:
        seen_issue_ids: set[str] = set()
        for issue in record.issues:
            seen_issue_ids.add(issue.issue_id)
            lines.append(f"  {issue.issue_id}: {_truncate_text(issue.title)}")
            outcome = outcomes_by_id.get(issue.issue_id)
            if outcome is not None:
                note_part = (
                    f" note={_truncate_text(outcome.note)}"
                    if outcome.note is not None
                    else ""
                )
                lines.append(
                    f"    status={outcome.status} attempts={outcome.attempts} "
                    f"rewrites={outcome.rewrites} queries={len(outcome.queries)}"
                    f"{note_part}"
                )
            else:
                lines.append("    status=pending")
            for ev in evidence_by_issue.get(issue.issue_id, ()):
                lines.append(f"    {ev.grade} {ev.source} {_format_evidence_ref(ev)}")

        for outcome in record.outcomes:
            if outcome.issue_id in seen_issue_ids:
                continue
            lines.append(f"  {outcome.issue_id}:")
            note_part = (
                f" note={_truncate_text(outcome.note)}"
                if outcome.note is not None
                else ""
            )
            lines.append(
                f"    status={outcome.status} attempts={outcome.attempts} "
                f"rewrites={outcome.rewrites} queries={len(outcome.queries)}"
                f"{note_part}"
            )
            for ev in evidence_by_issue.get(outcome.issue_id, ()):
                lines.append(f"    {ev.grade} {ev.source} {_format_evidence_ref(ev)}")

    usage = record.usage
    lines.append(
        "Usage: "
        f"llm_calls={usage.llm_calls} "
        f"rerank_calls={usage.rerank_calls} "
        f"input_tokens={usage.input_tokens} "
        f"output_tokens={usage.output_tokens} "
        f"cache_read_tokens={usage.cache_read_tokens} "
        f"reasoning_tokens={usage.reasoning_tokens}"
    )
    if usage.cost_usd is not None:
        cost_line = f"Cost: ${usage.cost_usd:.4f}"
    else:
        cost_line = "Cost: unknown"
    if usage.unknown_cost_calls:
        cost_line = f"{cost_line} (unknown_cost_calls={usage.unknown_cost_calls})"
    lines.append(cost_line)
    lines.append(f"Trace ID: {record.trace_id or 'none'}")
    lines.append(f"Record: {record_path}")
    return "\n".join(lines)


def _exit_code_for_status(status: str) -> int:
    if status == "complete":
        return EXIT_COMPLETE
    if status == "incomplete":
        return EXIT_INCOMPLETE
    return EXIT_FAILED


def _build_runtime_context(
    settings: Settings,
    started_mono: float,
    reranker_holder: list[Reranker],
) -> AgentContext:
    """Construct production runtime dependencies for one CLI run."""
    index = get_client(settings).index(name=settings.pinecone_index)
    reranker = Reranker(settings)
    reranker_holder.append(reranker)
    models = OpenRouterModelFactory(settings)
    policy_lookup = DocumentPolicyLookup(settings.policies_dir)
    return AgentContext(
        settings=settings,
        index=index,
        reranker=reranker,
        models=models,
        policy_lookup=policy_lookup,
        clock=time.monotonic,
        deadline=started_mono + settings.agent_deadline_s,
    )


def _configure_utf8_streams() -> None:
    """Reconfigure standard streams to UTF-8 with replacement for Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``proviso`` CLI.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code: ``0`` complete, ``1`` failed, ``2`` usage or split
        guard error, ``3`` incomplete.
    """
    _configure_utf8_streams()
    parser = _build_parser()
    args = parser.parse_args(argv)

    case_id: str = args.case_id
    if not CASE_ID_RE.fullmatch(case_id):
        print(
            f"Error: invalid --case {case_id!r}; expected format C001..C999",
            file=sys.stderr,
        )
        return EXIT_USAGE

    max_case_tokens: int | None = args.max_case_tokens
    if max_case_tokens is not None and max_case_tokens <= 0:
        print(
            f"Error: --max-case-tokens must be a positive integer, got {max_case_tokens}",
            file=sys.stderr,
        )
        return EXIT_USAGE

    guard_error = _check_split_guard(
        case_id,
        args.split_file,
        allow_test=bool(args.allow_test),
    )
    if guard_error is not None:
        print(guard_error, file=sys.stderr)
        return EXIT_USAGE

    load_dotenv()
    base_settings = get_settings()
    forced_search = False
    if max_case_tokens is not None:
        forced_search = max_case_tokens < base_settings.agent_max_case_tokens
        settings = base_settings.model_copy(
            update={"agent_max_case_tokens": max_case_tokens}
        )
    else:
        settings = base_settings

    configure_logging(settings)

    reranker_holder: list[Reranker] = []

    def _context_factory(started_mono: float) -> AgentContext:
        return _build_runtime_context(settings, started_mono, reranker_holder)

    def _on_update(node_name: str, update: Mapping[str, object]) -> None:
        print(format_progress(node_name, update), flush=True)

    try:
        record = asyncio.run(
            run_case(
                case_id,
                context_factory=_context_factory,
                forced_search=forced_search,
                on_update=_on_update,
            )
        )
        record_path = write_record(record, args.out)
        print(format_report(record, record_path))
        return _exit_code_for_status(record.status)
    finally:
        for reranker in reranker_holder:
            reranker.close()
        shutdown_tracing()
        stop_logging()


if __name__ == "__main__":
    raise SystemExit(main())
