"""Intake graph nodes: ``load_case``, ``extract_facts`` and ``plan_issues``.

These three nodes prepare a case for parallel per-issue investigation:

1. ``load_case`` fetches all case chunks through ``proviso_core.retrieval``,
   records a completeness snapshot, and chooses ``whole`` vs ``search`` mode
   (building a priority-ordered digest when the case exceeds the whole-case
   token cap).
2. ``extract_facts`` runs a structured extraction call over the loaded chunks,
   verifies every quote in code, and resolves the governing wording through the
   injected ``PolicyLookup``.
3. ``plan_issues`` plans 2–5 disputed issues with search queries and validates
   them in code (issue/query caps, identifier grounding, mode-specific fields).

Targets LangGraph 1.2's ``Runtime[AgentContext]`` node-injection contract.
Document text, quotes, fact values, queries and prompt bodies are never logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import Final, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict

from proviso_core.agent.config import PROMPTS
from proviso_core.agent.deps import AgentContext
from proviso_core.agent.facts import ExtractedFacts, to_case_facts
from proviso_core.agent.grounding import get_wording_catalogue, strip_identifiers
from proviso_core.agent.prompts import load_prompt
from proviso_core.agent.state import (
    CaseChunk,
    CaseDocument,
    CaseFacts,
    CaseMode,
    CaseSnapshot,
    CaseState,
    Issue,
    SourcedAmount,
    SourcedDate,
    SourcedText,
)
from proviso_core.agent.text import estimate_tokens, load_sop, render_case_blocks
from proviso_core.retrieval import Hit, identifier_terms, load_case_chunks

logger = logging.getLogger(__name__)

DIGEST_PRIORITY_TYPES: Final[tuple[str, ...]] = (
    "policy_schedule",
    "complaint_letter",
    "decision_letter",
    "cashless_denial",
    "claim_form",
)
_PRIORITY_RANK: Final[dict[str, int]] = {
    doc_type: idx for idx, doc_type in enumerate(DIGEST_PRIORITY_TYPES)
}

COMPLAINT_SOP_FILE: Final = "complaint-handling.md"
HEALTH_SOP_FILE: Final = "health-claims.md"
MOTOR_SOP_FILE: Final = "motor-claims.md"

MAX_ISSUES: Final = 5
MAX_QUERIES_PER_LIST: Final = 3
_MIN_STRIPPED_WORDS: Final = 2
_WORD_RUN_RE: Final = re.compile(r"\w+")

ComplaintType = Literal[
    "rejection",
    "partial_settlement",
    "deduction",
    "delay",
    "other",
]


class CaseNotFoundError(LookupError):
    """Raised when no chunks exist in the case namespace for the requested case ID."""


class PlannedIssue(BaseModel):
    """One disputed issue proposed by the planner LLM."""

    model_config = ConfigDict(extra="forbid")

    title: str
    policy_queries: list[str]
    case_queries: list[str]
    case_refs: list[str]


class IssuePlan(BaseModel):
    """Strict structured-output schema for the ``plan_issues`` LLM call."""

    model_config = ConfigDict(extra="forbid")

    complaint_type: ComplaintType
    issues: list[PlannedIssue]


class LoadCaseUpdate(TypedDict):
    """Partial state update returned by :func:`load_case`."""

    case_mode: CaseMode
    case_tokens: int
    case_chunks: list[CaseChunk]
    snapshot: CaseSnapshot
    flags: list[str]


class ExtractFactsUpdate(TypedDict):
    """Partial state update returned by :func:`extract_facts`."""

    facts: CaseFacts
    flags: list[str]


class PlanIssuesUpdate(TypedDict):
    """Partial state update returned by :func:`plan_issues`."""

    complaint_type: ComplaintType
    issues: list[Issue]
    flags: list[str]


def _reading_order_key(chunk: CaseChunk) -> tuple[str, int, int, str]:
    """Canonical reading order matching ``load_case_chunks``."""
    return (chunk.doc_id, chunk.page_start, chunk.part or 0, chunk.id)


def _optional_int_meta(value: object) -> int | None:
    """Narrow an optional integer metadata field without accepting booleans."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def to_case_chunk(hit: Hit) -> CaseChunk:
    """Convert a retrieval :class:`Hit` from a case namespace into a :class:`CaseChunk`.

    Args:
        hit: Retrieval hit returned by :func:`load_case_chunks`.

    Returns:
        Frozen :class:`CaseChunk` carrying page range, optional doc type and text.
    """
    raw_doc_type = hit.metadata.get("doc_type")
    doc_type = str(raw_doc_type) if raw_doc_type is not None else None
    page_start = hit.page_start if hit.page_start is not None else 1
    page_end = hit.page_end if hit.page_end is not None else page_start
    return CaseChunk(
        id=hit.id,
        doc_id=hit.doc_id or "",
        doc_type=doc_type,
        page_start=page_start,
        page_end=page_end,
        part=hit.part,
        text=hit.text,
    )


def build_snapshot(
    chunks: Sequence[CaseChunk],
    parts: Mapping[str, int | None],
) -> CaseSnapshot:
    """Summarise loaded case chunks and flag missing pages or split-page parts.

    Args:
        chunks: All loaded chunks of the case, in order.
        parts: Mapping from chunk ID to expected part count for split pages
            (from chunk metadata ``parts``), or ``None`` when absent.

    Returns:
        :class:`CaseSnapshot` with documents sorted by ``doc_id``, an
        order-sensitive SHA-256 fingerprint over ``(id, sha256(text))`` pairs,
        and sorted completeness flags (``page_gap:*`` and ``missing_part:*``).
    """
    by_doc: dict[str, list[CaseChunk]] = defaultdict(list)
    digest = hashlib.sha256()

    for chunk in chunks:
        by_doc[chunk.doc_id].append(chunk)
        text_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
        # NUL and LF delimiters frame each (id, text_hash) pair unambiguously.
        digest.update(f"{chunk.id}\0{text_hash}\n".encode())

    documents: list[CaseDocument] = []
    flags: set[str] = set()

    for doc_id in sorted(by_doc):
        doc_chunks = by_doc[doc_id]
        doc_type = next(
            (c.doc_type for c in doc_chunks if c.doc_type is not None), None
        )
        documents.append(
            CaseDocument(
                doc_id=doc_id,
                doc_type=doc_type,
                chunk_count=len(doc_chunks),
                expected_chunks=None,
            )
        )

        covered_pages: set[int] = set()
        for chunk in doc_chunks:
            if chunk.page_start <= chunk.page_end:
                covered_pages.update(range(chunk.page_start, chunk.page_end + 1))
        if covered_pages:
            max_page = max(covered_pages)
            missing_pages = sorted(set(range(1, max_page + 1)) - covered_pages)
            if missing_pages:
                missing_csv = ",".join(str(page) for page in missing_pages)
                flags.add(f"page_gap:{doc_id}:{missing_csv}")

        by_page_span: dict[tuple[int, int], list[CaseChunk]] = defaultdict(list)
        for chunk in doc_chunks:
            by_page_span[(chunk.page_start, chunk.page_end)].append(chunk)

        for (page_start, page_end), page_chunks in by_page_span.items():
            expected_parts = max(
                (p for c in page_chunks if (p := parts.get(c.id)) is not None),
                default=None,
            )
            if expected_parts is None or expected_parts <= 1:
                continue
            present_parts = {c.part for c in page_chunks if c.part is not None}
            has_all_numbered = bool(present_parts) and set(
                range(1, expected_parts + 1)
            ).issubset(present_parts)
            if len(page_chunks) < expected_parts or (
                present_parts and not has_all_numbered
            ):
                page_label = (
                    f"p{page_start}"
                    if page_start == page_end
                    else f"p{page_start}-{page_end}"
                )
                base_prefix = doc_id or page_chunks[0].id.split("#", 1)[0]
                flags.add(f"missing_part:{base_prefix}:{page_label}")

    return CaseSnapshot(
        documents=tuple(documents),
        fingerprint=digest.hexdigest(),
        flags=tuple(sorted(flags)),
    )


def build_digest(chunks: Sequence[CaseChunk], budget_tokens: int) -> list[CaseChunk]:
    """Select whole chunks for search mode within ``budget_tokens``.

    Chunks are considered in four priority tiers:
    1. Page 1 of documents whose ``doc_type`` is in :data:`DIGEST_PRIORITY_TYPES`
       (in that type order).
    2. Page 1 of every other document.
    3. Page 2 of priority types (in that type order).
    4. Page 2 of every other document.

    A chunk that does not fit in the remaining budget is skipped (never cut) and
    selection continues with later candidates. Selected chunks are returned in
    reading order ``(doc_id, page_start, part, id)``.

    Args:
        chunks: All chunks loaded for the case.
        budget_tokens: Maximum total estimated tokens to include.

    Returns:
        Selected whole chunks in reading order.
    """
    if budget_tokens <= 0:
        return []

    tier_1: list[CaseChunk] = []
    tier_2: list[CaseChunk] = []
    tier_3: list[CaseChunk] = []
    tier_4: list[CaseChunk] = []

    for chunk in chunks:
        is_priority = chunk.doc_type in _PRIORITY_RANK
        if chunk.page_start == 1:
            (tier_1 if is_priority else tier_2).append(chunk)
        elif chunk.page_start == 2:
            (tier_3 if is_priority else tier_4).append(chunk)

    def _priority_key(chunk: CaseChunk) -> tuple[int, str, int, int, str]:
        rank = _PRIORITY_RANK[chunk.doc_type] if chunk.doc_type in _PRIORITY_RANK else 0
        return (rank, *_reading_order_key(chunk))

    tier_1.sort(key=_priority_key)
    tier_2.sort(key=_reading_order_key)
    tier_3.sort(key=_priority_key)
    tier_4.sort(key=_reading_order_key)

    candidates = [*tier_1, *tier_2, *tier_3, *tier_4]
    selected: list[CaseChunk] = []
    seen_ids: set[str] = set()
    used_tokens = 0

    for chunk in candidates:
        if chunk.id in seen_ids:
            continue
        cost = estimate_tokens(chunk.text)
        if used_tokens + cost <= budget_tokens:
            selected.append(chunk)
            seen_ids.add(chunk.id)
            used_tokens += cost

    selected.sort(key=_reading_order_key)
    return selected


def _iter_verified_facts(facts: CaseFacts) -> list[tuple[str, str, str | None]]:
    """Return ``(field_name, formatted_value, chunk_id)`` for every verified fact."""
    policy = facts.policy
    fields: list[tuple[str, SourcedText | SourcedDate | SourcedAmount | None]] = [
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
    verified: list[tuple[str, str, str | None]] = []
    for name, item in fields:
        if item is None:
            continue
        if isinstance(item, SourcedDate):
            formatted = item.value.isoformat()
        elif isinstance(item, SourcedAmount):
            formatted = str(item.value)
        else:
            formatted = item.value
        verified.append((name, formatted, item.source.chunk_id))
    return verified


def _format_facts_summary(facts: CaseFacts, case_mode: CaseMode) -> str:
    """Format verified facts, missing fields, conflicts and case mode for ``plan_issues``."""
    lines: list[str] = [f"Mode: {case_mode}", "", "Verified facts:"]
    verified = _iter_verified_facts(facts)
    if verified:
        for name, value, chunk_id in verified:
            source_ref = f"chunk_id={chunk_id}" if chunk_id is not None else "external"
            lines.append(f"- {name}: {value} ({source_ref})")
    else:
        lines.append("- none")

    missing = facts.policy.missing
    lines.append("")
    lines.append(f"Missing facts: {', '.join(missing) if missing else 'none'}")

    conflicts = facts.policy.conflicts
    if conflicts:
        lines.append("Conflicts:")
        for conflict in conflicts:
            lines.append(f"- {conflict}")

    return "\n".join(lines)


def _build_source_text(chunks: Sequence[CaseChunk], facts: CaseFacts) -> str:
    """Combine loaded chunk text and verified fact values for identifier grounding."""
    parts = [chunk.text for chunk in chunks]
    parts.extend(value for _, value, _ in _iter_verified_facts(facts))
    return "\n".join(parts)


def _never_grounded(_term: str) -> bool:
    """Default grounding predicate when no policy wording catalogue is supplied."""
    return False


def _filter_queries(
    raw_queries: Sequence[str],
    *,
    issue_id: str,
    list_kind: Literal["policy", "case"],
    source_text: str,
    flags: set[str],
    is_policy_grounded: Callable[[str], bool],
) -> tuple[str, ...]:
    """Guard identifiers, strip unverified terms, deduplicate and cap one query list."""
    kept: list[str] = []
    seen: set[str] = set()
    for raw_query in raw_queries:
        query = raw_query.strip()
        if not query:
            continue
        terms = identifier_terms(query)
        unverified = [
            term
            for term in terms
            if term not in source_text
            and not (list_kind == "policy" and is_policy_grounded(term))
        ]
        if unverified:
            flags.add(f"plan:invented_identifier:{issue_id}")
            query = strip_identifiers(query, unverified)
            if len(_WORD_RUN_RE.findall(query)) < _MIN_STRIPPED_WORDS:
                continue
        if query not in seen:
            seen.add(query)
            kept.append(query)

    if len(kept) > MAX_QUERIES_PER_LIST:
        kept = kept[:MAX_QUERIES_PER_LIST]
        flags.add(f"plan:{list_kind}_queries_truncated:{issue_id}")
    return tuple(kept)


def validate_plan(
    plan: IssuePlan,
    case_mode: CaseMode,
    chunk_ids: Collection[str],
    source_text: str,
    *,
    is_policy_grounded: Callable[[str], bool] = _never_grounded,
) -> tuple[list[Issue], list[str]]:
    """Validate and normalise a model-proposed :class:`IssuePlan` in code.

    Enforces:
    - At most :data:`MAX_ISSUES` issues (extra dropped with ``"plan:truncated"``).
    - Issue IDs ``I1..In`` in order; zero surviving issues adds ``"plan:no_issues"``.
    - Identifier guard: any identifier from :func:`identifier_terms` that does
      not appear verbatim in ``source_text`` (or, for policy queries only, pass
      ``is_policy_grounded``) is stripped with :func:`strip_identifiers` and
      flagged ``"plan:invented_identifier:{issue_id}"``. A stripped query with
      fewer than :data:`_MIN_STRIPPED_WORDS` words remaining is dropped.
    - Surviving queries are deduplicated preserving order, then capped at
      :data:`MAX_QUERIES_PER_LIST` per list.
    - Any issue left with no policy query is dropped and flagged.
    - Whole mode forces ``case_queries=()`` and drops unknown ``case_refs``
      (flagged). Search mode forces ``case_refs=()`` and flags an issue with no
      case query as ``"plan:no_case_query:{issue_id}"``.

    Args:
        plan: Structured plan returned by the planner LLM.
        case_mode: Active case mode (``"whole"`` or ``"search"``).
        chunk_ids: Valid case chunk IDs currently loaded in state.
        source_text: All loaded case chunk text plus verified fact values.
        is_policy_grounded: Predicate returning ``True`` when an identifier is
            grounded in the case's governing policy wording(s). Consulted for
            policy queries only; case queries always require ``source_text``.

    Returns:
        A ``(issues, flags)`` pair with validated :class:`Issue` objects and
        sorted plan flags.
    """
    flags: set[str] = set()
    known_ids = set(chunk_ids)

    raw_issues = plan.issues
    if len(raw_issues) > MAX_ISSUES:
        raw_issues = raw_issues[:MAX_ISSUES]
        flags.add("plan:truncated")

    validated: list[Issue] = []
    for index, planned in enumerate(raw_issues, start=1):
        issue_id = f"I{index}"
        policy_queries = _filter_queries(
            planned.policy_queries,
            issue_id=issue_id,
            list_kind="policy",
            source_text=source_text,
            flags=flags,
            is_policy_grounded=is_policy_grounded,
        )
        if not policy_queries:
            flags.add(f"plan:no_policy_query:{issue_id}")
            continue

        if case_mode == "whole":
            case_queries: tuple[str, ...] = ()
            valid_refs: list[str] = []
            seen_refs: set[str] = set()
            has_unknown_ref = False
            for raw_ref in planned.case_refs:
                ref = raw_ref.strip()
                if not ref or ref not in known_ids:
                    has_unknown_ref = True
                    continue
                if ref not in seen_refs:
                    seen_refs.add(ref)
                    valid_refs.append(ref)
            if has_unknown_ref:
                flags.add(f"plan:unknown_case_ref:{issue_id}")
            case_refs = tuple(valid_refs)
        else:
            case_refs = ()
            case_queries = _filter_queries(
                planned.case_queries,
                issue_id=issue_id,
                list_kind="case",
                source_text=source_text,
                flags=flags,
                is_policy_grounded=is_policy_grounded,
            )
            if not case_queries:
                flags.add(f"plan:no_case_query:{issue_id}")

        validated.append(
            Issue(
                issue_id=issue_id,
                title=planned.title.strip(),
                policy_queries=policy_queries,
                case_queries=case_queries,
                case_refs=case_refs,
            )
        )

    if not validated:
        flags.add("plan:no_issues")

    return validated, sorted(flags)


async def load_case(
    state: CaseState,
    runtime: Runtime[AgentContext],
) -> LoadCaseUpdate:
    """Load case chunks, snapshot completeness and pick whole vs search mode.

    Args:
        state: Graph state containing ``case_id``.
        runtime: LangGraph runtime carrying :class:`AgentContext`.

    Returns:
        Partial state update with ``case_mode``, ``case_tokens``, ``case_chunks``,
        ``snapshot`` and ``flags``.

    Raises:
        CaseNotFoundError: If no chunks are found for ``state["case_id"]``.
        CaseIsolationError: Propagated if any chunk belongs to another case.
        CaseLoadIncompleteError: Propagated if pagination hits the page cap.
        ValueError: Propagated if ``case_id`` is invalid.
    """
    context = runtime.context
    case_id = state.get("case_id")
    if case_id is None:
        raise ValueError("state is missing required key 'case_id'")

    hits = await asyncio.to_thread(
        load_case_chunks,
        index=context.index,
        case_id=case_id,
    )
    if not hits:
        raise CaseNotFoundError(f"no chunks found for case {case_id!r}")

    all_chunks = [to_case_chunk(hit) for hit in hits]
    parts = {hit.id: _optional_int_meta(hit.metadata.get("parts")) for hit in hits}
    snapshot = build_snapshot(all_chunks, parts)
    case_tokens = sum(estimate_tokens(chunk.text) for chunk in all_chunks)

    flags = list(snapshot.flags)
    if case_tokens <= context.settings.agent_max_case_tokens:
        case_mode: CaseMode = "whole"
        case_chunks = all_chunks
    else:
        case_mode = "search"
        case_chunks = build_digest(all_chunks, context.settings.agent_digest_tokens)
        flags.append("case_mode:search")

    sorted_flags = sorted(set(flags))
    logger.info(
        "case loaded",
        extra={
            "case_id": case_id,
            "case_mode": case_mode,
            "total_chunks": len(all_chunks),
            "selected_chunks": len(case_chunks),
            "document_count": len(snapshot.documents),
            "case_tokens": case_tokens,
            "flag_count": len(sorted_flags),
            "fingerprint": snapshot.fingerprint,
        },
    )
    return {
        "case_mode": case_mode,
        "case_tokens": case_tokens,
        "case_chunks": case_chunks,
        "snapshot": snapshot,
        "flags": sorted_flags,
    }


async def extract_facts(
    state: CaseState,
    runtime: Runtime[AgentContext],
) -> ExtractFactsUpdate:
    """Extract case facts via the agent model, verify quotes and resolve wordings.

    Args:
        state: Graph state containing ``case_id`` and ``case_chunks``.
        runtime: LangGraph runtime carrying :class:`AgentContext`.

    Returns:
        Partial state update with verified ``facts`` and ``flags``.
    """
    context = runtime.context
    case_id = state.get("case_id")
    if case_id is None:
        raise ValueError("state is missing required key 'case_id'")
    chunks = state.get("case_chunks")
    if chunks is None:
        raise ValueError("state is missing required key 'case_chunks'")

    prompt = load_prompt(PROMPTS["extract_facts"])
    complaint_sop = await asyncio.to_thread(
        load_sop, context.settings.sops_dir, COMPLAINT_SOP_FILE
    )

    messages: list[BaseMessage] = [
        SystemMessage(content=f"{prompt.text.rstrip()}\n\n{complaint_sop}"),
        HumanMessage(content=render_case_blocks(chunks)),
    ]
    runnable = context.models.structured("agent", ExtractedFacts)
    extracted = await runnable.ainvoke(messages)

    chunks_by_id = {chunk.id: chunk for chunk in chunks}
    raw_facts, flags = to_case_facts(extracted, chunks_by_id)
    resolved_policy = await context.policy_lookup.lookup(
        case_id=case_id,
        stated=raw_facts.policy,
    )
    facts = replace(raw_facts, policy=resolved_policy)

    verified_count = len(_iter_verified_facts(facts))
    unverified_count = len(flags)
    missing_count = len(facts.policy.missing)

    logger.info(
        "facts extracted",
        extra={
            "case_id": case_id,
            "prompt_name": prompt.name,
            "prompt_version": prompt.version,
            "prompt_sha256": prompt.sha256,
            "verified_count": verified_count,
            "unverified_count": unverified_count,
            "missing_count": missing_count,
            "wording_count": len(facts.policy.wordings),
            "conflict_count": len(facts.policy.conflicts),
        },
    )
    return {
        "facts": facts,
        "flags": flags,
    }


def _product_sop_files(facts: CaseFacts) -> tuple[str, ...]:
    """Select product claims SOP filename(s) from the verified product."""
    product = facts.policy.product.value if facts.policy.product is not None else None
    if product == "health":
        return (HEALTH_SOP_FILE,)
    if product == "motor":
        return (MOTOR_SOP_FILE,)
    return (HEALTH_SOP_FILE, MOTOR_SOP_FILE)


async def plan_issues(
    state: CaseState,
    runtime: Runtime[AgentContext],
) -> PlanIssuesUpdate:
    """Plan disputed issues and search queries, then validate the plan in code.

    Args:
        state: Graph state containing ``case_id``, ``case_mode``, ``case_chunks``
            and verified ``facts``.
        runtime: LangGraph runtime carrying :class:`AgentContext`.

    Returns:
        Partial state update with ``complaint_type``, validated ``issues`` and
        ``flags``.
    """
    context = runtime.context
    case_id = state.get("case_id")
    if case_id is None:
        raise ValueError("state is missing required key 'case_id'")
    case_mode = state.get("case_mode")
    if case_mode is None:
        raise ValueError("state is missing required key 'case_mode'")
    chunks = state.get("case_chunks")
    if chunks is None:
        raise ValueError("state is missing required key 'case_chunks'")
    facts = state.get("facts")
    if facts is None:
        raise ValueError("state is missing required key 'facts'")

    prompt = load_prompt(PROMPTS["plan_issues"])
    sop_names = (COMPLAINT_SOP_FILE, *_product_sop_files(facts))
    sops = await asyncio.gather(
        *(
            asyncio.to_thread(load_sop, context.settings.sops_dir, sop_name)
            for sop_name in sop_names
        )
    )

    system_content = "\n\n".join([prompt.text.rstrip(), *sops])
    facts_summary = _format_facts_summary(facts, case_mode)
    case_blocks = render_case_blocks(chunks)
    user_content = f"{facts_summary}\n\n{case_blocks}" if case_blocks else facts_summary

    messages: list[BaseMessage] = [
        SystemMessage(content=system_content),
        HumanMessage(content=user_content),
    ]
    runnable = context.models.structured("agent", IssuePlan)
    plan = await runnable.ainvoke(messages)

    chunk_ids = {chunk.id for chunk in chunks}
    source_text = _build_source_text(chunks, facts)
    catalogue = get_wording_catalogue(context.settings.policies_dir)
    wordings = facts.policy.wordings
    issues, flags = validate_plan(
        plan,
        case_mode,
        chunk_ids,
        source_text,
        is_policy_grounded=lambda term: catalogue.is_grounded(term, wordings),
    )

    logger.info(
        "issues planned",
        extra={
            "case_id": case_id,
            "case_mode": case_mode,
            "complaint_type": plan.complaint_type,
            "prompt_name": prompt.name,
            "prompt_version": prompt.version,
            "prompt_sha256": prompt.sha256,
            "planned_count": len(plan.issues),
            "issue_count": len(issues),
            "flag_count": len(flags),
        },
    )
    return {
        "complaint_type": plan.complaint_type,
        "issues": issues,
        "flags": flags,
    }
