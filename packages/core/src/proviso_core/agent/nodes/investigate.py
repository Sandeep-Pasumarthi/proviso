"""Issue-investigation node: retrieve, batch-grade and optionally rewrite queries.

Each disputed issue runs in its own parallel LangGraph ``Send`` branch against a closed
corpus: policy wordings in force and, in ``search`` mode, the case's own namespace.
There is no fallback to external sources; if evidence stays insufficient after the
bounded rewrite budget or the run deadline, the issue is flagged rather than guessed.

Targets LangGraph 1.2's ``Runtime[AgentContext]`` injection for ``Send`` targets.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict

from proviso_core.agent.config import PROMPTS
from proviso_core.agent.deps import AgentContext
from proviso_core.agent.grounding import get_wording_catalogue, strip_identifiers
from proviso_core.agent.prompts import load_prompt
from proviso_core.agent.state import (
    CaseMode,
    EvidenceItem,
    EvidenceSource,
    GoverningWording,
    Grade,
    IssueOutcome,
    IssueStatus,
    IssueTask,
)
from proviso_core.retrieval import (
    Hit,
    HybridResult,
    NoWordingInForce,
    hybrid_search_case,
    hybrid_search_policy,
    identifier_terms,
)

logger = logging.getLogger(__name__)

TOP_K_PER_QUERY: Final = 8
MAX_GRADE_CHUNKS: Final = 16
MAX_QUERIES_PER_SOURCE: Final = 3
_MIN_STRIPPED_WORDS: Final = 2
_WORD_RUN_RE: Final = re.compile(r"\w+")
_MS_PER_SECOND: Final = 1_000.0
_CLOSING_CHUNK_TAG: Final = "</chunk>"
_ESCAPED_CLOSING_CHUNK_TAG: Final = "</chunk_>"
_FRONT_MATTER_REF: Final = "front matter"

NOTE_POLICY_UNVERIFIED: Final = "policy facts unverified"
NOTE_NO_RESULTS: Final = "no results"
NOTE_DEADLINE: Final = "deadline exceeded"
NOTE_REWRITE_INVENTED: Final = "rewrite:invented_identifier"
NOTE_REWRITE_RESTORED: Final = "rewrite:restored_identifier"
NOTE_REWRITE_FALLBACK: Final = "rewrite:fallback_original"


class ChunkGrade(BaseModel):
    """Relevance grade for a single retrieved chunk."""

    model_config = ConfigDict(extra="forbid")

    id: str
    grade: Grade


class GradeResult(BaseModel):
    """Structured output of the batch evidence grader."""

    model_config = ConfigDict(extra="forbid")

    grades: list[ChunkGrade]
    sufficient: bool
    missing: str | None


class RewriteResult(BaseModel):
    """Structured output of the query rewriter."""

    model_config = ConfigDict(extra="forbid")

    policy_queries: list[str]
    case_queries: list[str]


class InvestigateIssueUpdate(TypedDict):
    """Partial state update returned by :func:`investigate_issue`."""

    evidence: list[EvidenceItem]
    outcomes: list[IssueOutcome]


@dataclass(frozen=True, slots=True)
class _PooledCandidate:
    """One pooled hit prepared for batch grading."""

    source: EvidenceSource
    hit: Hit
    rank: int


def _chunk_ref(source: EvidenceSource, hit: Hit) -> str:
    """Format a compact human-readable citation reference for a policy or case hit."""
    if source == "policy":
        if hit.clause_id and hit.clause_id.strip():
            return hit.clause_id
        if hit.section_path and hit.section_path.strip():
            return hit.section_path
        return _FRONT_MATTER_REF

    doc_label = hit.doc_id if hit.doc_id and hit.doc_id.strip() else hit.id
    if hit.page_start is not None:
        if hit.page_end is not None and hit.page_end != hit.page_start:
            return f"{doc_label} p{hit.page_start}-{hit.page_end}"
        return f"{doc_label} p{hit.page_start}"
    if hit.page_end is not None:
        return f"{doc_label} p{hit.page_end}"
    return doc_label


def pool_hits(
    per_query: Sequence[Sequence[Hit]],
    limit: int,
) -> list[tuple[Hit, int]]:
    """Pool hit lists round-robin across queries, deduplicating by ``hit.id``.

    Takes the first hit of each query in query order, then the second, and so on,
    keeping the first occurrence of every ``hit.id`` and stopping at ``limit``.

    Args:
        per_query: Hit sequences in the order their queries were issued.
        limit: Maximum number of unique hits to return.

    Returns:
        List of ``(hit, pooled_rank)`` pairs with 1-based contiguous ranks ``1..n``.
    """
    if limit <= 0 or not per_query:
        return []

    max_depth = max((len(hits) for hits in per_query), default=0)
    seen: set[str] = set()
    pooled: list[tuple[Hit, int]] = []
    for depth in range(max_depth):
        for hits in per_query:
            if depth >= len(hits):
                continue
            hit = hits[depth]
            if hit.id in seen:
                continue
            seen.add(hit.id)
            pooled.append((hit, len(pooled) + 1))
            if len(pooled) >= limit:
                return pooled
    return pooled


def render_chunks(items: Sequence[tuple[EvidenceSource, Hit]]) -> str:
    """Render retrieved chunks as delimited ``<chunk>`` blocks for the grader prompt.

    Neutralises any literal ``</chunk>`` sequence inside chunk text by replacing it
    with ``</chunk_>`` so untrusted document text cannot close its own delimiter block.

    Args:
        items: Sequence of ``(source, hit)`` pairs to render.

    Returns:
        Formatted ``<chunk ...>`` blocks separated by blank lines, or ``""`` when empty.
    """
    blocks: list[str] = []
    for source, hit in items:
        ref = _chunk_ref(source, hit).replace('"', "'").replace("\n", " ")
        chunk_id = hit.id.replace('"', "'").replace("\n", " ")
        safe_text = hit.text.replace(_CLOSING_CHUNK_TAG, _ESCAPED_CLOSING_CHUNK_TAG)
        blocks.append(
            f'<chunk id="{chunk_id}" source="{source}" ref="{ref}">\n'
            f"{safe_text}\n"
            "</chunk>"
        )
    return "\n\n".join(blocks)


def _clean_queries(queries: Sequence[str], *, limit: int) -> list[str]:
    """Strip, drop blanks, deduplicate preserving order, and cap at ``limit``."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in queries:
        stripped = raw.strip()
        if not stripped or stripped in seen:
            continue
        seen.add(stripped)
        cleaned.append(stripped)
        if len(cleaned) >= limit:
            break
    return cleaned


def _never_grounded(_term: str) -> bool:
    """Default grounding predicate when no policy wording catalogue is supplied."""
    return False


def guard_rewrite(
    original: Sequence[str],
    issue_title: str,
    rewritten: Sequence[str],
    *,
    is_grounded: Callable[[str], bool] = _never_grounded,
) -> tuple[list[str], list[str]]:
    """Enforce identifier preservation on LLM-rewritten search queries.

    Extracts literal identifiers with :func:`proviso_core.retrieval.identifier_terms`
    over ``original`` and ``issue_title``, then:

    1. Strips and drops blank entries in ``rewritten``.
    2. Allows identifiers present in the originals/title or grounded via
       ``is_grounded``; strips any other identifier with :func:`strip_identifiers`
       (recording :data:`NOTE_REWRITE_INVENTED`) and drops the query only if
       fewer than :data:`_MIN_STRIPPED_WORDS` words remain.
    3. Deduplicates preserving order and caps surviving queries at
       :data:`MAX_QUERIES_PER_SOURCE`.
    4. Falls back to cleaned ``original`` queries if nothing survives.
    5. Appends any missing expected identifiers (``"; "``-joined) to the first query,
       including after a fallback, so identifiers are never silently dropped.

    Args:
        original: Queries tried before this rewrite.
        issue_title: Disputed issue title providing allowed and expected identifiers.
        rewritten: Candidate rewritten queries returned by the model.
        is_grounded: Optional predicate returning ``True`` for identifiers
            grounded in the governing policy wording(s).

    Returns:
        ``(queries, notes)`` where ``queries`` are the guarded queries (at most
        :data:`MAX_QUERIES_PER_SOURCE`) and ``notes`` are flag strings describing any
        interventions made.
    """
    expected_ids: list[str] = []
    expected_cf: set[str] = set()
    for text in (*original, issue_title):
        for term in identifier_terms(text):
            folded = term.casefold()
            if folded not in expected_cf:
                expected_cf.add(folded)
                expected_ids.append(term)

    notes: list[str] = []
    invented_seen = False
    kept: list[str] = []
    seen_queries: set[str] = set()

    for raw in rewritten:
        stripped = raw.strip()
        if not stripped:
            continue
        query_ids = identifier_terms(stripped)
        disallowed = [
            term
            for term in query_ids
            if term.casefold() not in expected_cf and not is_grounded(term)
        ]
        if disallowed:
            invented_seen = True
            stripped = strip_identifiers(stripped, disallowed)
            if len(_WORD_RUN_RE.findall(stripped)) < _MIN_STRIPPED_WORDS:
                continue
        if stripped in seen_queries:
            continue
        seen_queries.add(stripped)
        kept.append(stripped)
        if len(kept) >= MAX_QUERIES_PER_SOURCE:
            break

    if invented_seen:
        notes.append(NOTE_REWRITE_INVENTED)

    if not kept:
        notes.append(NOTE_REWRITE_FALLBACK)
        # The capped originals can still lack identifiers (from the title or a 4th+
        # query), so the fallback goes through the same restoration step below.
        kept = _clean_queries(original, limit=MAX_QUERIES_PER_SOURCE)
        if not kept:
            return kept, notes

    present_cf: set[str] = {
        term.casefold() for query in kept for term in identifier_terms(query)
    }
    missing_ids = [
        ident for ident in expected_ids if ident.casefold() not in present_cf
    ]
    if missing_ids:
        # "; " keeps a restored bare clause ("4.1(ii)") from fusing with a trailing
        # clause keyword ("exclusion 4.1(ii)") into a different identifier.
        kept[0] = f"{kept[0]}; {'; '.join(missing_ids)}"
        notes.append(NOTE_REWRITE_RESTORED)

    return _clean_queries(kept, limit=MAX_QUERIES_PER_SOURCE), notes


def _select_candidates(
    policy_hit_lists: Sequence[Sequence[Hit]],
    case_hit_lists: Sequence[Sequence[Hit]],
) -> tuple[list[_PooledCandidate], int, int]:
    """Pool policy and case hits separately and apply the per-source and total caps."""
    policy_pooled = pool_hits(policy_hit_lists, MAX_GRADE_CHUNKS)
    case_pooled = pool_hits(case_hit_lists, MAX_GRADE_CHUNKS)

    if policy_pooled and case_pooled:
        half = MAX_GRADE_CHUNKS // 2
        policy_pooled = policy_pooled[:half]
        case_pooled = case_pooled[:half]

    candidates: list[_PooledCandidate] = [
        _PooledCandidate(source="policy", hit=hit, rank=rank)
        for hit, rank in policy_pooled
    ]
    candidates.extend(
        _PooledCandidate(source="case", hit=hit, rank=rank) for hit, rank in case_pooled
    )
    candidates = candidates[:MAX_GRADE_CHUNKS]

    policy_count = sum(1 for item in candidates if item.source == "policy")
    case_count = len(candidates) - policy_count
    return candidates, policy_count, case_count


def format_wordings(wordings: Sequence[GoverningWording]) -> str:
    """Name the governing wordings for a prompt, such as ``health v1 (base)``.

    Args:
        wordings: Wordings in force for the case, in order.

    Returns:
        ``"; "``-joined names, or ``"none selected"`` when there are none.
    """
    if not wordings:
        return "none selected"
    return "; ".join(f"{w.product} {w.version} ({w.kind})" for w in wordings)


def _build_grade_messages(
    issue_title: str,
    candidates: Sequence[_PooledCandidate],
    wordings: Sequence[GoverningWording] = (),
) -> list[BaseMessage]:
    """Build system and user messages for one batch grading call.

    The issue line comes first; the next names the wording in force (chosen in code
    from the policy period start) so the grader never asks for another version.
    """
    prompt = load_prompt(PROMPTS["grade_evidence"])
    rendered = render_chunks([(item.source, item.hit) for item in candidates])
    user_text = (
        f"Issue: {issue_title}\n"
        f"Policy wording in force: {format_wordings(wordings)}\n\n{rendered}"
    )
    return [
        SystemMessage(content=prompt.text),
        HumanMessage(content=user_text),
    ]


def _build_rewrite_messages(
    *,
    issue_title: str,
    policy_queries_tried: Sequence[str],
    case_queries_tried: Sequence[str],
    missing: str | None,
    irrelevant_refs: Sequence[str],
    policy_active: bool,
    case_mode: CaseMode,
) -> list[BaseMessage]:
    """Build system and user messages for one query-rewrite call (refs only, no text)."""
    prompt = load_prompt(PROMPTS["rewrite_queries"])
    sections: list[str] = [f"Issue: {issue_title}"]

    tried_lines: list[str] = []
    if policy_queries_tried:
        tried_lines.extend(f"- policy: {q}" for q in policy_queries_tried)
    if case_queries_tried:
        tried_lines.extend(f"- case: {q}" for q in case_queries_tried)
    if tried_lines:
        sections.append("Queries already tried:\n" + "\n".join(tried_lines))
    else:
        sections.append("Queries already tried: none")

    sections.append(f"What the grader said is missing: {missing or NOTE_NO_RESULTS}")

    if irrelevant_refs:
        refs_text = "\n".join(f"- {ref}" for ref in irrelevant_refs)
        sections.append(f"Chunks judged irrelevant (references only):\n{refs_text}")
    else:
        sections.append("Chunks judged irrelevant: none")

    if case_mode == "search" and policy_active:
        sections.append(
            "Return up to 3 new policy_queries and up to 3 new case_queries."
        )
    elif case_mode == "search":
        sections.append(
            "Policy search is unavailable; leave policy_queries empty and return up to "
            "3 new case_queries."
        )
    else:
        sections.append(
            "Search the policy wording only; return up to 3 new policy_queries and "
            "leave case_queries empty."
        )

    return [
        SystemMessage(content=prompt.text),
        HumanMessage(content="\n\n".join(sections)),
    ]


def _combine_notes(*parts: str | None) -> str | None:
    """Join distinct non-empty note fragments with ``'; '``, or return ``None``."""
    unique: list[str] = []
    for part in parts:
        if part is None:
            continue
        stripped = part.strip()
        if stripped and stripped not in unique:
            unique.append(stripped)
    return "; ".join(unique) if unique else None


async def investigate_issue(
    state: IssueTask,
    runtime: Runtime[AgentContext],
) -> InvestigateIssueUpdate:
    """Investigate one disputed issue: retrieve, batch-grade and optionally rewrite once.

    Runs inside a parallel LangGraph ``Send`` branch. The first parameter is named
    ``state`` to satisfy LangGraph 1.2's ``_NodeWithRuntime`` typing protocol when
    registered on ``StateGraph.add_node``. Policy retrieval is scoped to the governing
    wording in force on ``policy_period_start``; case retrieval runs only in ``search``
    mode and is always scoped to ``state["case_id"]``. Retrieval and model exceptions
    propagate unhandled so the graph's retry policy and error handler manage them.

    ``IssueOutcome.cost_usd`` records the summed rerank cost across searches in this
    issue (or ``None`` when no rerank cost was reported); LLM model spend is tracked
    separately in the model factory's ``usage.jsonl`` log.

    Args:
        state: ``IssueTask`` branch payload with ``run_id``, ``case_id``, ``case_mode``,
            ``issue`` and resolved ``policy`` facts.
        runtime: LangGraph runtime providing ``AgentContext`` (settings, Pinecone index,
            reranker, model factory, clock and wall-clock deadline).

    Returns:
        Partial state update ``{"evidence": [...], "outcomes": [IssueOutcome]}`` to be
        merged across branches by the graph state reducers.
    """
    context = runtime.context
    started = context.clock()
    run_id = state["run_id"]
    case_id = state["case_id"]
    case_mode = state["case_mode"]
    issue = state["issue"]
    policy = state["policy"]

    product = (
        policy.product.value.strip()
        if policy.product is not None and policy.product.value.strip()
        else None
    )
    policy_start = (
        policy.policy_period_start.value
        if policy.policy_period_start is not None
        else None
    )
    policy_verified = (
        product is not None and policy_start is not None and bool(policy.wordings)
    )

    if not policy_verified and case_mode != "search":
        latency_ms = max(0.0, (context.clock() - started) * _MS_PER_SECOND)
        logger.info(
            "issue investigation skipped: policy facts unverified",
            extra={
                "run_id": run_id,
                "case_id": case_id,
                "issue_id": issue.issue_id,
                "status": "insufficient_evidence",
                "latency_ms": round(latency_ms, 2),
            },
        )
        return {
            "evidence": [],
            "outcomes": [
                IssueOutcome(
                    issue_id=issue.issue_id,
                    status="insufficient_evidence",
                    attempts=0,
                    rewrites=0,
                    queries=(),
                    relevant=0,
                    partial=0,
                    irrelevant=0,
                    reranked=False,
                    latency_ms=latency_ms,
                    cost_usd=None,
                    note=NOTE_POLICY_UNVERIFIED,
                )
            ],
        }

    scope_notes: list[str] = []
    policy_active = policy_verified
    if not policy_verified:
        scope_notes.append(NOTE_POLICY_UNVERIFIED)

    current_policy_queries = (
        [q for q in issue.policy_queries if q.strip()][:MAX_QUERIES_PER_SOURCE]
        if policy_active
        else []
    )
    current_case_queries = (
        [q for q in issue.case_queries if q.strip()][:MAX_QUERIES_PER_SOURCE]
        if case_mode == "search"
        else []
    )

    max_attempts = 1 + context.settings.agent_max_rewrites
    all_evidence: list[EvidenceItem] = []
    sent_queries: list[str] = []
    tried_policy_queries: list[str] = []
    tried_case_queries: list[str] = []
    all_irrelevant_refs: list[str] = []
    rewrite_notes: list[str] = []
    search_reranked_flags: list[bool] = []
    rerank_cost_usd: float | None = None

    attempts_made = 0
    rewrites_made = 0
    last_grade_counts: dict[Grade, int] = {
        "relevant": 0,
        "partial": 0,
        "irrelevant": 0,
    }
    last_missing: str | None = None
    no_wording_hit: NoWordingInForce | None = None
    status: IssueStatus = "insufficient_evidence"
    stop_reason: str | None = None

    for attempt in range(1, max_attempts + 1):
        attempt_started = context.clock()
        if attempt_started >= context.deadline:
            status = "deadline"
            stop_reason = NOTE_DEADLINE
            break

        attempts_made = attempt
        executed_policy_queries = list(current_policy_queries) if policy_active else []
        executed_case_queries = (
            list(current_case_queries) if case_mode == "search" else []
        )

        for q in executed_policy_queries:
            sent_queries.append(f"policy:{q}")
            tried_policy_queries.append(q)
        for q in executed_case_queries:
            sent_queries.append(f"case:{q}")
            tried_case_queries.append(q)

        async def _run_policy_searches(
            queries: list[str],
        ) -> list[HybridResult | NoWordingInForce]:
            if not queries or product is None or policy_start is None:
                return []
            return list(
                await asyncio.gather(
                    *(
                        asyncio.to_thread(
                            hybrid_search_policy,
                            context.index,
                            query,
                            product,
                            policy_start,
                            policies_dir=context.settings.policies_dir,
                            reranker=context.reranker,
                            top_k=TOP_K_PER_QUERY,
                            identifier_boost=True,
                        )
                        for query in queries
                    )
                )
            )

        async def _run_case_searches(queries: list[str]) -> list[HybridResult]:
            if not queries:
                return []
            return list(
                await asyncio.gather(
                    *(
                        asyncio.to_thread(
                            hybrid_search_case,
                            context.index,
                            query,
                            case_id=case_id,
                            reranker=context.reranker,
                            top_k=TOP_K_PER_QUERY,
                            identifier_boost=True,
                        )
                        for query in queries
                    )
                )
            )

        policy_results, case_results = await asyncio.gather(
            _run_policy_searches(executed_policy_queries),
            _run_case_searches(executed_case_queries),
        )

        policy_hit_lists: list[list[Hit]] = []
        attempt_no_wording: NoWordingInForce | None = None
        for res in policy_results:
            if isinstance(res, NoWordingInForce):
                attempt_no_wording = res
            else:
                search_reranked_flags.append(res.reranked)
                if res.rerank_cost_usd is not None:
                    rerank_cost_usd = (
                        res.rerank_cost_usd
                        if rerank_cost_usd is None
                        else rerank_cost_usd + res.rerank_cost_usd
                    )
                policy_hit_lists.append(res.hits)

        if attempt_no_wording is not None:
            no_wording_hit = attempt_no_wording
            policy_active = False
            policy_hit_lists = []
            no_wording_note = (
                f"no wording in force for {attempt_no_wording.product} "
                f"on {attempt_no_wording.on.isoformat()}"
            )
            if no_wording_note not in scope_notes:
                scope_notes.append(no_wording_note)

        case_hit_lists: list[list[Hit]] = []
        for res in case_results:
            search_reranked_flags.append(res.reranked)
            if res.rerank_cost_usd is not None:
                rerank_cost_usd = (
                    res.rerank_cost_usd
                    if rerank_cost_usd is None
                    else rerank_cost_usd + res.rerank_cost_usd
                )
            case_hit_lists.append(res.hits)

        if attempt_no_wording is not None and case_mode != "search":
            attempt_latency_ms = max(
                0.0, (context.clock() - attempt_started) * _MS_PER_SECOND
            )
            logger.info(
                "issue retrieval attempt completed",
                extra={
                    "run_id": run_id,
                    "case_id": case_id,
                    "issue_id": issue.issue_id,
                    "attempt": attempt,
                    "policy_queries": len(executed_policy_queries),
                    "case_queries": 0,
                    "policy_hits": 0,
                    "case_hits": 0,
                    "relevant": 0,
                    "partial": 0,
                    "irrelevant": 0,
                    "sufficient": False,
                    "no_wording_in_force": True,
                    "latency_ms": round(attempt_latency_ms, 2),
                },
            )
            status = "no_wording_in_force"
            break

        candidates, policy_hit_count, case_hit_count = _select_candidates(
            policy_hit_lists, case_hit_lists
        )

        attempt_grade_counts: dict[Grade, int] = {
            "relevant": 0,
            "partial": 0,
            "irrelevant": 0,
        }

        if not candidates:
            sufficient = False
            last_missing = NOTE_NO_RESULTS
        else:
            grade_messages = _build_grade_messages(
                issue.title, candidates, policy.wordings
            )
            grade_result = await context.models.structured(
                "grader", GradeResult
            ).ainvoke(grade_messages)

            sent_ids = {c.hit.id for c in candidates}
            grade_by_id: dict[str, Grade] = {}
            unknown_grade_ids = 0
            for entry in grade_result.grades:
                if entry.id not in sent_ids:
                    unknown_grade_ids += 1
                    continue
                grade_by_id.setdefault(entry.id, entry.grade)

            missing_grade_ids = 0
            for cand in candidates:
                grade = grade_by_id.get(cand.hit.id)
                if grade is None:
                    missing_grade_ids += 1
                    grade = "irrelevant"
                attempt_grade_counts[grade] += 1
                if grade == "irrelevant":
                    ref_label = f"{cand.source}: {_chunk_ref(cand.source, cand.hit)}"
                    if ref_label not in all_irrelevant_refs:
                        all_irrelevant_refs.append(ref_label)
                all_evidence.append(
                    EvidenceItem(
                        issue_id=issue.issue_id,
                        source=cand.source,
                        chunk_id=cand.hit.id,
                        attempt=attempt,
                        rank=cand.rank,
                        grade=grade,
                        clause_id=cand.hit.clause_id,
                        doc_id=cand.hit.doc_id,
                        page_start=cand.hit.page_start,
                        page_end=cand.hit.page_end,
                        text=cand.hit.text,
                    )
                )

            if unknown_grade_ids or missing_grade_ids:
                logger.warning(
                    "grader returned mismatched chunk ids",
                    extra={
                        "run_id": run_id,
                        "case_id": case_id,
                        "issue_id": issue.issue_id,
                        "attempt": attempt,
                        "unknown_grade_ids": unknown_grade_ids,
                        "missing_grade_ids": missing_grade_ids,
                    },
                )

            sufficient = grade_result.sufficient
            last_missing = grade_result.missing

        last_grade_counts = attempt_grade_counts
        attempt_latency_ms = max(
            0.0, (context.clock() - attempt_started) * _MS_PER_SECOND
        )
        logger.info(
            "issue retrieval attempt completed",
            extra={
                "run_id": run_id,
                "case_id": case_id,
                "issue_id": issue.issue_id,
                "attempt": attempt,
                "policy_queries": len(executed_policy_queries),
                "case_queries": len(executed_case_queries),
                "policy_hits": policy_hit_count,
                "case_hits": case_hit_count,
                "relevant": attempt_grade_counts["relevant"],
                "partial": attempt_grade_counts["partial"],
                "irrelevant": attempt_grade_counts["irrelevant"],
                "sufficient": sufficient,
                "latency_ms": round(attempt_latency_ms, 2),
            },
        )

        if sufficient:
            status = "sufficient"
            last_missing = None
            break

        if attempt >= max_attempts:
            status = (
                "no_wording_in_force"
                if no_wording_hit is not None
                else "insufficient_evidence"
            )
            break

        # Avoid spending an LLM rewrite call if the wall-clock deadline has already passed.
        if context.clock() >= context.deadline:
            status = "deadline"
            stop_reason = NOTE_DEADLINE
            break

        rewrite_messages = _build_rewrite_messages(
            issue_title=issue.title,
            policy_queries_tried=tried_policy_queries,
            case_queries_tried=tried_case_queries,
            missing=last_missing,
            irrelevant_refs=all_irrelevant_refs,
            policy_active=policy_active,
            case_mode=case_mode,
        )
        rewrite_result = await context.models.structured(
            "agent", RewriteResult
        ).ainvoke(rewrite_messages)
        rewrites_made += 1

        attempt_rewrite_notes: list[str] = []
        if policy_active:
            catalogue = get_wording_catalogue(context.settings.policies_dir)
            current_policy_queries, policy_notes = guard_rewrite(
                current_policy_queries,
                issue.title,
                rewrite_result.policy_queries,
                is_grounded=functools.partial(
                    catalogue.is_grounded, wordings=policy.wordings
                ),
            )
            attempt_rewrite_notes.extend(policy_notes)
        else:
            current_policy_queries = []

        if case_mode == "search":
            current_case_queries, case_notes = guard_rewrite(
                current_case_queries,
                issue.title,
                rewrite_result.case_queries,
            )
            attempt_rewrite_notes.extend(case_notes)
        else:
            current_case_queries = []

        for note_flag in attempt_rewrite_notes:
            if note_flag not in rewrite_notes:
                rewrite_notes.append(note_flag)

        logger.info(
            "issue queries rewritten",
            extra={
                "run_id": run_id,
                "case_id": case_id,
                "issue_id": issue.issue_id,
                "attempt": attempt,
                "policy_queries": len(current_policy_queries),
                "case_queries": len(current_case_queries),
                "rewrite_notes": tuple(attempt_rewrite_notes),
            },
        )

    total_latency_ms = max(0.0, (context.clock() - started) * _MS_PER_SECOND)
    reranked = bool(search_reranked_flags) and all(search_reranked_flags)
    note = _combine_notes(*scope_notes, stop_reason, last_missing, *rewrite_notes)

    outcome = IssueOutcome(
        issue_id=issue.issue_id,
        status=status,
        attempts=attempts_made,
        rewrites=rewrites_made,
        queries=tuple(sent_queries),
        relevant=last_grade_counts["relevant"],
        partial=last_grade_counts["partial"],
        irrelevant=last_grade_counts["irrelevant"],
        reranked=reranked,
        latency_ms=total_latency_ms,
        cost_usd=rerank_cost_usd,
        note=note,
    )
    return {"evidence": all_evidence, "outcomes": [outcome]}
