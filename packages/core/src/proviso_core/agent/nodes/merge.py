"""Reduce node that deduplicates evidence after parallel issue investigations.

Targets LangGraph 1.2's ``Overwrite`` wrapper so the deduplicated list replaces the
reducer-managed ``evidence`` channel instead of being concatenated back onto it.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Final, TypedDict

from langgraph.types import Overwrite

from proviso_core.agent.state import CaseState, EvidenceItem, Grade, evidence_sort_key

logger = logging.getLogger(__name__)

GRADE_ORDER: Final[dict[Grade, int]] = {
    "relevant": 0,
    "partial": 1,
    "irrelevant": 2,
}


class MergeEvidenceUpdate(TypedDict):
    """Partial state update returned by :func:`merge_evidence`."""

    evidence: Overwrite


def _dedupe_priority(item: EvidenceItem) -> tuple[int, int, int]:
    """Return comparison key for selecting the winning duplicate: best grade, later attempt, lower rank."""
    return (GRADE_ORDER[item.grade], -item.attempt, item.rank)


def dedupe_evidence(items: Sequence[EvidenceItem]) -> list[EvidenceItem]:
    """Deduplicate evidence per ``(issue_id, chunk_id)`` and return in canonical order.

    When the same chunk appears multiple times for the same issue (for example across
    query-rewrite attempts), keeps the item with the best grade (lowest :data:`GRADE_ORDER`),
    breaking ties by later ``attempt`` (graded with more context), then lower ``rank``.
    The same chunk under two different issues is kept once per issue.

    Args:
        items: Evidence items collected across parallel issue branches.

    Returns:
        Deduplicated evidence sorted by :func:`evidence_sort_key`.
    """
    best: dict[tuple[str, str], EvidenceItem] = {}
    for item in items:
        key = (item.issue_id, item.chunk_id)
        current = best.get(key)
        if current is None or _dedupe_priority(item) < _dedupe_priority(current):
            best[key] = item
    return sorted(best.values(), key=evidence_sort_key)


async def merge_evidence(state: CaseState) -> MergeEvidenceUpdate:
    """Deduplicate ``state["evidence"]`` and overwrite the channel in place.

    Args:
        state: Current graph state after all parallel issue branches have converged.

    Returns:
        State update wrapping the deduplicated evidence in :class:`Overwrite` so LangGraph
        replaces the ``evidence`` channel rather than invoking ``add_evidence`` again.
    """
    items = state.get("evidence", [])
    deduped = dedupe_evidence(items)

    grade_counts: dict[Grade, int] = {
        "relevant": 0,
        "partial": 0,
        "irrelevant": 0,
    }
    for item in deduped:
        grade_counts[item.grade] += 1

    logger.info(
        "evidence merged",
        extra={
            "before_count": len(items),
            "after_count": len(deduped),
            "relevant": grade_counts["relevant"],
            "partial": grade_counts["partial"],
            "irrelevant": grade_counts["irrelevant"],
        },
    )
    return {"evidence": Overwrite(deduped)}
