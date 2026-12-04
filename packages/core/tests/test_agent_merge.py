"""Unit and graph tests for evidence deduplication and the ``merge_evidence`` node."""

from __future__ import annotations

import asyncio
import logging

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite

from proviso_core.agent.nodes.merge import dedupe_evidence, merge_evidence
from proviso_core.agent.state import (
    CaseState,
    EvidenceItem,
    EvidenceSource,
    Grade,
    evidence_sort_key,
)


def _make_evidence(
    *,
    issue_id: str = "I1",
    source: EvidenceSource = "policy",
    chunk_id: str = "policy/v2#1",
    attempt: int = 1,
    rank: int = 1,
    grade: Grade = "relevant",
    text: str = "SENSITIVE_DOCUMENT_BODY_TEXT",
) -> EvidenceItem:
    return EvidenceItem(
        issue_id=issue_id,
        source=source,
        chunk_id=chunk_id,
        attempt=attempt,
        rank=rank,
        grade=grade,
        clause_id="4.1" if source == "policy" else None,
        doc_id="C001-D01" if source == "case" else None,
        page_start=1,
        page_end=1,
        text=text,
    )


def test_dedupe_evidence_keeps_better_grade_across_attempts() -> None:
    attempt_1_partial = _make_evidence(
        issue_id="I1", chunk_id="p#1", attempt=1, rank=1, grade="partial"
    )
    attempt_2_relevant = _make_evidence(
        issue_id="I1", chunk_id="p#1", attempt=2, rank=4, grade="relevant"
    )
    attempt_2_irrelevant = _make_evidence(
        issue_id="I1", chunk_id="p#2", attempt=2, rank=1, grade="irrelevant"
    )
    attempt_1_partial_p2 = _make_evidence(
        issue_id="I1", chunk_id="p#2", attempt=1, rank=2, grade="partial"
    )

    result = dedupe_evidence(
        [
            attempt_1_partial,
            attempt_2_relevant,
            attempt_2_irrelevant,
            attempt_1_partial_p2,
        ]
    )

    assert result == sorted(
        [attempt_2_relevant, attempt_1_partial_p2], key=evidence_sort_key
    )


def test_dedupe_evidence_breaks_equal_grade_ties_by_later_attempt_then_lower_rank() -> (
    None
):
    earlier = _make_evidence(
        issue_id="I1", chunk_id="p#1", attempt=1, rank=1, grade="relevant"
    )
    later_worse_rank = _make_evidence(
        issue_id="I1", chunk_id="p#1", attempt=2, rank=5, grade="relevant"
    )
    later_better_rank = _make_evidence(
        issue_id="I1", chunk_id="p#1", attempt=2, rank=2, grade="relevant"
    )

    result = dedupe_evidence([earlier, later_worse_rank, later_better_rank])

    assert result == [later_better_rank]


def test_dedupe_evidence_keeps_same_chunk_once_per_issue() -> None:
    issue_1 = _make_evidence(
        issue_id="I1", chunk_id="p#shared", attempt=1, rank=1, grade="relevant"
    )
    issue_2 = _make_evidence(
        issue_id="I2", chunk_id="p#shared", attempt=1, rank=2, grade="partial"
    )

    result = dedupe_evidence([issue_2, issue_1])

    assert result == [issue_1, issue_2]


def test_dedupe_evidence_output_is_sorted_by_evidence_sort_key() -> None:
    items = [
        _make_evidence(
            issue_id="I2",
            source="policy",
            chunk_id="p#2",
            attempt=2,
            rank=1,
            grade="partial",
        ),
        _make_evidence(
            issue_id="I1",
            source="policy",
            chunk_id="p#1",
            attempt=1,
            rank=2,
            grade="relevant",
        ),
        _make_evidence(
            issue_id="I1",
            source="case",
            chunk_id="c#1",
            attempt=1,
            rank=1,
            grade="irrelevant",
        ),
        _make_evidence(
            issue_id="I2",
            source="case",
            chunk_id="c#2",
            attempt=1,
            rank=3,
            grade="relevant",
        ),
    ]

    result = dedupe_evidence(items)

    assert result == sorted(result, key=evidence_sort_key)
    assert len(result) == 4


def test_merge_evidence_returns_overwrite_and_logs_counts_without_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    dup_old = _make_evidence(
        issue_id="I1",
        chunk_id="p#1",
        attempt=1,
        rank=1,
        grade="partial",
        text="SECRET_PATIENT_NOTE_DO_NOT_LOG",
    )
    dup_new = _make_evidence(
        issue_id="I1",
        chunk_id="p#1",
        attempt=2,
        rank=2,
        grade="relevant",
        text="SECRET_PATIENT_NOTE_DO_NOT_LOG",
    )
    other = _make_evidence(
        issue_id="I2",
        chunk_id="c#1",
        source="case",
        attempt=1,
        rank=1,
        grade="irrelevant",
        text="ANOTHER_SECRET_TEXT",
    )

    state: CaseState = {"evidence": [dup_old, dup_new, other]}

    with caplog.at_level(logging.INFO, logger="proviso_core.agent.nodes.merge"):
        update = asyncio.run(merge_evidence(state))

    overwrite = update["evidence"]
    assert isinstance(overwrite, Overwrite)
    assert overwrite.value == sorted([dup_new, other], key=evidence_sort_key)

    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.__dict__["before_count"] == 3
    assert record.__dict__["after_count"] == 2
    assert record.__dict__["relevant"] == 1
    assert record.__dict__["partial"] == 0
    assert record.__dict__["irrelevant"] == 1
    assert "SECRET_PATIENT_NOTE_DO_NOT_LOG" not in caplog.text
    assert "ANOTHER_SECRET_TEXT" not in caplog.text


def test_merge_evidence_overwrites_channel_in_state_graph() -> None:
    item_i1_attempt1 = _make_evidence(
        issue_id="I1", chunk_id="p#1", attempt=1, rank=1, grade="partial"
    )
    item_i1_attempt2 = _make_evidence(
        issue_id="I1", chunk_id="p#1", attempt=2, rank=2, grade="relevant"
    )
    item_i2 = _make_evidence(
        issue_id="I2", chunk_id="p#1", attempt=1, rank=1, grade="relevant"
    )

    def branch_a(state: CaseState) -> dict[str, list[EvidenceItem]]:
        del state
        return {"evidence": [item_i1_attempt1, item_i2]}

    def branch_b(state: CaseState) -> dict[str, list[EvidenceItem]]:
        del state
        return {"evidence": [item_i1_attempt2]}

    builder: StateGraph[CaseState] = StateGraph(CaseState)
    builder.add_node("branch_a", branch_a)
    builder.add_node("branch_b", branch_b)
    builder.add_node("merge_evidence", merge_evidence)

    builder.add_edge(START, "branch_a")
    builder.add_edge(START, "branch_b")
    builder.add_edge("branch_a", "merge_evidence")
    builder.add_edge("branch_b", "merge_evidence")
    builder.add_edge("merge_evidence", END)

    graph = builder.compile()
    final_state = asyncio.run(graph.ainvoke({}))

    expected = sorted([item_i1_attempt2, item_i2], key=evidence_sort_key)
    assert final_state["evidence"] == expected
