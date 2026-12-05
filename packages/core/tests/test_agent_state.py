"""Unit tests for order-independent agent state reducers."""

from __future__ import annotations

import functools
import itertools

from proviso_core.agent.state import (
    EvidenceItem,
    EvidenceSource,
    Grade,
    IssueOutcome,
    IssueStatus,
    add_evidence,
    add_flags,
    add_outcomes,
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
    text: str = "chunk text",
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


def _make_outcome(
    *,
    issue_id: str = "I1",
    status: IssueStatus = "sufficient",
    attempts: int = 1,
    rewrites: int = 0,
) -> IssueOutcome:
    return IssueOutcome(
        issue_id=issue_id,
        status=status,
        attempts=attempts,
        rewrites=rewrites,
        queries=("query",),
        relevant=1,
        partial=0,
        irrelevant=0,
        reranked=True,
        latency_ms=10.0,
        cost_usd=0.001,
        note=None,
    )


def test_add_evidence_is_order_independent_across_all_permutations() -> None:
    branches = [
        [
            _make_evidence(
                issue_id="I2", source="policy", chunk_id="p#2", attempt=1, rank=2
            )
        ],
        [
            _make_evidence(
                issue_id="I1", source="case", chunk_id="c#1", attempt=1, rank=1
            ),
            _make_evidence(
                issue_id="I1", source="policy", chunk_id="p#1", attempt=2, rank=1
            ),
        ],
        [
            _make_evidence(
                issue_id="I3", source="policy", chunk_id="p#3", attempt=1, rank=1
            )
        ],
        [
            _make_evidence(
                issue_id="I1", source="policy", chunk_id="p#1", attempt=1, rank=3
            )
        ],
    ]

    results = [
        functools.reduce(add_evidence, perm)
        for perm in itertools.permutations(branches)
    ]
    expected = sorted(
        [item for branch in branches for item in branch],
        key=evidence_sort_key,
    )

    assert all(result == expected for result in results)


def test_add_evidence_handles_none_and_does_not_mutate_inputs() -> None:
    item_a = _make_evidence(issue_id="I2", chunk_id="p#2")
    item_b = _make_evidence(issue_id="I1", chunk_id="p#1")
    left = [item_a]
    right = [item_b]

    merged = add_evidence(left, right)

    assert merged == [item_b, item_a]
    assert left == [item_a]
    assert right == [item_b]
    assert merged is not left
    assert merged is not right

    assert add_evidence(None, None) == []
    assert add_evidence(None, right) == [item_b]
    assert add_evidence(left, None) == [item_a]


def test_add_evidence_keeps_duplicates() -> None:
    dup = _make_evidence(issue_id="I1", chunk_id="p#1", attempt=1, rank=1)

    merged = add_evidence([dup], [dup])

    assert merged == [dup, dup]


def test_add_outcomes_is_order_independent_across_all_permutations() -> None:
    branches = [
        [_make_outcome(issue_id="I3", attempts=1, rewrites=0, status="sufficient")],
        [
            _make_outcome(
                issue_id="I1", attempts=2, rewrites=1, status="insufficient_evidence"
            )
        ],
        [_make_outcome(issue_id="I2", attempts=1, rewrites=0, status="deadline")],
        [_make_outcome(issue_id="I1", attempts=1, rewrites=0, status="sufficient")],
    ]

    results = [
        functools.reduce(add_outcomes, perm)
        for perm in itertools.permutations(branches)
    ]
    expected = sorted(
        [item for branch in branches for item in branch],
        key=lambda o: (o.issue_id, o.attempts, o.rewrites, o.status),
    )

    assert all(result == expected for result in results)


def test_add_outcomes_handles_none_and_does_not_mutate_inputs() -> None:
    out_a = _make_outcome(issue_id="I2")
    out_b = _make_outcome(issue_id="I1")
    left = [out_a]
    right = [out_b]

    merged = add_outcomes(left, right)

    assert merged == [out_b, out_a]
    assert left == [out_a]
    assert right == [out_b]
    assert merged is not left
    assert merged is not right

    assert add_outcomes(None, None) == []
    assert add_outcomes(None, right) == [out_b]
    assert add_outcomes(left, None) == [out_a]


def test_add_flags_is_order_independent_across_all_permutations() -> None:
    branches = [
        ["rerank_fallback", "partial_case"],
        ["budget_warning"],
        ["partial_case", "deadline_hit"],
        ["no_wording_in_force"],
    ]

    results = [
        functools.reduce(add_flags, perm) for perm in itertools.permutations(branches)
    ]
    expected = [
        "budget_warning",
        "deadline_hit",
        "no_wording_in_force",
        "partial_case",
        "rerank_fallback",
    ]

    assert all(result == expected for result in results)


def test_add_flags_is_idempotent_handles_none_and_does_not_mutate_inputs() -> None:
    left = ["z_flag", "a_flag"]
    right = ["a_flag", "m_flag"]

    once = add_flags(left, right)
    twice = add_flags(once, once)

    assert once == ["a_flag", "m_flag", "z_flag"]
    assert twice == once
    assert left == ["z_flag", "a_flag"]
    assert right == ["a_flag", "m_flag"]

    assert add_flags(None, None) == []
    assert add_flags(None, right) == ["a_flag", "m_flag"]
    assert add_flags(left, None) == ["a_flag", "z_flag"]
