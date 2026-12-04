"""Tests for per-query deduplication and round-robin pooling."""

import pytest

from evals.compare import covers
from evals.pooling import (
    FRONT_MATTER,
    ChunkRef,
    clause_list,
    is_front_matter,
    page_list,
    round_robin,
)
from evals.run import PageRef, recall_at_k


def test_c001_round_robin_example() -> None:
    query_1 = clause_list(
        [
            ChunkRef(clause_id="health:v2:4.1.note1"),
            ChunkRef(clause_id="health:v2:3.day-care-treatment"),
            ChunkRef(clause_id="health:v2:4.1"),
            ChunkRef(clause_id="health:v2:2"),
        ]
    )
    query_2 = clause_list(
        [
            ChunkRef(clause_id="health:v2:9.3"),
            ChunkRef(clause_id="health:v2:9.2"),
            ChunkRef(clause_id="health:v2:2"),
            ChunkRef(clause_id="health:v2:4.7"),
        ]
    )
    assert round_robin([query_1, query_2]) == [
        "health:v2:4.1.note1",
        "health:v2:9.3",
        "health:v2:3.day-care-treatment",
        "health:v2:9.2",
        "health:v2:4.1",
        "health:v2:2",
        "health:v2:4.7",
    ]


def test_chunk_parts_of_one_clause_dedupe_to_best_rank() -> None:
    chunks = [
        ChunkRef(clause_id="health:v2:4.1"),
        ChunkRef(clause_id="health:v2:9.3"),
        ChunkRef(clause_id="health:v2:4.1"),
        ChunkRef(clause_id="health:v2:9.3"),
        ChunkRef(clause_id="health:v2:2"),
    ]
    assert clause_list(chunks) == [
        "health:v2:4.1",
        "health:v2:9.3",
        "health:v2:2",
    ]


def test_front_matter_takes_slots_and_never_matches_gold_clauses() -> None:
    q1 = clause_list(
        [
            ChunkRef(clause_id=None),
            ChunkRef(clause_id="health:v2:4.1"),
            ChunkRef(clause_id=None),
        ]
    )
    q2 = clause_list(
        [
            ChunkRef(clause_id=None),
            ChunkRef(clause_id="health:v2:9.3"),
        ]
    )
    pooled = round_robin([q1, q2])

    # Rank 1 of q1 and rank 1 of q2 are both front matter; neither is deduped.
    assert len(pooled) == 5
    assert is_front_matter(pooled[0])
    assert is_front_matter(pooled[1])
    assert pooled[0].startswith(FRONT_MATTER)
    assert pooled[1].startswith(FRONT_MATTER)
    assert pooled[2] == "health:v2:4.1"
    assert pooled[3] == "health:v2:9.3"
    assert is_front_matter(pooled[4])

    gold = ["health:v2:4.1", "health:v2:9.3"]
    assert not any(covers(g, pooled[0]) for g in gold)
    # Front matter occupies ranks 1 and 2, so recall@2 is 0 while recall@4 is 1.
    assert recall_at_k(gold, pooled, 2) == 0.0
    assert recall_at_k(gold, pooled, 4) == 1.0


def test_page_list_expands_ranges_dedupes_and_round_robins() -> None:
    q1 = page_list(
        [
            ChunkRef(doc_id="C001-D01", page_start=1, page_end=3),
            ChunkRef(doc_id="C001-D01", page_start=2, page_end=4),
        ]
    )
    assert q1 == [
        PageRef(doc_id="C001-D01", page=1),
        PageRef(doc_id="C001-D01", page=2),
        PageRef(doc_id="C001-D01", page=3),
        PageRef(doc_id="C001-D01", page=4),
    ]

    q2 = page_list(
        [
            ChunkRef(doc_id="C001-D02", page_start=1, page_end=None),
            ChunkRef(doc_id="C001-D01", page_start=2, page_end=2),
            ChunkRef(doc_id="C001-D03", page_start=1, page_end=2),
        ]
    )
    assert round_robin([q1, q2]) == [
        PageRef(doc_id="C001-D01", page=1),
        PageRef(doc_id="C001-D02", page=1),
        PageRef(doc_id="C001-D01", page=2),
        PageRef(doc_id="C001-D01", page=3),
        PageRef(doc_id="C001-D03", page=1),
        PageRef(doc_id="C001-D01", page=4),
        PageRef(doc_id="C001-D03", page=2),
    ]


def test_page_list_rejects_missing_or_inverted_page_bounds() -> None:
    with pytest.raises(ValueError, match="doc_id and page_start"):
        page_list([ChunkRef(clause_id="health:v2:4.1")])
    with pytest.raises(ValueError, match="page_end"):
        page_list([ChunkRef(doc_id="C001-D01", page_start=3, page_end=1)])


def test_empty_query_lists() -> None:
    assert clause_list([]) == []
    assert page_list([]) == []
    assert round_robin([]) == []
    assert round_robin([[], []]) == []
    assert round_robin([[], ["health:v2:4.1", "health:v2:9.3"], []]) == [
        "health:v2:4.1",
        "health:v2:9.3",
    ]
