"""Unit tests for Reciprocal Rank Fusion in proviso_core.fusion."""

import math

import pytest

from proviso_core.fusion import RRF_K, rrf


def test_rrf_hand_computed_three_lists_default_k60() -> None:
    # Hand-computed with k = 60, equal weights = 1.0:
    #   list 1: ["a", "b", "c"]  -> a@1 (1/61), b@2 (1/62), c@3 (1/63)
    #   list 2: ["b", "d", "a"]  -> b@1 (1/61), d@2 (1/62), a@3 (1/63)
    #   list 3: ["c", "a", "e"]  -> c@1 (1/61), a@2 (1/62), e@3 (1/63)
    #
    # Totals:
    #   a: 1/61 + 1/63 + 1/62 = 0.04839549075403121
    #   b: 1/62 + 1/61        = 0.03252247488101534
    #   c: 1/63 + 1/61        = 0.03226645849596669
    #   d: 1/62               = 0.016129032258064516
    #   e: 1/63               = 0.015873015873015872
    assert RRF_K == 60
    rankings = [
        ["a", "b", "c"],
        ["b", "d", "a"],
        ["c", "a", "e"],
    ]

    result = rrf(rankings)

    expected = [
        ("a", 0.04839549075403121),
        ("b", 0.03252247488101534),
        ("c", 0.03226645849596669),
        ("d", 0.016129032258064516),
        ("e", 0.015873015873015872),
    ]
    assert [doc_id for doc_id, _ in result] == [doc_id for doc_id, _ in expected]
    for (doc_id, score), (exp_id, exp_score) in zip(result, expected, strict=True):
        assert doc_id == exp_id
        assert score == pytest.approx(exp_score, rel=1e-12)


def test_rrf_weights_scale_signal_contributions() -> None:
    # With weights (1.0, 1.0, 2.0) and k = 60:
    #   "dense_top" at rank 1 in list 0 -> 1 / 61 = 0.01639344262295082
    #   "bm25_top"  at rank 1 in list 2 -> 2 / 61 = 0.03278688524590164
    #   "shared"    at rank 2 in lists 0 & 1 -> 1/62 + 1/62 = 0.03225806451612903
    rankings = [
        ["dense_top", "shared"],
        ["sparse_top", "shared"],
        ["bm25_top"],
    ]

    result = rrf(rankings, k=60, weights=[1.0, 1.0, 2.0])

    assert [doc_id for doc_id, _ in result] == [
        "bm25_top",
        "shared",
        "dense_top",
        "sparse_top",
    ]
    scores = dict(result)
    assert scores["bm25_top"] == pytest.approx(2.0 / 61.0, rel=1e-12)
    assert scores["shared"] == pytest.approx(2.0 / 62.0, rel=1e-12)
    assert scores["dense_top"] == pytest.approx(1.0 / 61.0, rel=1e-12)
    assert scores["sparse_top"] == pytest.approx(1.0 / 61.0, rel=1e-12)


def test_rrf_breaks_ties_by_best_single_rank_then_id() -> None:
    # Choose k = 1 so scores are exact:
    #   "z_rank1" at rank 1 (w=1.0)         -> 1 / (1 + 1) = 0.5 (best rank 1)
    #   "a_rank2" at rank 2 twice (w=0.75)  -> 0.75/3 + 0.75/3 = 0.5 (best rank 2)
    # "z_rank1" must beat "a_rank2" because best rank 1 < best rank 2.
    rank_tie = rrf(
        [
            ["z_rank1"],
            ["other1", "a_rank2"],
            ["other2", "a_rank2"],
        ],
        k=1,
        weights=[1.0, 0.75, 0.75],
    )
    scores = dict(rank_tie)
    assert scores["z_rank1"] == 0.5
    assert scores["a_rank2"] == 0.5
    ids = [doc_id for doc_id, _ in rank_tie]
    assert ids.index("z_rank1") < ids.index("a_rank2")

    # Equal score AND equal best rank -> lexicographical by doc ID, regardless of input order.
    id_tie = rrf([["doc_c"], ["doc_a"], ["doc_b"]], k=60)
    assert [doc_id for doc_id, _ in id_tie] == ["doc_a", "doc_b", "doc_c"]


def test_rrf_duplicate_inside_one_ranking_counts_only_at_best_rank() -> None:
    # "dup" appears at rank 1 and rank 3 in list 0; only rank 1 (1/61) counts.
    result = rrf([["dup", "second", "dup"]], k=60)

    assert result == [
        ("dup", pytest.approx(1.0 / 61.0, rel=1e-12)),
        ("second", pytest.approx(1.0 / 62.0, rel=1e-12)),
    ]


def test_rrf_empty_inputs() -> None:
    assert rrf([]) == []
    assert rrf([[], [], []]) == []
    assert rrf([[], ["only"], []], k=60) == [
        ("only", pytest.approx(1.0 / 61.0, rel=1e-12))
    ]


@pytest.mark.parametrize("bad_k", [0, -1, -60, True, False])
def test_rrf_rejects_invalid_k(bad_k: int) -> None:
    with pytest.raises(ValueError, match="k"):
        rrf([["a"]], k=bad_k)


def test_rrf_rejects_mismatched_weights_length() -> None:
    with pytest.raises(ValueError, match="weights length"):
        rrf([["a"], ["b"]], weights=[1.0])

    with pytest.raises(ValueError, match="weights length"):
        rrf([], weights=[1.0])


@pytest.mark.parametrize("bad_weight", [0.0, -0.5, math.nan, math.inf, -math.inf, True])
def test_rrf_rejects_non_positive_or_non_finite_weight(bad_weight: float) -> None:
    with pytest.raises(ValueError, match="weight"):
        rrf([["a"], ["b"]], weights=[1.0, bad_weight])
