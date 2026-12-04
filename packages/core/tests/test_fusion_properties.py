"""Independent property and contract tests for Reciprocal Rank Fusion (proviso_core.fusion)."""

import itertools
import math

import pytest

from proviso_core.fusion import RRF_K, rrf


def test_rrf_hand_computed_values_and_tie_break() -> None:
    """Bullet 1: hand-computed scores to 1e-12 and deterministic tie-break order."""
    assert RRF_K == 60
    rankings = [
        ["a", "b", "c"],
        ["b", "a"],
        ["c"],
    ]

    result = rrf(rankings, k=60)

    expected_a = 1.0 / 61.0 + 1.0 / 62.0
    expected_b = 1.0 / 62.0 + 1.0 / 61.0
    expected_c = 1.0 / 63.0 + 1.0 / 61.0

    # a and b have equal fused score and equal best single rank (1), so the
    # docstring's lexicographical tie-break places "a" before "b", ahead of "c".
    assert [doc_id for doc_id, _ in result] == ["a", "b", "c"]
    scores = dict(result)
    assert scores["a"] == pytest.approx(expected_a, abs=1e-12, rel=1e-12)
    assert scores["b"] == pytest.approx(expected_b, abs=1e-12, rel=1e-12)
    assert scores["c"] == pytest.approx(expected_c, abs=1e-12, rel=1e-12)


def test_rrf_tie_break_prefers_best_single_rank_before_doc_id() -> None:
    """Bullet 1 (tie-break rule): best single rank beats lexicographical doc ID."""
    # With k=1 and weights [1.0, 0.75, 0.75]:
    #   "z" at rank 1 once  -> 1.0 / 2 = 0.5 (best rank 1)
    #   "a" at rank 2 twice -> 0.75 / 3 + 0.75 / 3 = 0.5 (best rank 2)
    result = rrf(
        [["z"], ["x", "a"], ["y", "a"]],
        k=1,
        weights=[1.0, 0.75, 0.75],
    )
    scores = dict(result)
    assert scores["z"] == pytest.approx(0.5, abs=1e-12, rel=1e-12)
    assert scores["a"] == pytest.approx(0.5, abs=1e-12, rel=1e-12)
    order = [doc_id for doc_id, _ in result]
    assert order.index("z") < order.index("a")


def test_rrf_k_changes_scores_but_preserves_order_without_ties() -> None:
    """Bullet 2: varying k alters raw scores without changing a strict ordering."""
    rankings = [
        ["a", "b", "c"],
        ["a", "b"],
        ["a"],
    ]

    res_small = rrf(rankings, k=10)
    res_default = rrf(rankings, k=60)
    res_large = rrf(rankings, k=200)

    assert [doc_id for doc_id, _ in res_small] == ["a", "b", "c"]
    assert [doc_id for doc_id, _ in res_default] == ["a", "b", "c"]
    assert [doc_id for doc_id, _ in res_large] == ["a", "b", "c"]

    scores_small = dict(res_small)
    scores_default = dict(res_default)
    scores_large = dict(res_large)
    for doc_id in ("a", "b", "c"):
        assert scores_small[doc_id] > scores_default[doc_id] > scores_large[doc_id]


def test_rrf_smaller_k_widens_rank_1_vs_rank_2_gap() -> None:
    """Bullet 2: a smaller k increases the score gap between rank 1 and rank 2."""
    ranking = [["first", "second"]]

    gap_k10 = dict(rrf(ranking, k=10))
    gap_k60 = dict(rrf(ranking, k=60))
    gap_k200 = dict(rrf(ranking, k=200))

    diff_10 = gap_k10["first"] - gap_k10["second"]
    diff_60 = gap_k60["first"] - gap_k60["second"]
    diff_200 = gap_k200["first"] - gap_k200["second"]

    assert diff_10 > diff_60 > diff_200 > 0.0
    assert diff_10 == pytest.approx(1.0 / (11.0 * 12.0), abs=1e-12, rel=1e-12)
    assert diff_60 == pytest.approx(1.0 / (61.0 * 62.0), abs=1e-12, rel=1e-12)


def test_rrf_weights_double_first_list_contribution_exactly() -> None:
    """Bullet 3: weights [2, 1, 1] double only the first list's contribution."""
    rankings = [
        ["a", "b", "c"],
        ["b", "d"],
        ["c", "d"],
    ]

    unweighted = dict(rrf(rankings, k=60))
    weighted = dict(rrf(rankings, k=60, weights=[2, 1, 1]))

    assert weighted["a"] - unweighted["a"] == pytest.approx(
        1.0 / 61.0, abs=1e-12, rel=1e-12
    )
    assert weighted["b"] - unweighted["b"] == pytest.approx(
        1.0 / 62.0, abs=1e-12, rel=1e-12
    )
    assert weighted["c"] - unweighted["c"] == pytest.approx(
        1.0 / 63.0, abs=1e-12, rel=1e-12
    )
    assert weighted["d"] - unweighted["d"] == pytest.approx(0.0, abs=1e-12)

    assert weighted["a"] == pytest.approx(2.0 / 61.0, abs=1e-12, rel=1e-12)
    assert weighted["b"] == pytest.approx(2.0 / 62.0 + 1.0 / 61.0, abs=1e-12, rel=1e-12)
    assert weighted["c"] == pytest.approx(2.0 / 63.0 + 1.0 / 61.0, abs=1e-12, rel=1e-12)
    assert weighted["d"] == pytest.approx(1.0 / 62.0 + 1.0 / 62.0, abs=1e-12, rel=1e-12)


def test_rrf_duplicate_id_inside_one_list_counts_once_at_best_rank() -> None:
    """Bullet 4: a repeated doc ID within one list contributes only at its earliest rank."""
    result = rrf([["lead", "dup", "mid", "dup", "dup"]], k=60)

    scores = dict(result)
    assert [doc_id for doc_id, _ in result] == ["lead", "dup", "mid"]
    assert scores["lead"] == pytest.approx(1.0 / 61.0, abs=1e-12, rel=1e-12)
    assert scores["dup"] == pytest.approx(1.0 / 62.0, abs=1e-12, rel=1e-12)
    assert scores["mid"] == pytest.approx(1.0 / 63.0, abs=1e-12, rel=1e-12)


def test_rrf_empty_inputs_produce_sensible_output() -> None:
    """Bullet 5: empty input, one empty list, and all empty lists do not crash."""
    assert rrf([]) == []
    assert rrf([], weights=[]) == []
    assert rrf([[], [], []]) == []
    assert rrf([[], []], weights=[2.0, 1.0]) == []

    one_empty = rrf([[], ["a", "b"], ["b"]], k=60)
    assert [doc_id for doc_id, _ in one_empty] == ["b", "a"]
    scores = dict(one_empty)
    assert scores["b"] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0, abs=1e-12, rel=1e-12)
    assert scores["a"] == pytest.approx(1.0 / 61.0, abs=1e-12, rel=1e-12)


@pytest.mark.parametrize("bad_k", [0, -1, -100, True, False])
def test_rrf_invalid_k_raises_value_error(bad_k: int) -> None:
    """Bullet 6: k <= 0 or bool raises ValueError."""
    with pytest.raises(ValueError):
        rrf([["a", "b"]], k=bad_k)


@pytest.mark.parametrize(
    ("rankings", "weights"),
    [
        ([["a"], ["b"]], [1.0]),
        ([["a"], ["b"]], [1.0, 1.0, 1.0]),
        ([], [1.0]),
        ([["a"], ["b"]], [0.0, 1.0]),
        ([["a"], ["b"]], [1.0, 0]),
        ([["a"], ["b"]], [-1.0, 1.0]),
        ([["a"], ["b"]], [1.0, -0.001]),
        ([["a"], ["b"]], [1.0, math.nan]),
        ([["a"], ["b"]], [1.0, math.inf]),
        ([["a"], ["b"]], [1.0, -math.inf]),
        ([["a"], ["b"]], [True, 1.0]),
        ([["a"], ["b"]], [False, 1.0]),
    ],
)
def test_rrf_invalid_weights_raise_value_error(
    rankings: list[list[str]],
    weights: list[float],
) -> None:
    """Bullet 6: mismatched length, zero, negative, non-finite or bool weights raise ValueError."""
    with pytest.raises(ValueError):
        rrf(rankings, weights=weights)


def test_rrf_is_deterministic_on_repeated_calls_and_simple_permutations() -> None:
    """Bullet 7: repeated calls are identical; permuting simple equal-weight lists matches."""
    rankings = [
        ["a", "b", "c"],
        ["b", "a"],
        ["c"],
    ]

    first_run = rrf(rankings, k=60)
    second_run = rrf(rankings, k=60)
    assert first_run == second_run

    for perm in itertools.permutations(rankings):
        assert rrf(list(perm), k=60) == first_run


def test_rrf_equal_weight_list_order_invariance_with_three_lists() -> None:
    """Bullet 7: permuting equal-weight lists must not change scores or flip tied order.

    Both 'a' and 'z' appear at exact ranks {1, 2, 7} across the three lists, so
    their mathematical RRF scores (1/61 + 1/62 + 1/67) and best single ranks (1)
    are identical. Every permutation of the three lists should therefore return
    identical output with 'a' ranked ahead of 'z'.
    """
    list_0 = ["z", "p1", "p2", "p3", "p4", "p5", "a"]
    list_1 = ["a", "z", "q1", "q2", "q3", "q4", "q5"]
    list_2 = ["r1", "a", "r2", "r3", "r4", "r5", "z"]

    baseline = rrf([list_0, list_1, list_2], k=60)
    assert [doc_id for doc_id, _ in baseline[:2]] == ["a", "z"]

    for perm in itertools.permutations([list_0, list_1, list_2]):
        assert rrf(list(perm), k=60) == baseline
