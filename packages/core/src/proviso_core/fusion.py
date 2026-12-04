"""Reciprocal Rank Fusion (RRF) over ranked document-ID lists.

Combines multiple retrieval signals (such as dense, learned sparse and BM25)
into a single consensus ranking without calibrating their raw score scales:

    score(d) = Σ_r w_r / (k + rank_r(d))

where ``rank_r(d)`` is the 1-based position of document ``d`` in ranking ``r``,
``w_r > 0`` is that ranking's weight, and ``k > 0`` dampens the advantage of
top positions (default :data:`RRF_K` = 60).

This module is pure and performs no I/O.
"""

import math
from collections.abc import Sequence
from typing import Final

RRF_K: Final = 60


def rrf(
    rankings: Sequence[Sequence[str]],
    *,
    k: int = RRF_K,
    weights: Sequence[float] | None = None,
) -> list[tuple[str, float]]:
    """Fuse ranked lists of document IDs with Reciprocal Rank Fusion.

    Ranks are 1-based. If a document ID appears more than once inside a single
    ranking, only its best (earliest) rank in that ranking contributes. Ties on
    fused score are broken deterministically by best single rank across all
    rankings, then lexicographically by document ID.

    Args:
        rankings: Ordered sequences of document IDs, best first within each
            ranking.
        k: Smoothing constant added to each 1-based rank; must be > 0.
        weights: Optional per-ranking positive weights matching
            ``len(rankings)``. Defaults to ``1.0`` for every ranking.

    Returns:
        List of ``(doc_id, score)`` pairs ordered from highest fused score to
        lowest.

    Raises:
        ValueError: If ``k <= 0``, ``weights`` length does not match
            ``rankings``, or any weight is not a finite number > 0.
    """
    if isinstance(k, bool) or k <= 0:
        raise ValueError(f"k must be > 0, got {k!r}")

    if weights is None:
        resolved_weights = [1.0] * len(rankings)
    else:
        if len(weights) != len(rankings):
            raise ValueError(
                f"weights length ({len(weights)}) must match rankings length "
                f"({len(rankings)})"
            )
        resolved_weights = []
        for weight in weights:
            if isinstance(weight, bool) or not math.isfinite(weight) or weight <= 0:
                raise ValueError(
                    f"every weight must be a finite number > 0, got {weight!r}"
                )
            resolved_weights.append(float(weight))

    # Collect each document's terms and sum them with math.fsum (correctly
    # rounded), so the fused score does not depend on the order of the lists.
    terms: dict[str, list[float]] = {}
    best_rank: dict[str, int] = {}

    for ranking, weight in zip(rankings, resolved_weights, strict=True):
        seen_in_ranking: set[str] = set()
        for rank, doc_id in enumerate(ranking, start=1):
            if doc_id in seen_in_ranking:
                continue
            seen_in_ranking.add(doc_id)
            terms.setdefault(doc_id, []).append(weight / (k + rank))
            previous_best = best_rank.get(doc_id)
            if previous_best is None or rank < previous_best:
                best_rank[doc_id] = rank

    scores = {doc_id: math.fsum(parts) for doc_id, parts in terms.items()}
    return sorted(
        scores.items(),
        key=lambda item: (-item[1], best_rank[item[0]], item[0]),
    )
