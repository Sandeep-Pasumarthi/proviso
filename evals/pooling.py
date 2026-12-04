"""Pool per-query ranked retrieval lists into one ranked list per case.

The retrieval pipeline issues several queries for a single case (issue queries
plus a complaint query) and receives one ranked chunk list per query. Scoring
requires a single ranked clause list and a single ranked evidence-page list per
case. This module implements the agreed pooling rules:

1. Dedupe per query:
   - Policy chunks become ranked clause IDs keeping each clause's best rank.
     A chunk with no ``clause_id`` (front matter) becomes a sentinel prefixed
     with ``FRONT_MATTER`` that never matches a gold clause yet still occupies
     its rank slot.
   - Case chunks cover pages ``page_start..page_end`` of ``doc_id``; each chunk
     expands to ``PageRef(doc_id, page)`` in ascending page order and deduplicates
     to each page's best rank within the query.
2. Round-robin across a case's queries in the order given:
   - Take rank 1 of each query, then rank 2 of each, and so on, skipping items
     already emitted. Sentinels are never deduplicated against each other.

Why round-robin instead of RRF across queries: RRF fuses multiple scoring
signals for the *same* query. Across *distinct* queries (such as separate
issues in a multi-issue complaint), RRF would reward broad clauses matched by
many queries and bury single-issue clauses. Round-robin gives every query equal
access to the top ranks in order.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

from evals.run import PageRef

FRONT_MATTER: Final[str] = "__front_matter__"


@dataclass(frozen=True)
class ChunkRef:
    """Minimal chunk reference needed to pool ranked policy or case chunks.

    Attributes:
        clause_id: Policy clause identifier, or ``None`` for front-matter or
            case-document chunks.
        doc_id: Case document identifier (e.g. ``"C001-D01"``), or ``None`` for
            policy chunks.
        page_start: First 1-based page covered by a case chunk.
        page_end: Last 1-based page covered by a case chunk (inclusive). When
            ``None``, the chunk is treated as covering only ``page_start``.
    """

    clause_id: str | None = None
    doc_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None


def is_front_matter(item: object) -> bool:
    """Return True if ``item`` is a front-matter sentinel string.

    Args:
        item: Any pooled item (clause ID string, sentinel string, or ``PageRef``).

    Returns:
        True when ``item`` is a string starting with ``FRONT_MATTER``.
    """
    return isinstance(item, str) and item.startswith(FRONT_MATTER)


def clause_list(chunks: Sequence[ChunkRef]) -> list[str]:
    """Convert one query's ranked policy chunks into deduplicated clause IDs.

    Each clause keeps its best (earliest) rank. Chunks without a ``clause_id``
    (front matter) are replaced with distinct ``FRONT_MATTER``-prefixed
    sentinels so they hold their rank slots without matching any gold clause.

    Args:
        chunks: Ranked policy chunk references for a single query.

    Returns:
        Deduplicated clause IDs (and front-matter sentinels) in rank order.
    """
    ranked: list[str] = []
    seen: set[str] = set()
    sentinel_index = 0
    for chunk in chunks:
        if not chunk.clause_id:
            ranked.append(f"{FRONT_MATTER}:{sentinel_index}")
            sentinel_index += 1
            continue
        if chunk.clause_id not in seen:
            seen.add(chunk.clause_id)
            ranked.append(chunk.clause_id)
    return ranked


def page_list(chunks: Sequence[ChunkRef]) -> list[PageRef]:
    """Convert one query's ranked case chunks into deduplicated page references.

    Each chunk expands its inclusive page range ``page_start..page_end`` in
    ascending page order, and each ``(doc_id, page)`` keeps its best (earliest)
    rank within the query.

    Args:
        chunks: Ranked case chunk references for a single query.

    Returns:
        Deduplicated ``PageRef`` values in rank order.

    Raises:
        ValueError: If a chunk lacks ``doc_id`` or ``page_start``, or has
            ``page_end < page_start``.
    """
    ranked: list[PageRef] = []
    seen: set[PageRef] = set()
    for chunk in chunks:
        if chunk.doc_id is None or chunk.page_start is None:
            raise ValueError(f"case chunk requires doc_id and page_start: {chunk!r}")
        page_end = chunk.page_start if chunk.page_end is None else chunk.page_end
        if page_end < chunk.page_start:
            raise ValueError(
                f"case chunk has page_end ({page_end}) < page_start ({chunk.page_start})"
            )
        for page in range(chunk.page_start, page_end + 1):
            ref = PageRef(doc_id=chunk.doc_id, page=page)
            if ref not in seen:
                seen.add(ref)
                ranked.append(ref)
    return ranked


def round_robin[T](
    lists: Sequence[Sequence[T]],
    *,
    sentinel: Callable[[T], bool] | None = is_front_matter,
) -> list[T]:
    """Interleave per-query ranked lists by rank, skipping items already taken.

    Takes rank 1 from each list in the order given, then rank 2 from each, and
    so on. Items matched by ``sentinel`` are never deduplicated against earlier
    items (including other sentinels).

    Args:
        lists: Per-query ranked lists in query order.
        sentinel: Predicate marking items that must never be deduplicated.
            Defaults to :func:`is_front_matter`. Pass ``None`` to deduplicate
            every item.

    Returns:
        A single merged ranked list.
    """
    if not lists:
        return []
    merged: list[T] = []
    seen: set[T] = set()
    max_len = max((len(items) for items in lists), default=0)
    for rank in range(max_len):
        for items in lists:
            if rank >= len(items):
                continue
            item = items[rank]
            if sentinel is not None and sentinel(item):
                merged.append(item)
                continue
            if item not in seen:
                seen.add(item)
                merged.append(item)
    return merged
