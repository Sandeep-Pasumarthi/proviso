"""Scoped Pinecone retrieval for policy wordings and case documents.

Every read from the Pinecone document index goes through ``search_policy`` or
``search_case`` here so the two scoping rules cannot be bypassed:

1. **Policy wording version scoping:** ``search_policy`` checks the policy
   manifest for the wording in force on ``policy_start_date`` before touching
   Pinecone. If no wording was in force on that date it returns
   :class:`NoWordingInForce` without issuing a search; otherwise it queries
   :data:`POLICY_NAMESPACE` with :func:`in_force_filter`.
2. **Per-case isolation:** ``search_case`` requires a keyword-only ``case_id``
   with no default and queries only that case's namespace
   (``case-{case_id}``).

Query text is forwarded verbatim without stripping, lowercasing or rewriting so
clause identifiers such as ``4.1(ii)`` reach lexical and sparse scorers intact.

Targets the ``pinecone`` Python SDK 10.x Documents API (``index.documents.search``).
Transient HTTP retries (408, 429, 5xx) are handled by the Pinecone SDK client;
this module sets an explicit per-request timeout and does not layer a second
retry loop on top.
"""

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel, ValidationError

from proviso_core.vectorstore import (
    KNOWN_PRODUCTS,
    POLICY_NAMESPACE,
    TEXT_FIELD,
    case_namespace,
    in_force_filter,
)

logger = logging.getLogger(__name__)

Signal = Literal["dense", "sparse", "bm25"]

DEFAULT_TOP_K: Final = 8
MAX_TOP_K: Final = 100
SEARCH_TIMEOUT_S: Final = 30.0
MANIFEST_FILE: Final = "manifest.json"

_SIGNAL_TYPES: Final[dict[Signal, str]] = {
    "dense": "embed",
    "sparse": "sparse_embed",
    "bm25": "text",
}

POLICY_INCLUDE_FIELDS: Final[tuple[str, ...]] = (
    TEXT_FIELD,
    "clause_id",
    "title",
    "section_path",
    "parent_id",
    "defined_terms",
    "product",
    "version",
    "effective_from",
    "effective_to",
    "page_start",
    "page_end",
    "part",
    "parts",
)

CASE_INCLUDE_FIELDS: Final[tuple[str, ...]] = (
    TEXT_FIELD,
    "case_id",
    "doc_id",
    "doc_type",
    "page_start",
    "page_end",
    "part",
    "parts",
)

# Fields promoted to top-level Hit attributes (plus Pinecone's reserved keys);
# everything else returned on a document lands in Hit.metadata.
_HIT_TOP_LEVEL_KEYS: Final = frozenset(
    {
        "_id",
        "_score",
        TEXT_FIELD,
        "clause_id",
        "doc_id",
        "page_start",
        "page_end",
        "part",
        "parent_id",
        "section_path",
    }
)


class _SearchMatch(Protocol):
    """Minimal match shape returned inside a Pinecone search response."""

    @property
    def id(self) -> str: ...

    @property
    def score(self) -> float | None: ...

    def to_dict(self) -> dict[str, Any]: ...


class _SearchResponse(Protocol):
    """Minimal response shape returned by ``index.documents.search``."""

    @property
    def matches(self) -> Sequence[_SearchMatch]: ...


class _DocumentsSearch(Protocol):
    """Minimal document-search surface of a Pinecone index."""

    def search(
        self,
        *,
        namespace: str,
        score_by: Sequence[Mapping[str, Any]],
        top_k: int,
        include_fields: Sequence[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> _SearchResponse: ...


class SearchIndex(Protocol):
    """Minimal index handle required by ``search_policy`` and ``search_case``."""

    @property
    def documents(self) -> _DocumentsSearch: ...


@dataclass(frozen=True, slots=True)
class Hit:
    """One ranked chunk returned by a retrieval query.

    Attributes:
        id: Document record ID in Pinecone.
        score: Relevance score reported by the signal.
        rank: 1-based position in the returned ranking.
        text: Chunk text (header and body).
        clause_id: Catalogued clause ID for policy chunks, or ``None`` for
            front matter and case chunks.
        doc_id: Case document ID for case chunks, or ``None`` for policy chunks.
        page_start: 1-based starting page number, or ``None`` when absent.
        page_end: 1-based ending page number, or ``None`` when absent.
        part: 1-based part number when a chunk was split, or ``None``.
        parent_id: Enclosing catalogued clause ID, or ``None``.
        section_path: Breadcrumb of section titles, or ``None``.
        metadata: All remaining returned fields (such as ``version``,
            ``product``, ``title``, ``defined_terms``, ``case_id``,
            ``doc_type``, ``parts``).
    """

    id: str
    score: float
    rank: int
    text: str
    clause_id: str | None
    doc_id: str | None
    page_start: int | None
    page_end: int | None
    part: int | None
    parent_id: str | None
    section_path: str | None
    metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class NoWordingInForce:
    """Returned when no policy wording was in force on a policy start date.

    This is a domain result rather than an exception or an empty hit list:
    callers must handle it explicitly (typically by escalating the claim).

    Attributes:
        product: Product key that was checked, such as ``"health"``.
        on: Policy start date outside every wording's effective window.
    """

    product: str
    on: date


@dataclass(frozen=True, slots=True)
class _VersionWindow:
    version: str
    effective_from: date
    effective_to: date | None


class _ManifestVersionDates(BaseModel):
    effective_from: date
    effective_to: date | None


class _ManifestProduct(BaseModel):
    versions: dict[str, _ManifestVersionDates]


class _Manifest(BaseModel):
    products: dict[str, _ManifestProduct]


@lru_cache(maxsize=8)
def _load_manifest_windows(
    manifest_path: Path,
) -> dict[str, tuple[_VersionWindow, ...]]:
    """Read and parse effective date windows from ``manifest.json``, cached by path."""
    try:
        raw = manifest_path.read_text(encoding="utf-8")
        parsed = _Manifest.model_validate_json(raw)
    except (OSError, ValidationError) as e:
        raise ValueError(f"cannot read policy manifest at {manifest_path}") from e

    return {
        product: tuple(
            _VersionWindow(
                version=version,
                effective_from=dates.effective_from,
                effective_to=dates.effective_to,
            )
            for version, dates in entry.versions.items()
        )
        for product, entry in parsed.products.items()
    }


def wording_in_force(product: str, on: date, *, policies_dir: Path) -> str | None:
    """Return the wording version in force for a product on a given date.

    Matches the version whose ``effective_from <= on <= effective_to`` (or
    open-ended when ``effective_to`` is ``None``). The manifest is read and
    cached per resolved path.

    Args:
        product: Product key, such as ``"health"`` or ``"motor"``.
        on: Policy period start date.
        policies_dir: Directory containing ``manifest.json``.

    Returns:
        The version key (such as ``"v1"`` or ``"v2"``), or ``None`` if no
        wording was in force on ``on``.

    Raises:
        ValueError: If ``product`` is unknown, the manifest cannot be read, or
            multiple wordings overlap on ``on``.
    """
    if product not in KNOWN_PRODUCTS:
        raise ValueError(f"unknown product {product!r}")

    manifest_path = (policies_dir / MANIFEST_FILE).resolve()
    windows_by_product = _load_manifest_windows(manifest_path)
    windows = windows_by_product.get(product)
    if windows is None:
        raise ValueError(f"unknown product {product!r} in {manifest_path}")

    matches = [
        window.version
        for window in windows
        if window.effective_from <= on
        and (window.effective_to is None or on <= window.effective_to)
    ]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(
            f"multiple wordings in force for {product!r} on {on.isoformat()}: {matches}"
        )
    return matches[0]


def search_policy(
    index: SearchIndex,
    query: str,
    product: str,
    policy_start_date: date,
    *,
    signal: Signal,
    top_k: int = DEFAULT_TOP_K,
    policies_dir: Path,
) -> list[Hit] | NoWordingInForce:
    """Search policy wording chunks in force on ``policy_start_date``.

    Checks the manifest first so a date before any wording took effect returns
    :class:`NoWordingInForce` without calling Pinecone.

    Args:
        index: Pinecone index handle (or test fake).
        query: Search query, forwarded verbatim to Pinecone.
        product: Product key, such as ``"health"`` or ``"motor"``.
        policy_start_date: Start date of the governing policy period.
        signal: Retrieval signal (``"dense"``, ``"sparse"``, or ``"bm25"``).
        top_k: Maximum number of hits to return (1..:data:`MAX_TOP_K`).
        policies_dir: Directory containing ``manifest.json``.

    Returns:
        Ranked :class:`Hit` objects (ranks 1..n), or :class:`NoWordingInForce`
        when no wording covers ``policy_start_date``.

    Raises:
        ValueError: If ``query`` is empty/whitespace, ``top_k`` is out of
            range, ``signal`` is invalid, or ``product`` is unknown.
    """
    _validate_query_and_args(query, signal, top_k)

    version = wording_in_force(product, policy_start_date, policies_dir=policies_dir)
    if version is None:
        return NoWordingInForce(product=product, on=policy_start_date)

    return _run_search(
        index=index,
        namespace=POLICY_NAMESPACE,
        query=query,
        signal=signal,
        top_k=top_k,
        include_fields=POLICY_INCLUDE_FIELDS,
        filter_=in_force_filter(product, policy_start_date),
    )


def search_case(
    index: SearchIndex,
    query: str,
    *,
    case_id: str,
    signal: Signal,
    top_k: int = DEFAULT_TOP_K,
) -> list[Hit]:
    """Search chunks belonging to a single case.

    ``case_id`` is keyword-only with no default so a caller cannot accidentally
    run an unscoped case query.

    Args:
        index: Pinecone index handle (or test fake).
        query: Search query, forwarded verbatim to Pinecone.
        case_id: Case identifier, such as ``"C018"``.
        signal: Retrieval signal (``"dense"``, ``"sparse"``, or ``"bm25"``).
        top_k: Maximum number of hits to return (1..:data:`MAX_TOP_K`).

    Returns:
        Ranked :class:`Hit` objects (ranks 1..n) from ``case-{case_id}``.

    Raises:
        ValueError: If ``query`` is empty/whitespace, ``top_k`` is out of
            range, ``signal`` is invalid, or ``case_id`` is invalid.
    """
    _validate_query_and_args(query, signal, top_k)
    namespace = case_namespace(case_id)
    return _run_search(
        index=index,
        namespace=namespace,
        query=query,
        signal=signal,
        top_k=top_k,
        include_fields=CASE_INCLUDE_FIELDS,
        filter_=None,
    )


def _validate_query_and_args(query: str, signal: Signal, top_k: int) -> None:
    if not query or not query.strip():
        raise ValueError("query must not be empty or whitespace")
    if isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}, got {top_k!r}")
    if signal not in _SIGNAL_TYPES:
        raise ValueError(f"unknown signal {signal!r}")


def _run_search(
    *,
    index: SearchIndex,
    namespace: str,
    query: str,
    signal: Signal,
    top_k: int,
    include_fields: Sequence[str],
    filter_: Mapping[str, Any] | None,
) -> list[Hit]:
    started = time.perf_counter()
    response = index.documents.search(
        namespace=namespace,
        top_k=top_k,
        score_by=[
            {
                "type": _SIGNAL_TYPES[signal],
                "fields": [TEXT_FIELD],
                "query": query,
            }
        ],
        filter=filter_,
        include_fields=include_fields,
        timeout=SEARCH_TIMEOUT_S,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    hits = [
        _to_hit(match, rank) for rank, match in enumerate(response.matches, start=1)
    ]
    logger.debug(
        "retrieval search namespace=%s signal=%s top_k=%d hits=%d elapsed_ms=%.1f",
        namespace,
        signal,
        top_k,
        len(hits),
        elapsed_ms,
    )
    return hits


def _to_hit(match: _SearchMatch, rank: int) -> Hit:
    data = match.to_dict()
    metadata = {
        key: value for key, value in data.items() if key not in _HIT_TOP_LEVEL_KEYS
    }
    raw_text = data.get(TEXT_FIELD)
    return Hit(
        id=match.id,
        score=0.0 if match.score is None else float(match.score),
        rank=rank,
        text="" if raw_text is None else str(raw_text),
        clause_id=_optional_str(data.get("clause_id")),
        doc_id=_optional_str(data.get("doc_id")),
        page_start=_optional_int(data.get("page_start")),
        page_end=_optional_int(data.get("page_end")),
        part=_optional_int(data.get("part")),
        parent_id=_optional_str(data.get("parent_id")),
        section_path=_optional_str(data.get("section_path")),
        metadata=metadata,
    )


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return int(value)
