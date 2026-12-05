"""Scoped Pinecone retrieval for policy wordings and case documents.

Every read from the Pinecone document index goes through ``search_policy``,
``search_case``, ``hybrid_search_policy``, ``hybrid_search_case`` or
``load_case_chunks`` here so the two scoping rules cannot be bypassed:

1. **Policy wording version scoping:** ``search_policy`` checks the policy
   manifest for the wording in force on ``policy_start_date`` before touching
   Pinecone. If no wording was in force on that date it returns
   :class:`NoWordingInForce` without issuing a search; otherwise it queries
   :data:`POLICY_NAMESPACE` with :func:`in_force_filter`.
2. **Per-case isolation:** ``search_case`` and ``load_case_chunks`` require a
   keyword-only ``case_id`` with no default and read only that case's namespace
   (``case-{case_id}``).

Query text is forwarded verbatim without stripping, lowercasing or rewriting so
clause identifiers such as ``4.1(ii)`` reach lexical and sparse scorers intact.

Targets the ``pinecone`` Python SDK 10.x Documents API (``index.documents.search``).
Transient HTTP retries (408, 429, 5xx) are handled by the Pinecone SDK client;
this module sets an explicit per-request timeout and does not layer a second
retry loop on top.
"""

import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel, ValidationError

from proviso_core.fusion import RRF_K, rrf
from proviso_core.rerank import RerankCandidate, RerankError, RerankResult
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
HYBRID_CANDIDATES: Final = 40
IDENTIFIER_BM25_WEIGHT: Final = 2.0
ALL_SIGNALS: Final[tuple[Signal, ...]] = ("dense", "sparse", "bm25")
SEARCH_TIMEOUT_S: Final = 30.0
MANIFEST_FILE: Final = "manifest.json"
CASE_FETCH_PAGE_SIZE: Final = 100
_MAX_FETCH_PAGES: Final = 20

# Documented regex fragments for identifier_terms(), ordered most-specific first
# so compound references ("Clause 4.1(ii)") are captured whole without overlap.
CLAUSE_KEYWORDS_PATTERN: Final = (
    r"(?:General\s+Exceptions?|Sub-clauses?|Sub-sections?|Clauses?|Sections?|"
    r"Conditions?|Exclusions?|Exceptions?|Notes?|Endorsements?|IMT\.?)"
)
_CLAUSE_KEYWORDS: Final = CLAUSE_KEYWORDS_PATTERN
_CAPITALIZED_CLAUSE_KEYWORDS: Final = (
    r"(?:General\s+Exceptions?|GENERAL\s+EXCEPTIONS?|Sub-[Cc]lauses?|SUB-CLAUSES?|"
    r"Sub-[Ss]ections?|SUB-SECTIONS?|Clauses?|CLAUSES?|Sections?|SECTIONS?|"
    r"Conditions?|CONDITIONS?|Exclusions?|EXCLUSIONS?|Exceptions?|EXCEPTIONS?|"
    r"Notes?|NOTES?|Endorsements?|ENDORSEMENTS?|IMT\.?)"
)
_ROMAN_NUMERAL: Final = r"(?:X{1,3}(?:IX|IV|V?I{0,3})|IX|IV|VI{0,3}|I{1,3})"

# 1. Named clause references with numeric, parenthesized, or Roman+paren labels:
#    "Clause 4.1", "Note 1", "Condition 8", "Exclusion (c)",
#    "General Exception 3", "Section I(B)", "IMT 22". A number that runs into a date
#    ("exclusion 2024-10-01") is not a clause label, so the date pattern gets it.
_NAMED_CLAUSE_RE: Final = (
    rf"(?i:\b{_CLAUSE_KEYWORDS}\s+"
    rf"(?:\d+(?:\.\d+)*(?:\.[A-Za-z0-9]+)*(?:\([A-Za-z0-9]{{1,4}}\))*[A-Za-z]?(?![A-Za-z0-9%])(?![/-]\d)"
    rf"|(?:\([A-Za-z0-9]{{1,4}}\))+"
    rf"|{_ROMAN_NUMERAL}(?:\([A-Za-z0-9]{{1,4}}\))+))"
)
# 2. Named clause references with a bare uppercase Roman numeral:
#    "Condition IV", "Section II" (capitalized keyword avoids matching prose
#    such as "medical condition I had").
_NAMED_CLAUSE_ROMAN_RE: Final = (
    rf"\b{_CAPITALIZED_CLAUSE_KEYWORDS}\s+{_ROMAN_NUMERAL}\b"
)
# 3. Bare clause references without a keyword: "4.1(ii)", "6.2.i".
#    Requires either parenthesized sub-labels or at least two dots so plain
#    decimals like "5.5%" are not matched.
_BARE_CLAUSE_RE: Final = (
    r"(?<!\w)"
    r"(?:\d+(?:\.\d+)*(?:\([A-Za-z0-9]{1,4}\))+"
    r"|\d+\.\d+(?:\.[A-Za-z0-9]+)+(?:\([A-Za-z0-9]{1,4}\))*(?![A-Za-z0-9%]))"
)
# 4. Policy, claim and code numbers: tokens with "/" or "-" mixing letters and
#    digits, such as "CLM-HL-25-04217", "PGI/HLT/2025/318742", "Code-Excl04".
#    Excludes plain English quantity compounds like "30-day" or "24-hour".
_REF_NUMBER_RE: Final = (
    r"(?<![A-Za-z0-9/_-])"
    r"(?=[A-Za-z0-9/-]*[A-Za-z])(?=[A-Za-z0-9/-]*\d)"
    r"(?!\d+(?:st|nd|rd|th)?-[a-z]+(?![A-Za-z0-9/-]))"
    r"[A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)+"
    r"(?![A-Za-z0-9/_-])"
)
# 5. Calendar dates: ISO ("2025-08-12") and slash/dash DMY or MDY ("12/08/2025").
_DATE_RE: Final = (
    r"\b(?:"
    r"(?:19|20)\d{2}[/-](?:0[1-9]|1[0-2])[/-](?:0[1-9]|[12]\d|3[01])"
    r"|(?:(?:0?[1-9]|[12]\d|3[01])[/-](?:0?[1-9]|1[0-2])"
    r"|(?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12]\d|3[01]))[/-](?:19|20)\d{2}"
    r")\b"
)
# 6. ICD-10 diagnosis codes: "S52.5", "E11.9".
_ICD10_RE: Final = r"(?<![A-Za-z0-9])[A-Z]\d{2}\.[0-9A-Za-z]{1,4}(?![A-Za-z0-9])"

_CLAUSE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(_NAMED_CLAUSE_RE),
    re.compile(_NAMED_CLAUSE_ROMAN_RE),
    re.compile(_BARE_CLAUSE_RE),
)

_IDENTIFIER_PATTERN: Final = re.compile(
    "|".join(
        (
            _NAMED_CLAUSE_RE,
            _NAMED_CLAUSE_ROMAN_RE,
            _BARE_CLAUSE_RE,
            _REF_NUMBER_RE,
            _DATE_RE,
            _ICD10_RE,
        )
    )
)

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


class _FetchPagination(Protocol):
    """Minimal pagination shape returned inside a Pinecone fetch response."""

    @property
    def next(self) -> str | None: ...


class _FetchResponse(Protocol):
    """Minimal response shape returned by ``index.documents.fetch``."""

    @property
    def documents(self) -> Mapping[str, _SearchMatch]: ...

    @property
    def pagination(self) -> _FetchPagination | None: ...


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


class _DocumentsClient(_DocumentsSearch, Protocol):
    """Minimal document-search and fetch surface of a Pinecone index."""

    def fetch(
        self,
        *,
        namespace: str,
        filter: Mapping[str, Any] | None = None,
        include_fields: Sequence[str] | None = None,
        pagination_token: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> _FetchResponse: ...


class _SearchOnlyIndex(Protocol):
    """Index handle supporting single-signal search."""

    @property
    def documents(self) -> _DocumentsSearch: ...


class SearchIndex(_SearchOnlyIndex, Protocol):
    """Minimal index handle required by retrieval functions."""

    @property
    def documents(self) -> _DocumentsClient: ...


class Reranking(Protocol):
    """Minimal cross-encoder reranker interface used by hybrid search."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_n: int,
    ) -> RerankResult: ...


class CaseIsolationError(RuntimeError):
    """Raised when a fetched chunk's ``case_id`` metadata differs from the requested case."""


class CaseLoadIncompleteError(RuntimeError):
    """Raised when case pagination reaches the page cap and may be partial."""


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
class HybridResult:
    """Full output of a hybrid search, including intermediate lists and timing.

    Attributes:
        hits: Final ranking (ranks 1..n, at most ``top_k``).
        fused: Complete RRF-fused list (ranks 1..n, score = RRF score).
        signal_hits: Per-signal raw hit lists keyed by each signal that ran.
        reranked: Whether cross-encoder reranking succeeded for ``hits``.
        rerank_cost_usd: Cost reported by the reranker, or ``None`` if
            reranking did not run, hit cache, or reported no cost.
        identifier_boost: Whether the BM25 identifier boost was applied to this
            query.
        parents: Parent ``clause_id`` mapped to its fetched chunks (policy search
            with ``expand_parents=True`` only; empty for case search).
        latency_ms: Per-stage wall-clock latency in milliseconds (each signal
            that ran, ``"fusion"``, ``"rerank"`` if run, ``"expansion"`` if run,
            and ``"total"``).
    """

    hits: list[Hit]
    fused: list[Hit]
    signal_hits: Mapping[Signal, list[Hit]]
    reranked: bool
    rerank_cost_usd: float | None
    identifier_boost: bool
    parents: Mapping[str, list[Hit]]
    latency_ms: Mapping[str, float]


def identifier_terms(query: str) -> list[str]:
    """Extract literal identifiers from a query string as printed.

    Matches clause references (such as ``Clause 4.1``, ``4.1(ii)``, ``6.2.i``,
    ``Note 1``, ``Condition IV``, ``Exclusion (c)``, ``General Exception 3``,
    ``Section I(B)``, ``IMT 22``, ``Code-Excl04``), policy and claim numbers
    with ``/`` or ``-`` mixing letters and digits (``CLM-HL-25-04217``,
    ``PGI/HLT/2025/318742``), calendar dates (``12/08/2025``, ``2025-08-12``),
    and ICD-10 codes (``S52.5``, ``E11.9``). Plain numbers, percentages and
    currency amounts (``5%``, ``24 hours``, ``Rs 5,000``) are ignored.

    Args:
        query: Raw user or system query string.

    Returns:
        Unique matched identifier substrings in order of first appearance.
    """
    return list(
        dict.fromkeys(match.group(0) for match in _IDENTIFIER_PATTERN.finditer(query))
    )


def is_clause_reference(term: str) -> bool:
    """Return whether ``term`` fully matches a policy clause reference pattern.

    Returns ``True`` for named clause references (``Section 7.1``, ``clause 12``,
    ``IMT 22``, ``Condition IV``, ``Exclusion (c)``) and bare multi-part clause
    references (``4.1(ii)``, ``6.2.i``). Reference numbers, dates and ICD-10
    codes return ``False``.

    Args:
        term: Candidate identifier substring, typically from :func:`identifier_terms`.

    Returns:
        ``True`` if ``term`` fully matches one of the clause patterns, else ``False``.
    """
    return any(pattern.fullmatch(term) is not None for pattern in _CLAUSE_PATTERNS)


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
    index: _SearchOnlyIndex,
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
    index: _SearchOnlyIndex,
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
    hits = _run_search(
        index=index,
        namespace=namespace,
        query=query,
        signal=signal,
        top_k=top_k,
        include_fields=CASE_INCLUDE_FIELDS,
        filter_=None,
    )
    # Defence in depth, as in load_case_chunks: the namespace already scopes the search.
    for hit in hits:
        actual = hit.metadata.get("case_id")
        if actual != case_id:
            raise CaseIsolationError(
                f"chunk {hit.id!r} has case_id {actual!r}, expected {case_id!r}"
            )
    return hits


def load_case_chunks(*, index: SearchIndex, case_id: str) -> list[Hit]:
    """Load every chunk of a single case in reading order.

    Used when a case file fits under the whole-case token cap so the agent sees
    every chunk instead of relying on top-k search. Isolation is enforced both
    by scoping the fetch to ``case-{case_id}`` with a ``case_id`` filter and by
    verifying every returned chunk's ``case_id`` metadata in memory.

    Args:
        index: Pinecone index handle (or test fake).
        case_id: Case identifier, such as ``"C018"`` (keyword-only, required).

    Returns:
        Deduplicated :class:`Hit` objects sorted in reading order
        ``(doc_id, page_start, part or 0, id)`` with ``rank`` ``1..n``.
        ``score`` is ``0.0`` (from :func:`_to_hit`) because filtered fetches
        have no relevance score. Returns ``[]`` if the case has no chunks.

    Raises:
        ValueError: If ``case_id`` is invalid.
        CaseLoadIncompleteError: If pagination hits :data:`_MAX_FETCH_PAGES`
            with a next-page token still present.
        CaseIsolationError: If any fetched chunk's ``case_id`` metadata does
            not match ``case_id``.
    """
    namespace = case_namespace(case_id)
    started = time.perf_counter()
    docs, truncated = _fetch_all_pages(
        index=index,
        namespace=namespace,
        filter_={"case_id": {"$eq": case_id}},
        include_fields=CASE_INCLUDE_FIELDS,
        limit=CASE_FETCH_PAGE_SIZE,
    )
    if truncated:
        raise CaseLoadIncompleteError(
            f"case {case_id!r} exceeded fetch page cap ({_MAX_FETCH_PAGES} pages, "
            f"{len(docs)} chunks fetched)"
        )

    by_id: dict[str, Hit] = {}
    for doc in docs:
        hit = _to_hit(doc, rank=1)
        actual_case_id = hit.metadata.get("case_id")
        if actual_case_id != case_id:
            raise CaseIsolationError(
                f"chunk {hit.id!r} has case_id {actual_case_id!r}, expected {case_id!r}"
            )
        by_id.setdefault(hit.id, hit)

    ordered = sorted(
        by_id.values(),
        key=lambda hit: (
            hit.doc_id or "",
            hit.page_start if hit.page_start is not None else 0,
            hit.part or 0,
            hit.id,
        ),
    )
    hits = [replace(hit, rank=rank) for rank, hit in enumerate(ordered, start=1)]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    logger.debug(
        "load case chunks namespace=%s case_id=%s chunks=%d elapsed_ms=%.1f",
        namespace,
        case_id,
        len(hits),
        elapsed_ms,
    )
    return hits


def hybrid_search_policy(
    index: SearchIndex,
    query: str,
    product: str,
    policy_start_date: date,
    *,
    policies_dir: Path,
    reranker: Reranking | None,
    signals: Sequence[Signal] = ALL_SIGNALS,
    candidates: int = HYBRID_CANDIDATES,
    top_k: int = DEFAULT_TOP_K,
    identifier_boost: bool = False,
    expand_parents: bool = True,
) -> HybridResult | NoWordingInForce:
    """Run multi-signal hybrid search over policy wordings in force on a date.

    Checks the policy manifest before any Pinecone or reranker call and returns
    :class:`NoWordingInForce` if no wording covers ``policy_start_date``.
    Otherwise runs each requested signal in parallel with ``top_k=candidates``,
    fuses the lists with Reciprocal Rank Fusion, optionally reranks the fused
    candidate pool, and optionally fetches missing parent clauses.

    Args:
        index: Pinecone index handle (or test fake).
        query: Search query, forwarded verbatim to every signal and reranker.
        product: Product key, such as ``"health"`` or ``"motor"``.
        policy_start_date: Start date of the governing policy period.
        policies_dir: Directory containing ``manifest.json``.
        reranker: Cross-encoder reranker to score the fused candidate pool, or
            ``None`` to return the RRF ranking directly.
        signals: Non-empty sequence of unique signals to run in parallel.
        candidates: Per-signal depth and fused pool cap (``top_k..MAX_TOP_K``).
        top_k: Maximum number of final hits to return (``1..candidates``).
        identifier_boost: When ``True`` and ``query`` contains identifiers (see
            :func:`identifier_terms`), weights ``bm25`` by
            :data:`IDENTIFIER_BM25_WEIGHT` during RRF.
        expand_parents: When ``True``, fetches chunks for each distinct missing
            ``parent_id`` referenced by the final hits.

    Returns:
        :class:`HybridResult` containing final hits, fused list, per-signal
        lists, optional parent chunks and per-stage latencies, or
        :class:`NoWordingInForce` if no wording was in force on
        ``policy_start_date``.

    Raises:
        ValueError: If ``query``, ``signals``, ``candidates``, ``top_k`` or
            ``product`` fail validation.
    """
    validated_signals = _validate_hybrid_args(query, signals, candidates, top_k)

    version = wording_in_force(product, policy_start_date, policies_dir=policies_dir)
    if version is None:
        return NoWordingInForce(product=product, on=policy_start_date)

    def _search_signal(sig: Signal) -> list[Hit]:
        result = search_policy(
            index,
            query,
            product,
            policy_start_date,
            signal=sig,
            top_k=candidates,
            policies_dir=policies_dir,
        )
        if isinstance(result, NoWordingInForce):
            return []
        return result

    def _expand(hits: Sequence[Hit]) -> dict[str, list[Hit]]:
        return _expand_policy_parents(
            index=index,
            hits=hits,
            product=product,
            policy_start_date=policy_start_date,
        )

    return _run_hybrid(
        namespace=POLICY_NAMESPACE,
        query=query,
        signals=validated_signals,
        candidates=candidates,
        top_k=top_k,
        reranker=reranker,
        identifier_boost=identifier_boost,
        search_fn=_search_signal,
        expand_fn=_expand if expand_parents else None,
    )


def hybrid_search_case(
    index: SearchIndex,
    query: str,
    *,
    case_id: str,
    reranker: Reranking | None,
    signals: Sequence[Signal] = ALL_SIGNALS,
    candidates: int = HYBRID_CANDIDATES,
    top_k: int = DEFAULT_TOP_K,
    identifier_boost: bool = False,
) -> HybridResult:
    """Run multi-signal hybrid search over one case's namespace.

    ``case_id`` is keyword-only with no default so callers cannot run an
    unscoped case search. Parent expansion is never run for case documents.

    Args:
        index: Pinecone index handle (or test fake).
        query: Search query, forwarded verbatim to every signal and reranker.
        case_id: Case identifier, such as ``"C018"``.
        reranker: Cross-encoder reranker to score the fused candidate pool, or
            ``None`` to return the RRF ranking directly.
        signals: Non-empty sequence of unique signals to run in parallel.
        candidates: Per-signal depth and fused pool cap (``top_k..MAX_TOP_K``).
        top_k: Maximum number of final hits to return (``1..candidates``).
        identifier_boost: When ``True`` and ``query`` contains identifiers (see
            :func:`identifier_terms`), weights ``bm25`` by
            :data:`IDENTIFIER_BM25_WEIGHT` during RRF.

    Returns:
        :class:`HybridResult` with ``parents={}``.

    Raises:
        ValueError: If ``query``, ``case_id``, ``signals``, ``candidates`` or
            ``top_k`` fail validation.
    """
    validated_signals = _validate_hybrid_args(query, signals, candidates, top_k)
    namespace = case_namespace(case_id)

    def _search_signal(sig: Signal) -> list[Hit]:
        return search_case(
            index,
            query,
            case_id=case_id,
            signal=sig,
            top_k=candidates,
        )

    return _run_hybrid(
        namespace=namespace,
        query=query,
        signals=validated_signals,
        candidates=candidates,
        top_k=top_k,
        reranker=reranker,
        identifier_boost=identifier_boost,
        search_fn=_search_signal,
        expand_fn=None,
    )


def _validate_hybrid_args(
    query: str,
    signals: Sequence[Signal],
    candidates: int,
    top_k: int,
) -> tuple[Signal, ...]:
    if not query or not query.strip():
        raise ValueError("query must not be empty or whitespace")
    if isinstance(signals, str) or not signals:
        raise ValueError("signals must be a non-empty sequence of valid signals")
    seen: set[Signal] = set()
    validated: list[Signal] = []
    for signal in signals:
        if signal not in _SIGNAL_TYPES:
            raise ValueError(f"unknown signal {signal!r}")
        if signal in seen:
            raise ValueError(f"duplicate signal {signal!r}")
        seen.add(signal)
        validated.append(signal)
    if isinstance(candidates, bool) or not 1 <= candidates <= MAX_TOP_K:
        raise ValueError(
            f"candidates must be between 1 and {MAX_TOP_K}, got {candidates!r}"
        )
    if isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}, got {top_k!r}")
    if top_k > candidates:
        raise ValueError(f"top_k ({top_k}) must not exceed candidates ({candidates})")
    return tuple(validated)


def _run_hybrid(
    *,
    namespace: str,
    query: str,
    signals: tuple[Signal, ...],
    candidates: int,
    top_k: int,
    reranker: Reranking | None,
    identifier_boost: bool,
    search_fn: Callable[[Signal], list[Hit]],
    expand_fn: Callable[[Sequence[Hit]], dict[str, list[Hit]]] | None,
) -> HybridResult:
    total_started = time.perf_counter()
    latency_ms: dict[str, float] = {}

    def _timed_search(sig: Signal) -> tuple[list[Hit], float]:
        started = time.perf_counter()
        result = search_fn(sig)
        return result, (time.perf_counter() - started) * 1000.0

    signal_hits: dict[Signal, list[Hit]] = {}
    with ThreadPoolExecutor(max_workers=len(signals)) as executor:
        futures = {sig: executor.submit(_timed_search, sig) for sig in signals}
        for sig in signals:
            hits_for_signal, sig_ms = futures[sig].result()
            signal_hits[sig] = hits_for_signal
            latency_ms[sig] = sig_ms

    fusion_started = time.perf_counter()
    boost_applied = (
        identifier_boost and "bm25" in signals and bool(identifier_terms(query))
    )
    weights = [
        IDENTIFIER_BM25_WEIGHT if (boost_applied and sig == "bm25") else 1.0
        for sig in signals
    ]
    rankings = [[hit.id for hit in signal_hits[sig]] for sig in signals]
    fused_pairs = rrf(rankings, k=RRF_K, weights=weights)

    first_hit_by_id: dict[str, Hit] = {}
    for sig in signals:
        for hit in signal_hits[sig]:
            first_hit_by_id.setdefault(hit.id, hit)

    fused = [
        replace(first_hit_by_id[doc_id], score=score, rank=rank)
        for rank, (doc_id, score) in enumerate(fused_pairs, start=1)
    ]
    pool = fused[:candidates]
    latency_ms["fusion"] = (time.perf_counter() - fusion_started) * 1000.0

    reranked = False
    rerank_cost_usd: float | None = None
    if reranker is not None and pool:
        rerank_started = time.perf_counter()
        rerank_candidates = [RerankCandidate(id=hit.id, text=hit.text) for hit in pool]
        try:
            rerank_result = reranker.rerank(
                query,
                rerank_candidates,
                top_n=min(top_k, len(pool)),
            )
        except RerankError as exc:
            latency_ms["rerank"] = (time.perf_counter() - rerank_started) * 1000.0
            logger.warning(
                "hybrid search rerank failed; falling back to fused ranking "
                "namespace=%s candidates=%d top_k=%d error_type=%s",
                namespace,
                len(pool),
                top_k,
                type(exc).__name__,
            )
            hits = fused[:top_k]
        else:
            latency_ms["rerank"] = (time.perf_counter() - rerank_started) * 1000.0
            rerank_cost_usd = rerank_result.cost_usd
            pool_by_id = {hit.id: hit for hit in pool}
            # Keep each pool id once, at its first (best) position; drop ids the
            # reranker invented.
            valid_ranked: dict[str, float] = {}
            for doc_id, score in rerank_result.ranked:
                if doc_id in pool_by_id and doc_id not in valid_ranked:
                    valid_ranked[doc_id] = score
            if valid_ranked:
                hits = [
                    replace(pool_by_id[doc_id], score=float(score), rank=rank)
                    for rank, (doc_id, score) in enumerate(
                        list(valid_ranked.items())[:top_k], start=1
                    )
                ]
                reranked = True
            else:
                logger.warning(
                    "hybrid search rerank returned no usable results; falling back "
                    "to fused ranking namespace=%s candidates=%d top_k=%d",
                    namespace,
                    len(pool),
                    top_k,
                )
                hits = fused[:top_k]
    else:
        hits = fused[:top_k]

    parents: dict[str, list[Hit]] = {}
    if expand_fn is not None:
        expansion_started = time.perf_counter()
        parents = expand_fn(hits)
        latency_ms["expansion"] = (time.perf_counter() - expansion_started) * 1000.0

    latency_ms["total"] = (time.perf_counter() - total_started) * 1000.0

    stage_timings = " ".join(f"{stage}={ms:.1f}ms" for stage, ms in latency_ms.items())
    logger.debug(
        "hybrid search namespace=%s signals=%s fused=%d hits=%d parents=%d "
        "reranked=%s identifier_boost=%s %s",
        namespace,
        ",".join(signals),
        len(fused),
        len(hits),
        len(parents),
        reranked,
        boost_applied,
        stage_timings,
    )

    return HybridResult(
        hits=hits,
        fused=fused,
        signal_hits=signal_hits,
        reranked=reranked,
        rerank_cost_usd=rerank_cost_usd,
        identifier_boost=boost_applied,
        parents=parents,
        latency_ms=latency_ms,
    )


def _expand_policy_parents(
    *,
    index: SearchIndex,
    hits: Sequence[Hit],
    product: str,
    policy_start_date: date,
) -> dict[str, list[Hit]]:
    hit_clause_ids = {hit.clause_id for hit in hits if hit.clause_id is not None}
    missing_parents = list(
        dict.fromkeys(
            hit.parent_id
            for hit in hits
            if hit.parent_id and hit.parent_id not in hit_clause_ids
        )
    )
    if not missing_parents:
        return {}

    version_filter = in_force_filter(product, policy_start_date)
    parents: dict[str, list[Hit]] = {}
    for parent_id in missing_parents:
        parent_filter: dict[str, Any] = {
            "$and": [
                {"clause_id": {"$eq": parent_id}},
                version_filter,
            ]
        }
        docs, truncated = _fetch_all_pages(
            index=index,
            namespace=POLICY_NAMESPACE,
            filter_=parent_filter,
            include_fields=POLICY_INCLUDE_FIELDS,
        )
        if truncated:
            logger.warning(
                "parent fetch stopped at the page cap; parent chunks may be incomplete "
                "pages=%d documents=%d",
                _MAX_FETCH_PAGES,
                len(docs),
            )
        if not docs:
            continue
        raw_hits = [_to_hit(doc, rank=1) for doc in docs]
        raw_hits.sort(key=lambda hit: (hit.part if hit.part is not None else 0, hit.id))
        parents[parent_id] = [
            replace(hit, rank=rank) for rank, hit in enumerate(raw_hits, start=1)
        ]
    return parents


def _fetch_all_pages(
    *,
    index: SearchIndex,
    namespace: str,
    filter_: Mapping[str, Any] | None,
    include_fields: Sequence[str],
    limit: int | None = None,
) -> tuple[list[_SearchMatch], bool]:
    docs: list[_SearchMatch] = []
    pagination_token: str | None = None
    seen_tokens: set[str] = set()
    truncated = False
    for _ in range(_MAX_FETCH_PAGES):
        response = index.documents.fetch(
            namespace=namespace,
            filter=filter_,
            include_fields=include_fields,
            pagination_token=pagination_token,
            limit=limit,
            timeout=SEARCH_TIMEOUT_S,
        )
        docs.extend(response.documents.values())
        next_token = (
            response.pagination.next if response.pagination is not None else None
        )
        if not next_token or next_token in seen_tokens:
            break
        seen_tokens.add(next_token)
        pagination_token = next_token
    else:
        truncated = True
    return docs, truncated


def _validate_query_and_args(query: str, signal: Signal, top_k: int) -> None:
    if not query or not query.strip():
        raise ValueError("query must not be empty or whitespace")
    if isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}, got {top_k!r}")
    if signal not in _SIGNAL_TYPES:
        raise ValueError(f"unknown signal {signal!r}")


def _run_search(
    *,
    index: _SearchOnlyIndex,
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
