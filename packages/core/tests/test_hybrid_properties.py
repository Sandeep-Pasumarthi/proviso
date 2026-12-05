"""Independent property and contract tests for hybrid retrieval (proviso_core.retrieval)."""

import logging
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from proviso_core.rerank import RerankCandidate, RerankError, RerankResult
from proviso_core.retrieval import (
    ALL_SIGNALS,
    MAX_TOP_K,
    HybridResult,
    NoWordingInForce,
    Signal,
    hybrid_search_case,
    hybrid_search_policy,
    identifier_terms,
)
from proviso_core.vectorstore import (
    POLICY_NAMESPACE,
    TEXT_FIELD,
    in_force_filter,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICIES_DIR = REPO_ROOT / "data" / "policies"

_SCORE_BY_TO_SIGNAL: dict[str, Signal] = {
    "embed": "dense",
    "sparse_embed": "sparse",
    "text": "bm25",
}


# ---------------------------------------------------------------------------
# Independent protocol-level fakes (no reliance on implementer test helpers)
# ---------------------------------------------------------------------------


class _StubMatch:
    """Minimal match satisfying the retrieval search/fetch match protocol."""

    def __init__(
        self,
        doc_id: str,
        *,
        score: float | None = 1.0,
        fields: Mapping[str, Any] | None = None,
    ) -> None:
        self._id = doc_id
        self._score = score
        self._fields: dict[str, Any] = {"_id": doc_id, **(fields or {})}
        if score is not None:
            self._fields["_score"] = score

    @property
    def id(self) -> str:
        return self._id

    @property
    def score(self) -> float | None:
        return self._score

    def to_dict(self) -> dict[str, Any]:
        return dict(self._fields)


@dataclass(frozen=True, slots=True)
class _StubSearchResponse:
    matches: Sequence[_StubMatch]


@dataclass(frozen=True, slots=True)
class _StubPagination:
    next: str | None


@dataclass(frozen=True, slots=True)
class _StubFetchResponse:
    documents: Mapping[str, _StubMatch]
    pagination: _StubPagination | None = None


@dataclass(frozen=True, slots=True)
class _SearchLogEntry:
    namespace: str
    signal: Signal
    query: str
    top_k: int
    filter: dict[str, Any] | None
    include_fields: tuple[str, ...] | None
    timeout: float | None


@dataclass(frozen=True, slots=True)
class _FetchLogEntry:
    namespace: str
    filter: dict[str, Any] | None
    include_fields: tuple[str, ...] | None
    pagination_token: str | None
    limit: int | None
    timeout: float | None


def _eval_filter(expr: Mapping[str, Any], fields: Mapping[str, Any]) -> bool:
    """Evaluate Pinecone comparison and logical filter predicates."""
    if "$and" in expr:
        clauses = expr["$and"]
        return all(_eval_filter(clause, fields) for clause in clauses)
    if "$or" in expr:
        clauses = expr["$or"]
        return any(_eval_filter(clause, fields) for clause in clauses)

    for field, condition in expr.items():
        if field not in fields:
            return False
        actual = fields[field]
        if isinstance(condition, Mapping):
            for op, expected in condition.items():
                if op == "$eq" and not (actual == expected):
                    return False
                if op == "$lte" and not (actual <= expected):
                    return False
                if op == "$gt" and not (actual > expected):
                    return False
        elif actual != condition:
            return False
    return True


class _StubDocuments:
    """Thread-safe fake documents client that evaluates filters on fetch."""

    def __init__(
        self,
        *,
        results_by_signal: Mapping[Signal, Sequence[_StubMatch]] | None = None,
        fetch_corpus: Sequence[_StubMatch] = (),
        fetch_page_size: int | None = None,
        signal_errors: Mapping[Signal, Exception] | None = None,
        search_delay_s: float = 0.0,
    ) -> None:
        self._results_by_signal: dict[Signal, list[_StubMatch]] = {
            sig: list(docs) for sig, docs in (results_by_signal or {}).items()
        }
        self._fetch_corpus: list[_StubMatch] = list(fetch_corpus)
        self._fetch_page_size = fetch_page_size
        self._signal_errors: dict[Signal, Exception] = dict(signal_errors or {})
        self._search_delay_s = search_delay_s
        self._lock = threading.Lock()
        self.search_log: list[_SearchLogEntry] = []
        self.fetch_log: list[_FetchLogEntry] = []

    def search(
        self,
        *,
        namespace: str,
        score_by: Sequence[Mapping[str, Any]],
        top_k: int,
        include_fields: Sequence[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> _StubSearchResponse:
        spec = score_by[0]
        signal = _SCORE_BY_TO_SIGNAL[str(spec["type"])]
        query = str(spec["query"])
        with self._lock:
            self.search_log.append(
                _SearchLogEntry(
                    namespace=namespace,
                    signal=signal,
                    query=query,
                    top_k=top_k,
                    filter=dict(filter) if filter is not None else None,
                    include_fields=(
                        tuple(include_fields) if include_fields is not None else None
                    ),
                    timeout=timeout,
                )
            )
        if self._search_delay_s > 0.0:
            time.sleep(self._search_delay_s)
        err = self._signal_errors.get(signal)
        if err is not None:
            raise err
        docs = self._results_by_signal.get(signal, [])[:top_k]
        return _StubSearchResponse(matches=list(docs))

    def fetch(
        self,
        *,
        namespace: str,
        filter: Mapping[str, Any] | None = None,
        include_fields: Sequence[str] | None = None,
        pagination_token: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> _StubFetchResponse:
        with self._lock:
            self.fetch_log.append(
                _FetchLogEntry(
                    namespace=namespace,
                    filter=dict(filter) if filter is not None else None,
                    include_fields=(
                        tuple(include_fields) if include_fields is not None else None
                    ),
                    pagination_token=pagination_token,
                    limit=limit,
                    timeout=timeout,
                )
            )
        matched = [
            doc
            for doc in self._fetch_corpus
            if filter is None or _eval_filter(filter, doc.to_dict())
        ]
        page_size = self._fetch_page_size
        if page_size is None:
            return _StubFetchResponse(
                documents={doc.id: doc for doc in matched},
                pagination=None,
            )
        offset = int(pagination_token.removeprefix("page-")) if pagination_token else 0
        page_docs = matched[offset : offset + page_size]
        next_offset = offset + page_size
        pagination = (
            _StubPagination(next=f"page-{next_offset}")
            if next_offset < len(matched)
            else None
        )
        return _StubFetchResponse(
            documents={doc.id: doc for doc in page_docs},
            pagination=pagination,
        )


class _StubIndex:
    """Minimal index handle satisfying SearchIndex."""

    def __init__(
        self,
        *,
        results_by_signal: Mapping[Signal, Sequence[_StubMatch]] | None = None,
        fetch_corpus: Sequence[_StubMatch] = (),
        fetch_page_size: int | None = None,
        signal_errors: Mapping[Signal, Exception] | None = None,
        search_delay_s: float = 0.0,
    ) -> None:
        self._documents = _StubDocuments(
            results_by_signal=results_by_signal,
            fetch_corpus=fetch_corpus,
            fetch_page_size=fetch_page_size,
            signal_errors=signal_errors,
            search_delay_s=search_delay_s,
        )

    @property
    def documents(self) -> _StubDocuments:
        return self._documents


@dataclass(frozen=True, slots=True)
class _RerankLogEntry:
    query: str
    candidates: tuple[RerankCandidate, ...]
    top_n: int


class _StubReranker:
    """Fake reranker satisfying the Reranking protocol."""

    def __init__(
        self,
        *,
        scripted: Sequence[tuple[str, float]] | None = None,
        cost_usd: float | None = 0.0025,
        error: Exception | None = None,
    ) -> None:
        self._scripted = list(scripted) if scripted is not None else None
        self._cost_usd = cost_usd
        self._error = error
        self.calls: list[_RerankLogEntry] = []

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_n: int,
    ) -> RerankResult:
        self.calls.append(
            _RerankLogEntry(
                query=query,
                candidates=tuple(candidates),
                top_n=top_n,
            )
        )
        if self._error is not None:
            raise self._error
        if self._scripted is not None:
            ranked = list(self._scripted)
        else:
            ranked = [
                (cand.id, 1.0 - 0.01 * idx)
                for idx, cand in enumerate(candidates[:top_n])
            ]
        return RerankResult(
            ranked=ranked,
            cached=False,
            cost_usd=self._cost_usd,
            search_units=1,
        )


def _make_policy_match(
    doc_id: str,
    *,
    score: float | None = 0.8,
    text: str = "Policy wording text.",
    clause_id: str | None = None,
    parent_id: str | None = None,
    product: str = "health",
    version: str = "v2",
    effective_from: int = 20241001,
    effective_to: int = 99991231,
    part: int = 1,
    parts: int = 1,
) -> _StubMatch:
    fields: dict[str, Any] = {
        TEXT_FIELD: text,
        "product": product,
        "version": version,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "page_start": 1,
        "page_end": 1,
        "part": part,
        "parts": parts,
    }
    if clause_id is not None:
        fields["clause_id"] = clause_id
    if parent_id is not None:
        fields["parent_id"] = parent_id
    return _StubMatch(doc_id, score=score, fields=fields)


def _make_case_match(
    doc_id: str,
    *,
    case_id: str = "C042",
    score: float = 0.8,
    text: str = "Case document text.",
) -> _StubMatch:
    return _StubMatch(
        doc_id,
        score=score,
        fields={
            TEXT_FIELD: text,
            "case_id": case_id,
            "doc_id": f"{case_id}-D01",
            "doc_type": "discharge_summary",
            "page_start": 1,
            "page_end": 1,
            "part": 1,
            "parts": 1,
        },
    )


# ---------------------------------------------------------------------------
# B. Scoping and isolation (Bullets 8-11)
# ---------------------------------------------------------------------------


def test_hybrid_search_case_scopes_every_signal_to_case_namespace_and_never_fetches() -> (
    None
):
    """Bullet 8: every signal queries case-<case_id> and no fetch call occurs."""
    d1 = _make_case_match("C042/C042-D01#0001", case_id="C042")
    d2 = _make_case_match("C042/C042-D02#0001", case_id="C042")
    index = _StubIndex(
        results_by_signal={"dense": [d1], "sparse": [d2], "bm25": [d1, d2]}
    )
    reranker = _StubReranker()

    result = hybrid_search_case(
        index,
        "hospital discharge bill",
        case_id="C042",
        reranker=reranker,
        top_k=2,
        candidates=10,
    )

    assert len(index.documents.search_log) == 3
    assert {entry.signal for entry in index.documents.search_log} == set(ALL_SIGNALS)
    for entry in index.documents.search_log:
        assert entry.namespace == "case-C042"
        assert entry.filter is None
    assert index.documents.fetch_log == []
    assert result.parents == {}


@pytest.mark.parametrize(
    ("product", "policy_start_date", "expected_version"),
    [
        ("health", date(2024, 9, 30), "v1"),
        ("health", date(2024, 10, 1), "v2"),
        ("motor", date(2025, 1, 15), "v1"),
    ],
)
def test_hybrid_search_policy_carries_in_force_filter_on_searches_and_parent_fetches(
    product: str,
    policy_start_date: date,
    expected_version: str,
) -> None:
    """Bullet 9: every search and every parent fetch enforces POLICY_NAMESPACE and in_force_filter."""
    child = _make_policy_match(
        f"{product}:{expected_version}#0002",
        clause_id=f"{product}:4.1.i",
        parent_id=f"{product}:4.1",
        product=product,
        version=expected_version,
    )
    # Populate the corpus with parents from multiple versions and products sharing
    # the same clause_id so a missing or wrong in-force filter would leak them.
    parent_corpus = [
        _make_policy_match(
            "health:v1#parent",
            score=None,
            clause_id="health:4.1",
            text="Health v1 parent",
            product="health",
            version="v1",
            effective_from=20200401,
            effective_to=20241001,
        ),
        _make_policy_match(
            "health:v2#parent",
            score=None,
            clause_id="health:4.1",
            text="Health v2 parent",
            product="health",
            version="v2",
            effective_from=20241001,
            effective_to=99991231,
        ),
        _make_policy_match(
            "motor:v1#parent",
            score=None,
            clause_id="motor:4.1",
            text="Motor v1 parent",
            product="motor",
            version="v1",
            effective_from=20200401,
            effective_to=20260801,
        ),
        _make_policy_match(
            "motor:v2#parent",
            score=None,
            clause_id="motor:4.1",
            text="Motor v2 parent",
            product="motor",
            version="v2",
            effective_from=20260801,
            effective_to=99991231,
        ),
    ]
    index = _StubIndex(
        results_by_signal={"dense": [child], "sparse": [child], "bm25": [child]},
        fetch_corpus=parent_corpus,
    )

    result = hybrid_search_policy(
        index,
        "waiting period",
        product,
        policy_start_date,
        policies_dir=POLICIES_DIR,
        reranker=None,
        top_k=2,
        candidates=10,
        expand_parents=True,
    )

    assert isinstance(result, HybridResult)
    expected_filter = in_force_filter(product, policy_start_date)

    assert len(index.documents.search_log) == 3
    for search_entry in index.documents.search_log:
        assert search_entry.namespace == POLICY_NAMESPACE
        assert search_entry.filter == expected_filter

    assert len(index.documents.fetch_log) == 1
    [fetch_entry] = index.documents.fetch_log
    assert fetch_entry.namespace == POLICY_NAMESPACE
    assert fetch_entry.filter is not None
    assert expected_filter in fetch_entry.filter.get("$and", [])

    parent_hits = result.parents[f"{product}:4.1"]
    assert [hit.id for hit in parent_hits] == [f"{product}:{expected_version}#parent"]
    assert [hit.metadata["version"] for hit in parent_hits] == [expected_version]


@pytest.mark.parametrize("product", ["health", "motor"])
def test_hybrid_search_policy_no_wording_in_force_makes_zero_calls(
    product: str,
) -> None:
    """Bullet 10: NoWordingInForce on 2019-12-31 triggers zero search, fetch or rerank calls."""
    early = date(2019, 12, 31)
    index = _StubIndex()
    reranker = _StubReranker()

    result = hybrid_search_policy(
        index,
        "waiting period",
        product,
        early,
        policies_dir=POLICIES_DIR,
        reranker=reranker,
        expand_parents=True,
    )

    assert result == NoWordingInForce(product=product, on=early)
    assert index.documents.search_log == []
    assert index.documents.fetch_log == []
    assert reranker.calls == []


@pytest.mark.parametrize("bad_case_id", ["C0/18", "", "C0#18", "-C018", "  "])
def test_hybrid_search_case_invalid_case_id_raises_before_any_call(
    bad_case_id: str,
) -> None:
    """Bullet 11: invalid case_id raises ValueError before touching index or reranker."""
    index = _StubIndex()
    reranker = _StubReranker()

    with pytest.raises(ValueError):
        hybrid_search_case(
            index,
            "hospital bill",
            case_id=bad_case_id,
            reranker=reranker,
        )

    assert index.documents.search_log == []
    assert index.documents.fetch_log == []
    assert reranker.calls == []


# ---------------------------------------------------------------------------
# C. Query handling (Bullets 12-13)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_query",
    [
        "  Clause 4.1, Note 1 ",
        "IMT 22 \u2013 compulsory deductible",
        "\u0927\u093e\u0930\u093e 4.1 waiting",
        "4.1(ii)",
    ],
)
def test_query_forwarded_byte_for_byte_to_every_signal_and_reranker(
    raw_query: str,
) -> None:
    """Bullet 12: exact query bytes reach every signal search and the reranker."""
    p_doc = _make_policy_match("health:v2#0001", text="Policy chunk")
    policy_index = _StubIndex(
        results_by_signal={"dense": [p_doc], "sparse": [p_doc], "bm25": [p_doc]}
    )
    policy_reranker = _StubReranker()

    policy_res = hybrid_search_policy(
        policy_index,
        raw_query,
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=policy_reranker,
        candidates=5,
        top_k=1,
        expand_parents=False,
    )
    assert isinstance(policy_res, HybridResult)
    assert len(policy_index.documents.search_log) == 3
    for entry in policy_index.documents.search_log:
        assert entry.query == raw_query
        assert entry.query.encode("utf-8") == raw_query.encode("utf-8")
    assert len(policy_reranker.calls) == 1
    assert policy_reranker.calls[0].query == raw_query
    assert policy_reranker.calls[0].query.encode("utf-8") == raw_query.encode("utf-8")

    c_doc = _make_case_match("C042/C042-D01#0001", text="Case chunk")
    case_index = _StubIndex(
        results_by_signal={"dense": [c_doc], "sparse": [c_doc], "bm25": [c_doc]}
    )
    case_reranker = _StubReranker()

    hybrid_search_case(
        case_index,
        raw_query,
        case_id="C042",
        reranker=case_reranker,
        candidates=5,
        top_k=1,
    )
    assert len(case_index.documents.search_log) == 3
    for entry in case_index.documents.search_log:
        assert entry.query == raw_query
        assert entry.query.encode("utf-8") == raw_query.encode("utf-8")
    assert len(case_reranker.calls) == 1
    assert case_reranker.calls[0].query == raw_query
    assert case_reranker.calls[0].query.encode("utf-8") == raw_query.encode("utf-8")


@pytest.mark.parametrize("empty_query", ["", " ", "   ", "\t\n\r"])
def test_empty_or_whitespace_query_raises_before_any_call(empty_query: str) -> None:
    """Bullet 13: empty or whitespace-only query raises ValueError before any call."""
    index = _StubIndex()
    reranker = _StubReranker()

    with pytest.raises(ValueError):
        hybrid_search_policy(
            index,
            empty_query,
            "health",
            date(2025, 2, 10),
            policies_dir=POLICIES_DIR,
            reranker=reranker,
        )
    with pytest.raises(ValueError):
        hybrid_search_case(
            index,
            empty_query,
            case_id="C042",
            reranker=reranker,
        )

    assert index.documents.search_log == []
    assert index.documents.fetch_log == []
    assert reranker.calls == []


# ---------------------------------------------------------------------------
# D. Fusion, candidates and ranks (Bullets 14-19)
# ---------------------------------------------------------------------------


def test_hits_returned_by_several_signals_appear_once_in_fused() -> None:
    """Bullet 14: documents present in multiple signals are deduplicated in fused."""
    shared_all = _make_case_match("C042/D01#0001")
    shared_two = _make_case_match("C042/D02#0001")
    only_dense = _make_case_match("C042/D03#0001")
    only_bm25 = _make_case_match("C042/D04#0001")

    index = _StubIndex(
        results_by_signal={
            "dense": [shared_all, shared_two, only_dense],
            "sparse": [shared_two, shared_all],
            "bm25": [shared_all, only_bm25],
        }
    )

    result = hybrid_search_case(
        index,
        "discharge summary",
        case_id="C042",
        reranker=None,
        candidates=10,
        top_k=4,
    )

    fused_ids = [hit.id for hit in result.fused]
    assert len(fused_ids) == len(set(fused_ids)) == 4
    assert set(fused_ids) == {
        "C042/D01#0001",
        "C042/D02#0001",
        "C042/D03#0001",
        "C042/D04#0001",
    }
    assert fused_ids[0] == "C042/D01#0001"


def test_candidates_caps_rerank_pool_to_40_out_of_120_distinct_ids() -> None:
    """Bullet 15: 3 x 40 distinct ids with candidates=40 sends exactly 40 to reranker."""
    dense_docs = [_make_case_match(f"C042/dense#{i:03d}") for i in range(40)]
    sparse_docs = [_make_case_match(f"C042/sparse#{i:03d}") for i in range(40)]
    bm25_docs = [_make_case_match(f"C042/bm25#{i:03d}") for i in range(40)]
    index = _StubIndex(
        results_by_signal={
            "dense": dense_docs,
            "sparse": sparse_docs,
            "bm25": bm25_docs,
        }
    )
    reranker = _StubReranker()

    result = hybrid_search_case(
        index,
        "surgery invoice",
        case_id="C042",
        reranker=reranker,
        candidates=40,
        top_k=8,
    )

    assert len(result.fused) == 120
    assert len(reranker.calls) == 1
    assert len(reranker.calls[0].candidates) == 40
    assert [c.id for c in reranker.calls[0].candidates] == [
        hit.id for hit in result.fused[:40]
    ]
    assert len(result.hits) == 8


def test_signals_returning_fewer_than_candidates_or_nothing_fuses_union() -> None:
    """Bullet 16: short or empty signal lists do not crash and fuse to their union."""
    d1 = _make_case_match("C042/D01#0001")
    d2 = _make_case_match("C042/D02#0001")
    d3 = _make_case_match("C042/D03#0001")
    partial_index = _StubIndex(
        results_by_signal={
            "dense": [d1, d2],
            "sparse": [d2, d3],
            "bm25": [],
        }
    )

    partial = hybrid_search_case(
        partial_index,
        "room rent",
        case_id="C042",
        reranker=None,
        candidates=40,
        top_k=8,
    )
    assert {hit.id for hit in partial.fused} == {
        "C042/D01#0001",
        "C042/D02#0001",
        "C042/D03#0001",
    }
    assert len(partial.hits) == 3

    empty_index = _StubIndex(results_by_signal={"dense": [], "sparse": [], "bm25": []})
    reranker = _StubReranker()
    empty = hybrid_search_case(
        empty_index,
        "room rent",
        case_id="C042",
        reranker=reranker,
        candidates=40,
        top_k=8,
    )
    assert empty.fused == []
    assert empty.hits == []
    assert empty.reranked is False
    assert reranker.calls == []


def test_final_hits_length_ranks_and_uniqueness() -> None:
    """Bullet 17: final hits have length <= top_k, ranks 1..n, and no duplicate ids."""
    docs = [_make_case_match(f"C042/D{i:02d}#0001") for i in range(10)]
    # Deliberately include a duplicate inside one signal list as well.
    index = _StubIndex(
        results_by_signal={
            "dense": [docs[0], docs[1], docs[0], docs[2], docs[3]],
            "sparse": [docs[2], docs[4], docs[5], docs[6]],
            "bm25": [docs[7], docs[8], docs[9], docs[0]],
        }
    )

    no_rerank = hybrid_search_case(
        index,
        "claim bill",
        case_id="C042",
        reranker=None,
        candidates=10,
        top_k=5,
    )
    assert len(no_rerank.hits) == 5
    assert [hit.rank for hit in no_rerank.hits] == [1, 2, 3, 4, 5]
    assert len({hit.id for hit in no_rerank.hits}) == len(no_rerank.hits)

    reranker = _StubReranker(
        scripted=[
            ("C042/D09#0001", 0.91),
            ("C042/D02#0001", 0.82),
            ("C042/D00#0001", 0.73),
        ]
    )
    with_rerank = hybrid_search_case(
        index,
        "claim bill",
        case_id="C042",
        reranker=reranker,
        candidates=10,
        top_k=5,
    )
    assert len(with_rerank.hits) <= 5
    assert [hit.rank for hit in with_rerank.hits] == list(
        range(1, len(with_rerank.hits) + 1)
    )
    assert len({hit.id for hit in with_rerank.hits}) == len(with_rerank.hits)


def test_final_hits_deduplicate_duplicate_ids_from_reranker() -> None:
    """Bullet 17: final hits must not contain duplicate ids even if reranker returns duplicates."""
    d1 = _make_case_match("C042/D01#0001")
    d2 = _make_case_match("C042/D02#0001")
    index = _StubIndex(
        results_by_signal={"dense": [d1, d2], "sparse": [d1, d2], "bm25": [d1, d2]}
    )
    reranker = _StubReranker(
        scripted=[
            ("C042/D01#0001", 0.95),
            ("C042/D01#0001", 0.88),
            ("C042/D02#0001", 0.72),
        ]
    )

    result = hybrid_search_case(
        index,
        "claim bill",
        case_id="C042",
        reranker=reranker,
        candidates=5,
        top_k=3,
    )

    ids = [hit.id for hit in result.hits]
    assert len(ids) == len(set(ids))
    assert ids == ["C042/D01#0001", "C042/D02#0001"]
    assert result.hits[0].score == 0.95


@pytest.mark.parametrize("scripted", [[], [("C042/D99#0001", 0.9)]])
def test_rerank_with_no_usable_ids_falls_back_to_fused_order(
    scripted: list[tuple[str, float]], caplog: pytest.LogCaptureFixture
) -> None:
    """An empty or all-unknown rerank result must not empty the final hits."""
    d1 = _make_case_match("C042/D01#0001")
    d2 = _make_case_match("C042/D02#0001")
    index = _StubIndex(
        results_by_signal={"dense": [d1, d2], "sparse": [d1, d2], "bm25": [d1, d2]}
    )

    with caplog.at_level(logging.WARNING, logger="proviso_core.retrieval"):
        result = hybrid_search_case(
            index,
            "claim bill",
            case_id="C042",
            reranker=_StubReranker(scripted=scripted),
            candidates=5,
            top_k=2,
        )

    assert result.reranked is False
    assert [hit.id for hit in result.hits] == [hit.id for hit in result.fused[:2]]
    assert any("no usable results" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    ("signals", "candidates", "top_k"),
    [
        (ALL_SIGNALS, 5, 6),
        (ALL_SIGNALS, MAX_TOP_K + 1, 5),
        (ALL_SIGNALS, 0, 1),
        (ALL_SIGNALS, 5, 0),
        ((), 10, 5),
        (("bm25", "bm25"), 10, 5),
        (("dense", "sparse", "dense"), 10, 5),
    ],
)
def test_invalid_hybrid_arguments_raise_value_error_before_any_call(
    signals: Sequence[Signal],
    candidates: int,
    top_k: int,
) -> None:
    """Bullet 18: top_k > candidates, candidates > MAX_TOP_K, empty/duplicate signals raise ValueError."""
    index = _StubIndex()
    reranker = _StubReranker()

    with pytest.raises(ValueError):
        hybrid_search_case(
            index,
            "claim bill",
            case_id="C042",
            reranker=reranker,
            signals=signals,
            candidates=candidates,
            top_k=top_k,
        )
    with pytest.raises(ValueError):
        hybrid_search_policy(
            index,
            "waiting period",
            "health",
            date(2025, 2, 10),
            policies_dir=POLICIES_DIR,
            reranker=reranker,
            signals=signals,
            candidates=candidates,
            top_k=top_k,
        )

    assert index.documents.search_log == []
    assert index.documents.fetch_log == []
    assert reranker.calls == []


def test_single_bm25_signal_only_preserves_bm25_order() -> None:
    """Bullet 19: signals=('bm25',) runs only BM25 and fused equals the BM25 order."""
    bm25_order = [
        _make_case_match("C042/D04#0001", score=9.2),
        _make_case_match("C042/D01#0001", score=7.5),
        _make_case_match("C042/D03#0001", score=4.1),
        _make_case_match("C042/D02#0001", score=1.3),
    ]
    index = _StubIndex(
        results_by_signal={
            "dense": [_make_case_match("C042/D99#0001")],
            "sparse": [_make_case_match("C042/D98#0001")],
            "bm25": bm25_order,
        }
    )

    result = hybrid_search_case(
        index,
        "exact policy code",
        case_id="C042",
        reranker=None,
        signals=("bm25",),
        candidates=10,
        top_k=4,
    )

    assert len(index.documents.search_log) == 1
    assert index.documents.search_log[0].signal == "bm25"
    assert list(result.signal_hits.keys()) == ["bm25"]
    expected_ids = [doc.id for doc in bm25_order]
    assert [hit.id for hit in result.fused] == expected_ids
    assert [hit.id for hit in result.hits] == expected_ids


# ---------------------------------------------------------------------------
# E. Reranking (Bullets 20-24)
# ---------------------------------------------------------------------------


def test_reranker_order_scores_flag_and_cost_propagate_to_hits() -> None:
    """Bullet 20: final hits follow reranker order/scores, reranked=True, cost preserved."""
    d1 = _make_policy_match("health:v2#0001", text="Chunk one")
    d2 = _make_policy_match("health:v2#0002", text="Chunk two")
    d3 = _make_policy_match("health:v2#0003", text="Chunk three")
    index = _StubIndex(
        results_by_signal={
            "dense": [d1, d2, d3],
            "sparse": [d1, d2, d3],
            "bm25": [d1, d2, d3],
        }
    )
    reranker = _StubReranker(
        scripted=[("health:v2#0003", 0.94), ("health:v2#0001", 0.52)],
        cost_usd=0.0037,
    )

    result = hybrid_search_policy(
        index,
        "room rent limit",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=reranker,
        candidates=5,
        top_k=2,
        expand_parents=False,
    )

    assert isinstance(result, HybridResult)
    assert result.reranked is True
    assert result.rerank_cost_usd == pytest.approx(0.0037)
    assert [hit.id for hit in result.hits] == ["health:v2#0003", "health:v2#0001"]
    assert [hit.score for hit in result.hits] == [0.94, 0.52]
    assert [hit.rank for hit in result.hits] == [1, 2]


def test_reranker_called_with_top_n_and_candidates_in_fused_order_with_full_text() -> (
    None
):
    """Bullet 21: reranker receives top_n=top_k and full-text candidates in fused order."""
    docs = [
        _make_policy_match(
            f"health:v2#000{i}",
            text=f"Header {i}\nFull verbatim clause body number {i} with details.",
        )
        for i in range(1, 6)
    ]
    index = _StubIndex(
        results_by_signal={
            "dense": [docs[2], docs[0], docs[4], docs[1], docs[3]],
            "sparse": [docs[2], docs[4], docs[0]],
            "bm25": [docs[4], docs[2]],
        }
    )
    reranker = _StubReranker()

    result = hybrid_search_policy(
        index,
        "cataract surgery sub-limit",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=reranker,
        candidates=10,
        top_k=3,
        expand_parents=False,
    )

    assert isinstance(result, HybridResult)
    assert len(reranker.calls) == 1
    call = reranker.calls[0]
    assert call.top_n == 3
    assert list(call.candidates) == [
        RerankCandidate(id=hit.id, text=hit.text) for hit in result.fused
    ]


def test_rerank_error_falls_back_to_fused_logs_warning_and_never_logs_query(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Bullet 22: RerankError falls back to fused, logs one WARNING, and leaks no query text."""
    secret_query = "SENSITIVE-QUERY-TOKEN-XYZ-918273"
    d1 = _make_case_match("C042/D01#0001", text="First chunk body")
    d2 = _make_case_match("C042/D02#0001", text="Second chunk body")
    d3 = _make_case_match("C042/D03#0001", text="Third chunk body")
    index = _StubIndex(
        results_by_signal={
            "dense": [d1, d2, d3],
            "sparse": [d2, d1],
            "bm25": [d2, d3],
        }
    )
    # Embed the query inside the exception message to verify even str(exc) is not logged.
    reranker = _StubReranker(error=RerankError(f"upstream failed on {secret_query}"))

    with caplog.at_level(logging.DEBUG):
        result = hybrid_search_case(
            index,
            secret_query,
            case_id="C042",
            reranker=reranker,
            candidates=5,
            top_k=2,
        )

    assert result.reranked is False
    assert result.rerank_cost_usd is None
    assert [hit.id for hit in result.hits] == [hit.id for hit in result.fused[:2]]
    assert result.hits == result.fused[:2]

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1

    for record in caplog.records:
        assert secret_query not in record.getMessage()
        assert secret_query not in str(record.msg)
        assert secret_query not in repr(record.args)
        if isinstance(record.args, tuple):
            for arg in record.args:
                assert secret_query not in str(arg)
        elif isinstance(record.args, Mapping):
            for val in record.args.values():
                assert secret_query not in str(val)


@pytest.mark.parametrize(
    "unexpected_error",
    [ValueError("bad candidate schema"), KeyError("missing key")],
)
def test_non_rerank_error_from_reranker_is_not_swallowed(
    unexpected_error: Exception,
) -> None:
    """Bullet 23: exceptions other than RerankError propagate out of hybrid search."""
    doc = _make_case_match("C042/D01#0001")
    index = _StubIndex(
        results_by_signal={"dense": [doc], "sparse": [doc], "bm25": [doc]}
    )
    reranker = _StubReranker(error=unexpected_error)

    with pytest.raises(type(unexpected_error)):
        hybrid_search_case(
            index,
            "hospital bill",
            case_id="C042",
            reranker=reranker,
            candidates=5,
            top_k=1,
        )


def test_reranker_none_returns_fused_order_and_omits_rerank_latency() -> None:
    """Bullet 24: reranker=None returns fused order, reranked=False, no 'rerank' latency key."""
    d1 = _make_case_match("C042/D01#0001")
    d2 = _make_case_match("C042/D02#0001")
    d3 = _make_case_match("C042/D03#0001")
    index = _StubIndex(
        results_by_signal={
            "dense": [d1, d2],
            "sparse": [d2, d3],
            "bm25": [d2, d1],
        }
    )

    result = hybrid_search_case(
        index,
        "discharge summary",
        case_id="C042",
        reranker=None,
        candidates=5,
        top_k=2,
    )

    assert result.reranked is False
    assert result.rerank_cost_usd is None
    assert "rerank" not in result.latency_ms
    assert result.hits == result.fused[:2]


# ---------------------------------------------------------------------------
# F. Identifier boost (Bullets 25-27)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected_terms"),
    [
        ("Clause 4.1, Note 1", ["Clause 4.1", "Note 1"]),
        ("4.1(ii)", ["4.1(ii)"]),
        ("6.2.i", ["6.2.i"]),
        ("IMT 22", ["IMT 22"]),
        ("Code-Excl04", ["Code-Excl04"]),
        ("Condition IV", ["Condition IV"]),
        ("Exclusion (c)", ["Exclusion (c)"]),
        ("Section I(B)", ["Section I(B)"]),
        ("CLM-HL-25-04217", ["CLM-HL-25-04217"]),
        ("PGI/HLT/2025/318742", ["PGI/HLT/2025/318742"]),
        ("12/08/2025", ["12/08/2025"]),
        ("2025-08-12", ["2025-08-12"]),
        ("S52.5", ["S52.5"]),
    ],
)
def test_identifier_terms_positives(query: str, expected_terms: list[str]) -> None:
    """Bullet 25: all specified identifier formats are extracted."""
    assert identifier_terms(query) == expected_terms


@pytest.mark.parametrize(
    "query",
    [
        "waiting period for illness",
        "co-payment 5% on every claim",
        "room rent Rs 5,000 per day",
        "24 consecutive hours",
        "two years",
    ],
)
def test_identifier_terms_negatives(query: str) -> None:
    """Bullet 26: plain natural-language queries with amounts/percents return []."""
    assert identifier_terms(query) == []


def test_identifier_boost_weights_bm25_only_when_enabled_and_query_has_identifier() -> (
    None
):
    """Bullet 27: BM25 rank-1 beats dense rank-1 iff boost is on and query has identifiers."""
    # Choose lexicographical IDs so dense ("doc_a") wins any unweighted tie over bm25 ("doc_z").
    dense_only = _make_policy_match("doc_a", clause_id="health:v2:1")
    bm25_only = _make_policy_match("doc_z", clause_id="health:v2:4.1.ii")
    index = _StubIndex(
        results_by_signal={
            "dense": [dense_only],
            "sparse": [],
            "bm25": [bm25_only],
        }
    )

    boosted = hybrid_search_policy(
        index,
        "Clause 4.1(ii) waiting period",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        identifier_boost=True,
        expand_parents=False,
    )
    assert isinstance(boosted, HybridResult)
    assert boosted.identifier_boost is True
    assert [hit.id for hit in boosted.hits] == ["doc_z", "doc_a"]
    assert boosted.hits[0].score > boosted.hits[1].score

    plain_with_boost = hybrid_search_policy(
        index,
        "waiting period for illness",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        identifier_boost=True,
        expand_parents=False,
    )
    assert isinstance(plain_with_boost, HybridResult)
    assert plain_with_boost.identifier_boost is False
    assert [hit.id for hit in plain_with_boost.hits] == ["doc_a", "doc_z"]
    assert plain_with_boost.hits[0].score == pytest.approx(
        plain_with_boost.hits[1].score, abs=1e-12
    )

    id_without_boost = hybrid_search_policy(
        index,
        "Clause 4.1(ii) waiting period",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        identifier_boost=False,
        expand_parents=False,
    )
    assert isinstance(id_without_boost, HybridResult)
    assert id_without_boost.identifier_boost is False
    assert [hit.id for hit in id_without_boost.hits] == ["doc_a", "doc_z"]
    assert id_without_boost.hits[0].score == pytest.approx(
        id_without_boost.hits[1].score, abs=1e-12
    )


# ---------------------------------------------------------------------------
# G. Parent expansion (Bullets 28-31)
# ---------------------------------------------------------------------------


def test_parent_expansion_fetches_missing_parent_once() -> None:
    """Bullet 28: hit with missing parent P triggers one fetch and populates parents[P]."""
    child = _make_policy_match(
        "health:v2#0011",
        clause_id="health:v2:4.1.i",
        parent_id="health:v2:4.1",
        text="Sub-clause 4.1(i)",
    )
    # Put parent in fused at rank 2 (outside top_k=1) to prove expansion checks final hits.
    parent_doc = _make_policy_match(
        "health:v2#0010",
        score=0.2,
        clause_id="health:v2:4.1",
        text="Parent clause 4.1",
    )
    index = _StubIndex(
        results_by_signal={
            "dense": [child, parent_doc],
            "sparse": [child],
            "bm25": [child],
        },
        fetch_corpus=[parent_doc],
    )

    result = hybrid_search_policy(
        index,
        "waiting period",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        candidates=5,
        top_k=1,
        expand_parents=True,
    )

    assert isinstance(result, HybridResult)
    assert len(index.documents.fetch_log) == 1
    assert list(result.parents.keys()) == ["health:v2:4.1"]
    assert [chunk.id for chunk in result.parents["health:v2:4.1"]] == ["health:v2#0010"]


def test_parent_expansion_dedupes_shared_parent_and_skips_parent_already_in_hits() -> (
    None
):
    """Bullet 29: two hits sharing parent P fetch P once; parent already in final hits is skipped."""
    child_1 = _make_policy_match(
        "health:v2#0011", clause_id="health:v2:4.1.i", parent_id="health:v2:4.1"
    )
    child_2 = _make_policy_match(
        "health:v2#0012", clause_id="health:v2:4.1.ii", parent_id="health:v2:4.1"
    )
    parent_present = _make_policy_match(
        "health:v2#0020", clause_id="health:v2:6", parent_id=None
    )
    child_of_present = _make_policy_match(
        "health:v2#0021", clause_id="health:v2:6.1", parent_id="health:v2:6"
    )
    parent_missing = _make_policy_match(
        "health:v2#0010", score=None, clause_id="health:v2:4.1", text="Parent 4.1"
    )

    all_hits = [child_1, child_2, parent_present, child_of_present]
    index = _StubIndex(
        results_by_signal={"dense": all_hits, "sparse": all_hits, "bm25": all_hits},
        fetch_corpus=[parent_missing, parent_present],
    )

    result = hybrid_search_policy(
        index,
        "exclusions",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        candidates=10,
        top_k=4,
        expand_parents=True,
    )

    assert isinstance(result, HybridResult)
    assert len(index.documents.fetch_log) == 1
    assert list(result.parents.keys()) == ["health:v2:4.1"]
    assert "health:v2:6" not in result.parents


def test_parent_expansion_does_not_modify_final_hits() -> None:
    """Bullet 30: hits (ids, order, scores, ranks) are identical with expand_parents True vs False."""
    child = _make_policy_match(
        "health:v2#0011", clause_id="health:v2:4.1.i", parent_id="health:v2:4.1"
    )
    other = _make_policy_match("health:v2#0015", clause_id="health:v2:5.2")
    parent_doc = _make_policy_match(
        "health:v2#0010", score=None, clause_id="health:v2:4.1", text="Parent 4.1"
    )

    idx_on = _StubIndex(
        results_by_signal={
            "dense": [child, other],
            "sparse": [other, child],
            "bm25": [child],
        },
        fetch_corpus=[parent_doc],
    )
    idx_off = _StubIndex(
        results_by_signal={
            "dense": [child, other],
            "sparse": [other, child],
            "bm25": [child],
        },
        fetch_corpus=[parent_doc],
    )

    res_on = hybrid_search_policy(
        idx_on,
        "waiting period",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        candidates=10,
        top_k=2,
        expand_parents=True,
    )
    res_off = hybrid_search_policy(
        idx_off,
        "waiting period",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        candidates=10,
        top_k=2,
        expand_parents=False,
    )

    assert isinstance(res_on, HybridResult)
    assert isinstance(res_off, HybridResult)
    assert res_on.hits == res_off.hits
    assert [h.id for h in res_on.hits] == [h.id for h in res_off.hits]
    assert [h.score for h in res_on.hits] == [h.score for h in res_off.hits]
    assert [h.rank for h in res_on.hits] == [h.rank for h in res_off.hits]
    assert res_off.parents == {}
    assert idx_off.documents.fetch_log == []


def test_parent_expansion_collects_chunks_across_multiple_fetch_pages() -> None:
    """Bullet 31: paginated parent fetch collects chunks from both pages."""
    child = _make_policy_match(
        "health:v2#0011", clause_id="health:v2:4.1.i", parent_id="health:v2:4.1"
    )
    # Place part 2 before part 1 in the corpus across 2 pages of size 1.
    parent_p2 = _make_policy_match(
        "health:v2#0010",
        score=None,
        clause_id="health:v2:4.1",
        text="Parent 4.1 part 2",
        part=2,
        parts=2,
    )
    parent_p1 = _make_policy_match(
        "health:v2#0009",
        score=None,
        clause_id="health:v2:4.1",
        text="Parent 4.1 part 1",
        part=1,
        parts=2,
    )
    index = _StubIndex(
        results_by_signal={"dense": [child], "sparse": [child], "bm25": [child]},
        fetch_corpus=[parent_p2, parent_p1],
        fetch_page_size=1,
    )

    result = hybrid_search_policy(
        index,
        "waiting period",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        candidates=5,
        top_k=1,
        expand_parents=True,
    )

    assert isinstance(result, HybridResult)
    assert len(index.documents.fetch_log) == 2
    assert index.documents.fetch_log[0].pagination_token is None
    assert index.documents.fetch_log[1].pagination_token == "page-1"
    parent_chunks = result.parents["health:v2:4.1"]
    assert [chunk.id for chunk in parent_chunks] == [
        "health:v2#0009",
        "health:v2#0010",
    ]
    assert [chunk.part for chunk in parent_chunks] == [1, 2]


# ---------------------------------------------------------------------------
# H. Concurrency and errors (Bullets 32-34)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("failing_signal", ["dense", "sparse", "bm25"])
def test_signal_exception_propagates_with_no_partial_result(
    failing_signal: Signal,
) -> None:
    """Bullet 32: a signal raising RuntimeError aborts the hybrid call with no partial result."""
    doc = _make_policy_match("health:v2#0001")
    index = _StubIndex(
        results_by_signal={"dense": [doc], "sparse": [doc], "bm25": [doc]},
        signal_errors={failing_signal: RuntimeError(f"{failing_signal} unavailable")},
    )

    with pytest.raises(RuntimeError, match=f"{failing_signal} unavailable"):
        hybrid_search_policy(
            index,
            "waiting period",
            "health",
            date(2025, 2, 10),
            policies_dir=POLICIES_DIR,
            reranker=None,
            expand_parents=False,
        )

    case_doc = _make_case_match("C042/C042-D01#0001", case_id="C042")
    case_index = _StubIndex(
        results_by_signal={
            "dense": [case_doc],
            "sparse": [case_doc],
            "bm25": [case_doc],
        },
        signal_errors={failing_signal: RuntimeError(f"{failing_signal} unavailable")},
    )
    with pytest.raises(RuntimeError, match=f"{failing_signal} unavailable"):
        hybrid_search_case(
            case_index,
            "hospital bill",
            case_id="C042",
            reranker=None,
        )


def test_three_signals_run_concurrently() -> None:
    """Bullet 33: three 0.2 s signal searches overlap and complete well under 0.6 s."""
    doc = _make_case_match("C042/D01#0001")
    index = _StubIndex(
        results_by_signal={"dense": [doc], "sparse": [doc], "bm25": [doc]},
        search_delay_s=0.2,
    )

    started = time.perf_counter()
    result = hybrid_search_case(
        index,
        "hospital bill",
        case_id="C042",
        reranker=None,
        candidates=5,
        top_k=1,
    )
    elapsed_s = time.perf_counter() - started

    assert len(index.documents.search_log) == 3
    assert set(result.signal_hits.keys()) == set(ALL_SIGNALS)
    # Sequential execution would take >= 0.6 s; concurrent execution takes ~0.2 s.
    assert elapsed_s < 0.5
    assert elapsed_s >= 0.18


def test_latency_ms_keys_non_negative_and_total_bounds_every_stage() -> None:
    """Bullet 34: latency_ms contains expected stage keys, all >= 0, with total >= each stage."""
    child = _make_policy_match(
        "health:v2#0011", clause_id="health:v2:4.1.i", parent_id="health:v2:4.1"
    )
    parent = _make_policy_match(
        "health:v2#0010", score=None, clause_id="health:v2:4.1", text="Parent 4.1"
    )
    index = _StubIndex(
        results_by_signal={"dense": [child], "sparse": [child], "bm25": [child]},
        fetch_corpus=[parent],
    )

    # 1. Policy without reranker and without parent expansion.
    bare = hybrid_search_policy(
        index,
        "waiting period",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        candidates=5,
        top_k=1,
        expand_parents=False,
    )
    assert isinstance(bare, HybridResult)
    assert set(bare.latency_ms.keys()) == {"dense", "sparse", "bm25", "fusion", "total"}
    assert all(val >= 0.0 for val in bare.latency_ms.values())
    for stage, val in bare.latency_ms.items():
        assert bare.latency_ms["total"] >= val, f"total < {stage}"

    # 2. Policy with reranker and parent expansion.
    full = hybrid_search_policy(
        index,
        "waiting period",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=_StubReranker(),
        candidates=5,
        top_k=1,
        expand_parents=True,
    )
    assert isinstance(full, HybridResult)
    assert set(full.latency_ms.keys()) == {
        "dense",
        "sparse",
        "bm25",
        "fusion",
        "rerank",
        "expansion",
        "total",
    }
    assert all(val >= 0.0 for val in full.latency_ms.values())
    for stage, val in full.latency_ms.items():
        assert full.latency_ms["total"] >= val, f"total < {stage}"

    # 3. Case search with reranker (no expansion), over real case chunks.
    case_doc = _make_case_match("C042/C042-D01#0001", case_id="C042")
    case_index = _StubIndex(
        results_by_signal={
            "dense": [case_doc],
            "sparse": [case_doc],
            "bm25": [case_doc],
        },
    )
    case_res = hybrid_search_case(
        case_index,
        "hospital bill",
        case_id="C042",
        reranker=_StubReranker(),
        candidates=5,
        top_k=1,
    )
    assert set(case_res.latency_ms.keys()) == {
        "dense",
        "sparse",
        "bm25",
        "fusion",
        "rerank",
        "total",
    }
    assert all(val >= 0.0 for val in case_res.latency_ms.values())
    for stage, val in case_res.latency_ms.items():
        assert case_res.latency_ms["total"] >= val, f"total < {stage}"
