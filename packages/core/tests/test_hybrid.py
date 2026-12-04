"""Unit tests for hybrid retrieval, rerank wiring, identifier boost and parent expansion."""

import logging
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pinecone.models.documents.document import Document
from pinecone.models.documents.responses import (
    FetchDocumentsResponse,
    SearchDocumentsResponse,
)
from pinecone.models.vectors.responses import Pagination

from proviso_core.fusion import RRF_K, rrf
from proviso_core.rerank import RerankCandidate, RerankError, RerankResult
from proviso_core.retrieval import (
    ALL_SIGNALS,
    CASE_INCLUDE_FIELDS,
    HYBRID_CANDIDATES,
    IDENTIFIER_BM25_WEIGHT,
    MAX_TOP_K,
    POLICY_INCLUDE_FIELDS,
    SEARCH_TIMEOUT_S,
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
    case_namespace,
    in_force_filter,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICIES_DIR = REPO_ROOT / "data" / "policies"

_TYPE_TO_SIGNAL: dict[str, Signal] = {
    "embed": "dense",
    "sparse_embed": "sparse",
    "text": "bm25",
}


@dataclass(frozen=True, slots=True)
class _SearchCall:
    namespace: str
    signal: Signal
    query: str
    top_k: int
    include_fields: list[str] | None
    filter: dict[str, Any] | None
    timeout: float | None


@dataclass(frozen=True, slots=True)
class _FetchCall:
    namespace: str
    filter: dict[str, Any] | None
    include_fields: list[str] | None
    pagination_token: str | None
    limit: int | None
    timeout: float | None


class _FakeHybridDocuments:
    """Thread-safe fake supporting per-signal search lists and paged parent fetch."""

    def __init__(
        self,
        *,
        by_signal: Mapping[Signal, Sequence[Document]] | None = None,
        parent_pages: Mapping[str, Sequence[Sequence[Document]]] | None = None,
        failing_signals: Mapping[Signal, Exception] | None = None,
    ) -> None:
        self._by_signal: dict[Signal, list[Document]] = {
            sig: list(docs) for sig, docs in (by_signal or {}).items()
        }
        self._parent_pages: dict[str, list[list[Document]]] = {
            parent_id: [list(page) for page in pages]
            for parent_id, pages in (parent_pages or {}).items()
        }
        self._failing_signals: dict[Signal, Exception] = dict(failing_signals or {})
        self._lock = threading.Lock()
        self.search_calls: list[_SearchCall] = []
        self.fetch_calls: list[_FetchCall] = []

    def search(
        self,
        *,
        namespace: str,
        score_by: Sequence[Mapping[str, Any]],
        top_k: int,
        include_fields: Sequence[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> SearchDocumentsResponse:
        clause = score_by[0]
        signal = _TYPE_TO_SIGNAL[str(clause["type"])]
        query = str(clause["query"])
        with self._lock:
            self.search_calls.append(
                _SearchCall(
                    namespace=namespace,
                    signal=signal,
                    query=query,
                    top_k=top_k,
                    include_fields=(
                        list(include_fields) if include_fields is not None else None
                    ),
                    filter=dict(filter) if filter is not None else None,
                    timeout=timeout,
                )
            )
        error = self._failing_signals.get(signal)
        if error is not None:
            raise error
        matches = list(self._by_signal.get(signal, ()))[:top_k]
        return SearchDocumentsResponse(matches=matches, namespace=namespace)

    def fetch(
        self,
        *,
        namespace: str,
        filter: Mapping[str, Any] | None = None,
        include_fields: Sequence[str] | None = None,
        pagination_token: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> FetchDocumentsResponse:
        with self._lock:
            self.fetch_calls.append(
                _FetchCall(
                    namespace=namespace,
                    filter=dict(filter) if filter is not None else None,
                    include_fields=(
                        list(include_fields) if include_fields is not None else None
                    ),
                    pagination_token=pagination_token,
                    limit=limit,
                    timeout=timeout,
                )
            )
        parent_id = _extract_clause_id(filter)
        pages = self._parent_pages.get(parent_id, []) if parent_id is not None else []
        page_index = int(pagination_token) if pagination_token is not None else 0
        if page_index >= len(pages):
            return FetchDocumentsResponse(documents={}, namespace=namespace)
        page_docs = pages[page_index]
        next_pagination = (
            Pagination(next=str(page_index + 1))
            if page_index + 1 < len(pages)
            else None
        )
        return FetchDocumentsResponse(
            documents={doc.id: doc for doc in page_docs},
            namespace=namespace,
            pagination=next_pagination,
        )


def _extract_clause_id(filter_: Mapping[str, Any] | None) -> str | None:
    if not filter_:
        return None
    and_clauses = filter_.get("$and")
    if isinstance(and_clauses, list):
        for item in and_clauses:
            if isinstance(item, Mapping) and "clause_id" in item:
                cond = item["clause_id"]
                if isinstance(cond, Mapping) and "$eq" in cond:
                    return str(cond["$eq"])
    return None


class _FakeHybridIndex:
    """Fake satisfying ``SearchIndex`` for hybrid tests."""

    def __init__(
        self,
        *,
        by_signal: Mapping[Signal, Sequence[Document]] | None = None,
        parent_pages: Mapping[str, Sequence[Sequence[Document]]] | None = None,
        failing_signals: Mapping[Signal, Exception] | None = None,
    ) -> None:
        self.documents = _FakeHybridDocuments(
            by_signal=by_signal,
            parent_pages=parent_pages,
            failing_signals=failing_signals,
        )


@dataclass(frozen=True, slots=True)
class _RerankCall:
    query: str
    candidates: list[RerankCandidate]
    top_n: int


class _FakeReranker:
    """Fake satisfying ``Reranking``."""

    def __init__(
        self,
        *,
        ranked: Sequence[tuple[str, float]] | None = None,
        cost_usd: float | None = 0.0022,
        error: Exception | None = None,
    ) -> None:
        self._ranked = list(ranked) if ranked is not None else None
        self._cost_usd = cost_usd
        self._error = error
        self.calls: list[_RerankCall] = []

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_n: int,
    ) -> RerankResult:
        self.calls.append(
            _RerankCall(query=query, candidates=list(candidates), top_n=top_n)
        )
        if self._error is not None:
            raise self._error
        if self._ranked is not None:
            ranked = self._ranked[:top_n]
        else:
            # Reverse order by default so reranking visibly changes fused order.
            ranked = [
                (cand.id, round(1.0 - idx * 0.1, 3))
                for idx, cand in enumerate(reversed(candidates[:top_n]))
            ]
        return RerankResult(
            ranked=ranked,
            cached=False,
            cost_usd=self._cost_usd,
            search_units=1,
        )


def _policy_doc(
    doc_id: str,
    *,
    score: float | None = 0.9,
    text: str = "Policy clause body.",
    clause_id: str | None = None,
    parent_id: str | None = None,
    part: int = 1,
    parts: int = 1,
) -> Document:
    data: dict[str, Any] = {
        "_id": doc_id,
        TEXT_FIELD: text,
        "product": "health",
        "version": "v2",
        "effective_from": 20241001,
        "effective_to": 99991231,
        "page_start": 3,
        "page_end": 3,
        "part": part,
        "parts": parts,
    }
    if score is not None:
        data["_score"] = score
    if clause_id is not None:
        data["clause_id"] = clause_id
    if parent_id is not None:
        data["parent_id"] = parent_id
    return Document(data)


def _case_doc(doc_id: str, *, score: float = 0.8, text: str = "Case text.") -> Document:
    return Document(
        {
            "_id": doc_id,
            "_score": score,
            TEXT_FIELD: text,
            "case_id": "C018",
            "doc_id": "C018-D01",
            "doc_type": "claim_form",
            "page_start": 1,
            "page_end": 1,
            "part": 1,
            "parts": 1,
        }
    )


def test_hybrid_search_policy_runs_all_signals_verbatim_with_in_force_filter() -> None:
    start = date(2025, 2, 10)
    raw_query = "  Clause 4.1(ii) Pre-Existing Disease  "
    d1 = _policy_doc("health:v2#0001", score=0.95, clause_id="health:v2:4.1.i")
    d2 = _policy_doc("health:v2#0002", score=0.85, clause_id="health:v2:4.1.ii")
    d3 = _policy_doc("health:v2#0003", score=0.75, clause_id="health:v2:4.2")
    index = _FakeHybridIndex(
        by_signal={
            "dense": [d1, d2],
            "sparse": [d2, d3],
            "bm25": [d2, d1],
        }
    )

    result = hybrid_search_policy(
        index,
        raw_query,
        "health",
        start,
        policies_dir=POLICIES_DIR,
        reranker=None,
        candidates=15,
        top_k=2,
        expand_parents=False,
    )

    assert isinstance(result, HybridResult)
    assert len(index.documents.search_calls) == 3
    called_signals = [call.signal for call in index.documents.search_calls]
    assert sorted(called_signals) == sorted(ALL_SIGNALS)
    for call in index.documents.search_calls:
        assert call.namespace == POLICY_NAMESPACE
        assert call.query == raw_query
        assert call.top_k == 15
        assert call.filter == in_force_filter("health", start)
        assert call.include_fields == list(POLICY_INCLUDE_FIELDS)
        assert call.timeout == SEARCH_TIMEOUT_S

    # d2 appears in all 3 lists (ranks 2, 1, 1) -> rank 1 in fused; d1 in 2 lists -> rank 2.
    assert [hit.id for hit in result.fused] == [
        "health:v2#0002",
        "health:v2#0001",
        "health:v2#0003",
    ]
    assert [hit.rank for hit in result.fused] == [1, 2, 3]
    assert [hit.id for hit in result.hits] == ["health:v2#0002", "health:v2#0001"]
    assert [hit.rank for hit in result.hits] == [1, 2]
    assert set(result.signal_hits) == set(ALL_SIGNALS)
    assert result.reranked is False
    assert result.rerank_cost_usd is None
    assert result.identifier_boost is False
    assert result.parents == {}
    assert set(result.latency_ms) == {"dense", "sparse", "bm25", "fusion", "total"}
    assert all(ms >= 0.0 for ms in result.latency_ms.values())


def test_hybrid_search_case_uses_only_case_namespace_and_never_expands_parents() -> (
    None
):
    raw_query = "  discharge summary 12/08/2025  "
    c1 = _case_doc("C018/C018-D01#0001", score=0.9)
    c2 = _case_doc("C018/C018-D02#0001", score=0.7)
    index = _FakeHybridIndex(
        by_signal={
            "dense": [c1],
            "sparse": [c2, c1],
            "bm25": [c1, c2],
        }
    )

    result = hybrid_search_case(
        index,
        raw_query,
        case_id="C018",
        reranker=None,
        candidates=12,
        top_k=2,
    )

    assert len(index.documents.search_calls) == 3
    assert index.documents.fetch_calls == []
    for call in index.documents.search_calls:
        assert call.namespace == case_namespace("C018")
        assert call.filter is None
        assert call.query == raw_query
        assert call.top_k == 12
        assert call.include_fields == list(CASE_INCLUDE_FIELDS)
    assert result.parents == {}
    assert "expansion" not in result.latency_ms
    assert "rerank" not in result.latency_ms
    assert [hit.id for hit in result.hits] == [
        "C018/C018-D01#0001",
        "C018/C018-D02#0001",
    ]


@pytest.mark.parametrize("product", ["health", "motor"])
def test_hybrid_search_policy_no_wording_in_force_makes_zero_calls(
    product: str,
) -> None:
    early_date = date(2019, 12, 31)
    index = _FakeHybridIndex()
    reranker = _FakeReranker()

    result = hybrid_search_policy(
        index,
        "waiting period",
        product,
        early_date,
        policies_dir=POLICIES_DIR,
        reranker=reranker,
    )

    assert result == NoWordingInForce(product=product, on=early_date)
    assert index.documents.search_calls == []
    assert index.documents.fetch_calls == []
    assert reranker.calls == []


def test_hybrid_rerank_on_applies_reranker_order_scores_and_cost() -> None:
    d1 = _policy_doc("health:v2#0001", text="First fused chunk")
    d2 = _policy_doc("health:v2#0002", text="Second fused chunk")
    d3 = _policy_doc("health:v2#0003", text="Third fused chunk")
    index = _FakeHybridIndex(
        by_signal={
            "dense": [d1, d2, d3],
            "sparse": [d1, d2, d3],
            "bm25": [d1, d2, d3],
        }
    )
    reranker = _FakeReranker(
        ranked=[("health:v2#0003", 0.98), ("health:v2#0001", 0.61)],
        cost_usd=0.0022,
    )

    result = hybrid_search_policy(
        index,
        "cataract surgery limit",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=reranker,
        candidates=3,
        top_k=2,
        expand_parents=False,
    )

    assert isinstance(result, HybridResult)
    assert result.reranked is True
    assert result.rerank_cost_usd == pytest.approx(0.0022)
    assert "rerank" in result.latency_ms
    assert [hit.id for hit in result.hits] == ["health:v2#0003", "health:v2#0001"]
    assert [hit.score for hit in result.hits] == [0.98, 0.61]
    assert [hit.rank for hit in result.hits] == [1, 2]
    # Fused list retains RRF order and RRF scores untouched.
    assert [hit.id for hit in result.fused] == [
        "health:v2#0001",
        "health:v2#0002",
        "health:v2#0003",
    ]
    [rcall] = reranker.calls
    assert rcall.query == "cataract surgery limit"
    assert rcall.top_n == 2
    assert rcall.candidates == [
        RerankCandidate(id="health:v2#0001", text="First fused chunk"),
        RerankCandidate(id="health:v2#0002", text="Second fused chunk"),
        RerankCandidate(id="health:v2#0003", text="Third fused chunk"),
    ]


def test_hybrid_rerank_caps_top_n_to_pool_size_and_skips_when_empty() -> None:
    d1 = _case_doc("C018/C018-D01#0001", text="Only chunk")
    index_one = _FakeHybridIndex(by_signal={"dense": [d1], "sparse": [], "bm25": []})
    reranker_one = _FakeReranker(ranked=[("C018/C018-D01#0001", 0.77)])

    res_one = hybrid_search_case(
        index_one,
        "hospital bill",
        case_id="C018",
        reranker=reranker_one,
        candidates=10,
        top_k=8,
    )
    assert res_one.reranked is True
    assert reranker_one.calls[0].top_n == 1

    index_empty = _FakeHybridIndex(by_signal={"dense": [], "sparse": [], "bm25": []})
    reranker_empty = _FakeReranker()
    res_empty = hybrid_search_case(
        index_empty,
        "hospital bill",
        case_id="C018",
        reranker=reranker_empty,
        candidates=10,
        top_k=8,
    )
    assert res_empty.hits == []
    assert res_empty.fused == []
    assert res_empty.reranked is False
    assert "rerank" not in res_empty.latency_ms
    assert reranker_empty.calls == []


def test_hybrid_rerank_error_falls_back_to_fused_and_logs_warning_without_query(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_query = "SECRET-QUERY-TOKEN-445566"
    secret_text = "SECRET-CHUNK-TEXT-778899"
    d1 = _case_doc("C018/C018-D01#0001", text=secret_text)
    d2 = _case_doc("C018/C018-D02#0001", text="Other chunk")
    index = _FakeHybridIndex(
        by_signal={
            "dense": [d1, d2],
            "sparse": [d1, d2],
            "bm25": [d1, d2],
        }
    )
    reranker = _FakeReranker(error=RerankError(f"failed for {secret_query}"))

    with caplog.at_level(logging.WARNING, logger="proviso_core.retrieval"):
        result = hybrid_search_case(
            index,
            secret_query,
            case_id="C018",
            reranker=reranker,
            candidates=5,
            top_k=2,
        )

    assert result.reranked is False
    assert result.rerank_cost_usd is None
    assert "rerank" in result.latency_ms
    assert result.hits == result.fused[:2]

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert secret_query not in msg
    assert secret_text not in msg


def test_identifier_boost_applies_only_when_enabled_and_query_has_identifiers() -> None:
    # Dense & sparse agree on "sem_top" at rank 2, while bm25 has "lex_top" at rank 1.
    # Without boost (1, 1, 1):
    #   sem_top: 1/61 + 1/61 = 2/61  >  lex_top: 1/61
    # With boost (1, 1, 2.0):
    #   sem_top: 1/62 + 1/62 = 2/62 = 0.032258...
    #   lex_top: 2/61        = 0.032786...  -> lex_top wins!
    other_d = _policy_doc("health:v2#0010", clause_id="health:v2:1")
    other_s = _policy_doc("health:v2#0011", clause_id="health:v2:2")
    sem_top = _policy_doc("health:v2#0012", clause_id="health:v2:3")
    lex_top = _policy_doc("health:v2#0013", clause_id="health:v2:4.1.ii")
    index = _FakeHybridIndex(
        by_signal={
            "dense": [other_d, sem_top],
            "sparse": [other_s, sem_top],
            "bm25": [lex_top],
        }
    )

    # 1. Boost enabled + identifier in query -> boost applied, lex_top wins.
    boosted = hybrid_search_policy(
        index,
        "What does Clause 4.1(ii) say?",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        identifier_boost=True,
        expand_parents=False,
    )
    assert isinstance(boosted, HybridResult)
    assert boosted.identifier_boost is True
    assert boosted.hits[0].id == "health:v2#0013"
    expected_scores = dict(
        rrf(
            [
                ["health:v2#0010", "health:v2#0012"],
                ["health:v2#0011", "health:v2#0012"],
                ["health:v2#0013"],
            ],
            k=RRF_K,
            weights=[1.0, 1.0, IDENTIFIER_BM25_WEIGHT],
        )
    )
    assert boosted.hits[0].score == pytest.approx(expected_scores["health:v2#0013"])

    # 2. Boost disabled + identifier in query -> boost NOT applied, sem_top wins.
    unboosted = hybrid_search_policy(
        index,
        "What does Clause 4.1(ii) say?",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        identifier_boost=False,
        expand_parents=False,
    )
    assert isinstance(unboosted, HybridResult)
    assert unboosted.identifier_boost is False
    assert unboosted.hits[0].id == "health:v2#0012"

    # 3. Boost enabled + plain natural-language query -> boost NOT applied, sem_top wins.
    no_id = hybrid_search_policy(
        index,
        "waiting period for cataract surgery with 5% co-payment on Rs 5,000",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        identifier_boost=True,
        expand_parents=False,
    )
    assert isinstance(no_id, HybridResult)
    assert no_id.identifier_boost is False
    assert no_id.hits[0].id == "health:v2#0012"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Refer to Clause 4.1 for details", ["Clause 4.1"]),
        ("Does 4.1(ii) apply here?", ["4.1(ii)"]),
        ("See 6.2.i regarding limits", ["6.2.i"]),
        ("Check Note 1 under room rent", ["Note 1"]),
        ("Breach of Condition IV voids cover", ["Condition IV"]),
        ("Under Condition 8 notice must be given", ["Condition 8"]),
        ("Applies under Exclusion (c) of the policy", ["Exclusion (c)"]),
        ("General Exception 3 excludes war", ["General Exception 3"]),
        ("Covered by Section I(B) own damage", ["Section I(B)"]),
        ("Compulsory deductible under IMT 22", ["IMT 22"]),
        ("Rejected under Code-Excl04", ["Code-Excl04"]),
        ("Claim CLM-HL-25-04217 status", ["CLM-HL-25-04217"]),
        ("Policy PGI/HLT/2025/318742 coverage", ["PGI/HLT/2025/318742"]),
        ("Admitted on 12/08/2025 for surgery", ["12/08/2025"]),
        ("Policy start date 2025-08-12", ["2025-08-12"]),
        ("Primary diagnosis S52.5 fracture", ["S52.5"]),
        ("Diabetes E11.9 pre-existing", ["E11.9"]),
        (
            "Clause 4.1(ii) for CLM-HL-25-04217 on 12/08/2025 with S52.5",
            ["Clause 4.1(ii)", "CLM-HL-25-04217", "12/08/2025", "S52.5"],
        ),
    ],
)
def test_identifier_terms_positives(query: str, expected: list[str]) -> None:
    assert identifier_terms(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "co-payment is 5% of the admissible claim",
        "hospitalisation for at least 24 hours",
        "sub-limit of Rs 5,000 per day",
        "30-day waiting period for pre-existing disease",
        "24-hour hospitalisation and 2-year cataract waiting period",
        "a medical condition I had before buying the policy",
        "what is the exclusion of cosmetic surgery?",
    ],
)
def test_identifier_terms_negatives(query: str) -> None:
    assert identifier_terms(query) == []


def test_parent_expansion_fetches_each_missing_parent_once_and_follows_pagination() -> (
    None
):
    start = date(2025, 2, 10)
    # Two final hits share missing parent "health:v2:4.1"; a third hit's parent
    # "health:v2:6" is already a final hit so must NOT be fetched.
    child_a = _policy_doc(
        "health:v2#0011",
        clause_id="health:v2:4.1.i",
        parent_id="health:v2:4.1",
        text="Child 4.1.i",
    )
    child_b = _policy_doc(
        "health:v2#0012",
        clause_id="health:v2:4.1.ii",
        parent_id="health:v2:4.1",
        text="Child 4.1.ii",
    )
    present_parent = _policy_doc(
        "health:v2#0020",
        clause_id="health:v2:6",
        parent_id=None,
        text="Parent 6 already in hits",
    )
    child_of_present = _policy_doc(
        "health:v2#0021",
        clause_id="health:v2:6.1",
        parent_id="health:v2:6",
        text="Child 6.1",
    )
    # Parent 4.1 spans two paginated fetch responses and arrives out of part order.
    parent_p2 = _policy_doc(
        "health:v2#0010",
        score=None,
        clause_id="health:v2:4.1",
        text="Parent 4.1 part 2",
        part=2,
        parts=2,
    )
    parent_p1 = _policy_doc(
        "health:v2#0009",
        score=None,
        clause_id="health:v2:4.1",
        text="Parent 4.1 part 1",
        part=1,
        parts=2,
    )

    hits_list = [child_a, child_b, present_parent, child_of_present]
    index_with = _FakeHybridIndex(
        by_signal={"dense": hits_list, "sparse": hits_list, "bm25": hits_list},
        parent_pages={"health:v2:4.1": [[parent_p2], [parent_p1]]},
    )
    index_without = _FakeHybridIndex(
        by_signal={"dense": hits_list, "sparse": hits_list, "bm25": hits_list},
        parent_pages={"health:v2:4.1": [[parent_p2], [parent_p1]]},
    )

    expanded = hybrid_search_policy(
        index_with,
        "waiting period",
        "health",
        start,
        policies_dir=POLICIES_DIR,
        reranker=None,
        top_k=4,
        candidates=10,
        expand_parents=True,
    )
    unexpanded = hybrid_search_policy(
        index_without,
        "waiting period",
        "health",
        start,
        policies_dir=POLICIES_DIR,
        reranker=None,
        top_k=4,
        candidates=10,
        expand_parents=False,
    )

    assert isinstance(expanded, HybridResult)
    assert isinstance(unexpanded, HybridResult)
    # Hits, ranks and scores are completely identical with and without expansion.
    assert expanded.hits == unexpanded.hits
    assert unexpanded.parents == {}
    assert index_without.documents.fetch_calls == []
    assert "expansion" not in unexpanded.latency_ms
    assert "expansion" in expanded.latency_ms

    # Only "health:v2:4.1" was fetched (across 2 pages); "health:v2:6" was skipped.
    assert len(index_with.documents.fetch_calls) == 2
    first_call, second_call = index_with.documents.fetch_calls
    expected_filter = {
        "$and": [
            {"clause_id": {"$eq": "health:v2:4.1"}},
            in_force_filter("health", start),
        ]
    }
    assert first_call.namespace == POLICY_NAMESPACE
    assert first_call.filter == expected_filter
    assert first_call.include_fields == list(POLICY_INCLUDE_FIELDS)
    assert first_call.pagination_token is None
    assert first_call.timeout == SEARCH_TIMEOUT_S
    assert second_call.pagination_token == "1"

    assert list(expanded.parents) == ["health:v2:4.1"]
    parent_chunks = expanded.parents["health:v2:4.1"]
    assert [chunk.id for chunk in parent_chunks] == [
        "health:v2#0009",
        "health:v2#0010",
    ]
    assert [chunk.part for chunk in parent_chunks] == [1, 2]
    assert [chunk.rank for chunk in parent_chunks] == [1, 2]


def test_parent_expansion_makes_zero_fetches_when_all_parents_already_in_hits() -> None:
    parent = _policy_doc("health:v2#0009", clause_id="health:v2:4.1")
    child = _policy_doc(
        "health:v2#0010", clause_id="health:v2:4.1.i", parent_id="health:v2:4.1"
    )
    index = _FakeHybridIndex(
        by_signal={
            "dense": [parent, child],
            "sparse": [parent, child],
            "bm25": [parent, child],
        }
    )

    result = hybrid_search_policy(
        index,
        "waiting period",
        "health",
        date(2025, 2, 10),
        policies_dir=POLICIES_DIR,
        reranker=None,
        top_k=2,
        candidates=5,
        expand_parents=True,
    )

    assert isinstance(result, HybridResult)
    assert index.documents.fetch_calls == []
    assert result.parents == {}


def test_signal_error_propagates_from_hybrid_search() -> None:
    index = _FakeHybridIndex(
        by_signal={"dense": [], "bm25": []},
        failing_signals={"sparse": RuntimeError("pinecone sparse 503")},
    )

    with pytest.raises(RuntimeError, match="pinecone sparse 503"):
        hybrid_search_policy(
            index,
            "waiting period",
            "health",
            date(2025, 2, 10),
            policies_dir=POLICIES_DIR,
            reranker=None,
        )

    with pytest.raises(RuntimeError, match="pinecone sparse 503"):
        hybrid_search_case(
            index,
            "claim form",
            case_id="C018",
            reranker=None,
        )


def test_hybrid_validation_rejects_bad_arguments_before_calling_index() -> None:
    index = _FakeHybridIndex()
    reranker = _FakeReranker()

    with pytest.raises(ValueError, match="query"):
        hybrid_search_case(index, "   ", case_id="C018", reranker=reranker)

    with pytest.raises(ValueError, match="signals"):
        hybrid_search_case(index, "claim", case_id="C018", reranker=None, signals=())

    with pytest.raises(ValueError, match="duplicate signal"):
        hybrid_search_case(
            index,
            "claim",
            case_id="C018",
            reranker=None,
            signals=("bm25", "bm25"),
        )

    with pytest.raises(ValueError, match="unknown signal"):
        hybrid_search_case(
            index,
            "claim",
            case_id="C018",
            reranker=None,
            signals=("bm25", "invalid"),  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="top_k"):
        hybrid_search_case(
            index, "claim", case_id="C018", reranker=None, candidates=5, top_k=6
        )

    with pytest.raises(ValueError, match="candidates"):
        hybrid_search_case(
            index,
            "claim",
            case_id="C018",
            reranker=None,
            candidates=MAX_TOP_K + 1,
            top_k=5,
        )

    with pytest.raises(ValueError, match="invalid case_id"):
        hybrid_search_case(index, "claim", case_id="C0/18", reranker=None)

    with pytest.raises(ValueError, match="unknown product"):
        hybrid_search_policy(
            index,
            "waiting period",
            "travel",
            date(2025, 2, 10),
            policies_dir=POLICIES_DIR,
            reranker=None,
        )

    assert HYBRID_CANDIDATES == 40
    assert index.documents.search_calls == []
    assert index.documents.fetch_calls == []
    assert reranker.calls == []


def test_hybrid_debug_log_records_counts_and_latencies_without_query_or_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_query = "CONFIDENTIAL-HYBRID-QUERY-111222"
    secret_chunk = "CONFIDENTIAL-HYBRID-CHUNK-333444"
    doc = _case_doc("C018/C018-D01#0001", text=secret_chunk)
    index = _FakeHybridIndex(by_signal={"dense": [doc], "sparse": [doc], "bm25": [doc]})

    with caplog.at_level(logging.DEBUG, logger="proviso_core.retrieval"):
        hybrid_search_case(
            index,
            secret_query,
            case_id="C018",
            reranker=None,
            candidates=5,
            top_k=1,
        )

    hybrid_lines = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("hybrid search ")
    ]
    assert len(hybrid_lines) == 1
    line = hybrid_lines[0]
    assert "namespace=case-C018" in line
    assert "fused=1" in line
    assert "hits=1" in line
    assert "fusion=" in line
    assert "total=" in line
    for record in caplog.records:
        msg = record.getMessage()
        assert secret_query not in msg
        assert secret_chunk not in msg


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("exclusion 2024-10-01", ["2024-10-01"]),
        ("Section 01/11/2025 renewal", ["01/11/2025"]),
        ("clause 4.1 from 2024-10-01", ["clause 4.1", "2024-10-01"]),
    ],
)
def test_identifier_terms_date_after_clause_keyword(
    query: str, expected: list[str]
) -> None:
    assert identifier_terms(query) == expected
