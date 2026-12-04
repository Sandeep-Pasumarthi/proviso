"""Unit tests for proviso_core.retrieval using an in-memory fake Pinecone index."""

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest
from pinecone.models.documents.document import Document
from pinecone.models.documents.responses import SearchDocumentsResponse

from proviso_core.retrieval import (
    CASE_INCLUDE_FIELDS,
    DEFAULT_TOP_K,
    MAX_TOP_K,
    POLICY_INCLUDE_FIELDS,
    Hit,
    NoWordingInForce,
    Signal,
    search_case,
    search_policy,
    wording_in_force,
)
from proviso_core.vectorstore import (
    POLICY_NAMESPACE,
    TEXT_FIELD,
    case_namespace,
    in_force_filter,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICIES_DIR = REPO_ROOT / "data" / "policies"


@dataclass(frozen=True, slots=True)
class _RecordedCall:
    namespace: str
    score_by: list[dict[str, Any]]
    top_k: int
    include_fields: list[str] | None
    filter: dict[str, Any] | None
    timeout: float | None


class _FakeDocuments:
    """Records every ``documents.search`` call and returns configured matches."""

    def __init__(self, matches: Sequence[Document] = ()) -> None:
        self._matches = list(matches)
        self.calls: list[_RecordedCall] = []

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
        self.calls.append(
            _RecordedCall(
                namespace=namespace,
                score_by=[dict(clause) for clause in score_by],
                top_k=top_k,
                include_fields=list(include_fields)
                if include_fields is not None
                else None,
                filter=dict(filter) if filter is not None else None,
                timeout=timeout,
            )
        )
        return SearchDocumentsResponse(
            matches=list(self._matches),
            namespace=namespace,
        )


class _FakeIndex:
    """Minimal fake satisfying ``SearchIndex``."""

    def __init__(self, matches: Sequence[Document] = ()) -> None:
        self.documents = _FakeDocuments(matches)


@pytest.mark.parametrize(
    ("signal", "expected_type"),
    [
        ("dense", "embed"),
        ("sparse", "sparse_embed"),
        ("bm25", "text"),
    ],
)
def test_search_policy_maps_signal_and_preserves_query_verbatim(
    signal: Signal, expected_type: str
) -> None:
    fake = _FakeIndex()
    raw_query = "  Clause 4.1(ii) Pre-Existing Disease  "

    result = search_policy(
        fake,
        raw_query,
        "health",
        date(2025, 2, 10),
        signal=signal,
        policies_dir=POLICIES_DIR,
    )

    assert result == []
    [call] = fake.documents.calls
    assert call.score_by == [
        {"type": expected_type, "fields": [TEXT_FIELD], "query": raw_query}
    ]
    assert call.top_k == DEFAULT_TOP_K


@pytest.mark.parametrize(
    ("signal", "expected_type"),
    [
        ("dense", "embed"),
        ("sparse", "sparse_embed"),
        ("bm25", "text"),
    ],
)
def test_search_case_maps_signal_and_preserves_query_verbatim(
    signal: Signal, expected_type: str
) -> None:
    fake = _FakeIndex()
    raw_query = "  Policy No. 4.1(ii) Hospital Bill  "

    result = search_case(fake, raw_query, case_id="C018", signal=signal)

    assert result == []
    [call] = fake.documents.calls
    assert call.score_by == [
        {"type": expected_type, "fields": [TEXT_FIELD], "query": raw_query}
    ]
    assert call.top_k == DEFAULT_TOP_K


def test_search_policy_sends_namespace_filter_and_parses_hits() -> None:
    start = date(2025, 2, 10)
    clause_doc = Document(
        {
            "_id": "health:v2#0012",
            "_score": 0.91,
            TEXT_FIELD: "Waiting period for illness is 30 days.",
            "clause_id": "health:v2:4.1.ii",
            "title": "30-day waiting period",
            "section_path": "Exclusions > Waiting Periods > 30-day waiting period",
            "parent_id": "health:v2:4.1",
            "defined_terms": ["health:v2:3.illness"],
            "product": "health",
            "version": "v2",
            "effective_from": 20241001,
            "effective_to": 99991231,
            "page_start": 4,
            "page_end": 5,
            "part": 1,
            "parts": 2,
        }
    )
    front_matter_doc = Document(
        {
            "_id": "health:v2#0000",
            "_score": 0.42,
            TEXT_FIELD: "Arogya Sanjeevani Policy wording preamble.",
            "title": "Front matter (no clause ID)",
            "section_path": "Front matter (no clause ID)",
            "product": "health",
            "version": "v2",
            "effective_from": 20241001,
            "effective_to": 99991231,
            "page_start": 1,
            "page_end": 1,
            "part": 1,
            "parts": 1,
        }
    )
    fake = _FakeIndex([clause_doc, front_matter_doc])

    result = search_policy(
        fake,
        "initial waiting period",
        "health",
        start,
        signal="bm25",
        top_k=5,
        policies_dir=POLICIES_DIR,
    )

    assert not isinstance(result, NoWordingInForce)
    assert len(result) == 2

    [call] = fake.documents.calls
    assert call.namespace == POLICY_NAMESPACE
    assert call.filter == in_force_filter("health", start)
    assert call.include_fields == list(POLICY_INCLUDE_FIELDS)
    assert call.top_k == 5

    first, second = result
    assert first == Hit(
        id="health:v2#0012",
        score=0.91,
        rank=1,
        text="Waiting period for illness is 30 days.",
        clause_id="health:v2:4.1.ii",
        doc_id=None,
        page_start=4,
        page_end=5,
        part=1,
        parent_id="health:v2:4.1",
        section_path="Exclusions > Waiting Periods > 30-day waiting period",
        metadata={
            "title": "30-day waiting period",
            "defined_terms": ["health:v2:3.illness"],
            "product": "health",
            "version": "v2",
            "effective_from": 20241001,
            "effective_to": 99991231,
            "parts": 2,
        },
    )
    assert second.rank == 2
    assert second.clause_id is None
    assert second.parent_id is None
    assert second.metadata["version"] == "v2"
    assert second.metadata["title"] == "Front matter (no clause ID)"


@pytest.mark.parametrize("product", ["health", "motor"])
def test_search_policy_returns_no_wording_in_force_without_calling_pinecone(
    product: str,
) -> None:
    fake = _FakeIndex()
    early_date = date(2019, 12, 31)

    result = search_policy(
        fake,
        "waiting period",
        product,
        early_date,
        signal="dense",
        policies_dir=POLICIES_DIR,
    )

    assert result == NoWordingInForce(product=product, on=early_date)
    assert fake.documents.calls == []


@pytest.mark.parametrize(
    ("product", "on", "expected"),
    [
        ("health", date(2019, 12, 31), None),
        ("health", date(2020, 4, 1), "v1"),
        ("health", date(2024, 9, 30), "v1"),
        ("health", date(2024, 10, 1), "v2"),
        ("health", date(2030, 1, 1), "v2"),
        ("motor", date(2019, 12, 31), None),
        ("motor", date(2020, 4, 1), "v1"),
        ("motor", date(2026, 7, 31), "v1"),
        ("motor", date(2026, 8, 1), "v2"),
        ("motor", date(2030, 1, 1), "v2"),
    ],
)
def test_wording_in_force_manifest_boundaries(
    product: str, on: date, expected: str | None
) -> None:
    assert wording_in_force(product, on, policies_dir=POLICIES_DIR) == expected


@pytest.mark.parametrize("product", ["", "travel", "HEALTH", "home"])
def test_wording_in_force_unknown_product_raises(product: str) -> None:
    with pytest.raises(ValueError, match="unknown product"):
        wording_in_force(product, date(2025, 1, 1), policies_dir=POLICIES_DIR)


def test_wording_in_force_caches_per_resolved_path(tmp_path: Path) -> None:
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "products": {
                    "health": {
                        "versions": {
                            "v9": {
                                "effective_from": "2025-01-01",
                                "effective_to": None,
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    assert wording_in_force("health", date(2025, 6, 1), policies_dir=tmp_path) == "v9"
    # A different resolved path (the real policies dir) keeps its own cached entry.
    assert (
        wording_in_force("health", date(2025, 6, 1), policies_dir=POLICIES_DIR) == "v2"
    )
    # Deleting the temp file proves the cached value is reused for the resolved path.
    manifest_file.unlink()
    assert (
        wording_in_force("health", date(2025, 6, 1), policies_dir=tmp_path / ".")
        == "v9"
    )


def test_search_case_scopes_to_case_namespace_and_parses_hits() -> None:
    case_doc = Document(
        {
            "_id": "C018/C018-D08#0001",
            "_score": 12.5,
            TEXT_FIELD: "Hospitalisation claim submitted on 10 Feb 2025.",
            "case_id": "C018",
            "doc_id": "C018-D08",
            "doc_type": "claim_form",
            "page_start": 2,
            "page_end": 2,
            "part": 1,
            "parts": 1,
        }
    )
    fake = _FakeIndex([case_doc])

    hits = search_case(fake, "claim", case_id="C018", signal="bm25", top_k=3)

    [call] = fake.documents.calls
    assert call.namespace == case_namespace("C018")
    assert call.filter is None
    assert call.include_fields == list(CASE_INCLUDE_FIELDS)
    assert call.top_k == 3
    assert hits == [
        Hit(
            id="C018/C018-D08#0001",
            score=12.5,
            rank=1,
            text="Hospitalisation claim submitted on 10 Feb 2025.",
            clause_id=None,
            doc_id="C018-D08",
            page_start=2,
            page_end=2,
            part=1,
            parent_id=None,
            section_path=None,
            metadata={"case_id": "C018", "doc_type": "claim_form", "parts": 1},
        )
    ]


@pytest.mark.parametrize("case_id", ["", "C0/18", "C#1", "-C018", "a" * 65])
def test_search_case_rejects_invalid_case_id_before_calling_pinecone(
    case_id: str,
) -> None:
    fake = _FakeIndex()

    with pytest.raises(ValueError, match="invalid case_id"):
        search_case(fake, "claim", case_id=case_id, signal="bm25")

    assert fake.documents.calls == []


def test_search_case_requires_keyword_only_case_id() -> None:
    fake = _FakeIndex()
    untyped_search_case = cast(Any, search_case)

    with pytest.raises(TypeError, match="case_id"):
        untyped_search_case(fake, "claim", signal="bm25")

    with pytest.raises(TypeError):
        untyped_search_case(fake, "claim", "C018", signal="bm25")

    assert fake.documents.calls == []


@pytest.mark.parametrize("bad_query", ["", "   ", "\t\n"])
def test_empty_or_whitespace_query_raises_before_calling_pinecone(
    bad_query: str,
) -> None:
    fake = _FakeIndex()

    with pytest.raises(ValueError, match="query"):
        search_policy(
            fake,
            bad_query,
            "health",
            date(2025, 2, 10),
            signal="bm25",
            policies_dir=POLICIES_DIR,
        )
    with pytest.raises(ValueError, match="query"):
        search_case(fake, bad_query, case_id="C018", signal="bm25")

    assert fake.documents.calls == []


@pytest.mark.parametrize("bad_top_k", [0, -1, MAX_TOP_K + 1, True, False])
def test_invalid_top_k_raises_before_calling_pinecone(bad_top_k: int) -> None:
    fake = _FakeIndex()

    with pytest.raises(ValueError, match="top_k"):
        search_policy(
            fake,
            "waiting period",
            "health",
            date(2025, 2, 10),
            signal="bm25",
            top_k=bad_top_k,
            policies_dir=POLICIES_DIR,
        )
    with pytest.raises(ValueError, match="top_k"):
        search_case(fake, "claim", case_id="C018", signal="bm25", top_k=bad_top_k)

    assert fake.documents.calls == []


def test_debug_log_omits_query_and_chunk_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_query = "CONFIDENTIAL-QUERY-998877"
    secret_chunk = "CONFIDENTIAL-CHUNK-BODY-112233"
    fake = _FakeIndex(
        [
            Document(
                {
                    "_id": "C018/C018-D01#0001",
                    "_score": 1.0,
                    TEXT_FIELD: secret_chunk,
                    "case_id": "C018",
                    "doc_id": "C018-D01",
                }
            )
        ]
    )

    with caplog.at_level(logging.DEBUG, logger="proviso_core.retrieval"):
        search_case(fake, secret_query, case_id="C018", signal="dense", top_k=4)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    line = messages[0]
    assert "namespace=case-C018" in line
    assert "signal=dense" in line
    assert "top_k=4" in line
    assert "hits=1" in line
    assert "elapsed_ms=" in line
    assert secret_query not in line
    assert secret_chunk not in line
