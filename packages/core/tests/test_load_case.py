"""Unit tests for proviso_core.retrieval.load_case_chunks."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import pytest
from pinecone.models.documents.document import Document
from pinecone.models.documents.responses import (
    FetchDocumentsResponse,
    SearchDocumentsResponse,
)
from pinecone.models.vectors.responses import Pagination

from proviso_core.retrieval import (
    _MAX_FETCH_PAGES,
    CASE_FETCH_PAGE_SIZE,
    CASE_INCLUDE_FIELDS,
    SEARCH_TIMEOUT_S,
    CaseIsolationError,
    CaseLoadIncompleteError,
    load_case_chunks,
)
from proviso_core.vectorstore import TEXT_FIELD, case_namespace


@dataclass(frozen=True, slots=True)
class _FetchCall:
    namespace: str
    filter: dict[str, Any] | None
    include_fields: list[str] | None
    pagination_token: str | None
    limit: int | None
    timeout: float | None


class _FakeCaseDocuments:
    """Fake Pinecone documents client serving configured fetch pages."""

    def __init__(self, pages: Sequence[Sequence[Document]] = ()) -> None:
        self._pages = [list(page) for page in pages]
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
        raise AssertionError("load_case_chunks must use fetch(), not search()")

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
        page_index = int(pagination_token) if pagination_token is not None else 0
        if page_index >= len(self._pages):
            return FetchDocumentsResponse(documents={}, namespace=namespace)
        page_docs = self._pages[page_index]
        next_pagination = (
            Pagination(next=str(page_index + 1))
            if page_index + 1 < len(self._pages)
            else None
        )
        return FetchDocumentsResponse(
            documents={doc.id: doc for doc in page_docs},
            namespace=namespace,
            pagination=next_pagination,
        )


class _FakeCaseIndex:
    """Minimal fake satisfying ``SearchIndex`` for whole-case loading."""

    def __init__(self, pages: Sequence[Sequence[Document]] = ()) -> None:
        self.documents = _FakeCaseDocuments(pages)


def _case_doc(
    doc_record_id: str,
    *,
    case_id: str | None = "C018",
    doc_id: str = "C018-D01",
    page_start: int = 1,
    page_end: int | None = None,
    part: int | None = 1,
    parts: int = 1,
    text: str = "Sample case chunk text.",
    doc_type: str = "claim_form",
) -> Document:
    payload: dict[str, Any] = {
        "_id": doc_record_id,
        TEXT_FIELD: text,
        "doc_id": doc_id,
        "doc_type": doc_type,
        "page_start": page_start,
        "page_end": page_end if page_end is not None else page_start,
        "parts": parts,
    }
    if case_id is not None:
        payload["case_id"] = case_id
    if part is not None:
        payload["part"] = part
    return Document(payload)


def test_load_case_chunks_sends_namespace_filter_fields_and_limit() -> None:
    doc = _case_doc("C018/C018-D01#0001", case_id="C018", doc_id="C018-D01")
    fake = _FakeCaseIndex([[doc]])

    hits = load_case_chunks(index=fake, case_id="C018")

    assert len(hits) == 1
    [call] = fake.documents.fetch_calls
    assert call.namespace == case_namespace("C018")
    assert call.filter == {"case_id": {"$eq": "C018"}}
    assert call.include_fields == list(CASE_INCLUDE_FIELDS)
    assert call.pagination_token is None
    assert call.limit == CASE_FETCH_PAGE_SIZE
    assert call.timeout == SEARCH_TIMEOUT_S
    assert hits[0].rank == 1
    assert hits[0].score == 0.0


def test_load_case_chunks_follows_pagination_across_three_pages() -> None:
    page_1 = [_case_doc("C018/C018-D03#0001", doc_id="C018-D03", page_start=1)]
    page_2 = [_case_doc("C018/C018-D01#0001", doc_id="C018-D01", page_start=1)]
    page_3 = [_case_doc("C018/C018-D02#0001", doc_id="C018-D02", page_start=1)]
    fake = _FakeCaseIndex([page_1, page_2, page_3])

    hits = load_case_chunks(index=fake, case_id="C018")

    assert [call.pagination_token for call in fake.documents.fetch_calls] == [
        None,
        "1",
        "2",
    ]
    assert [hit.id for hit in hits] == [
        "C018/C018-D01#0001",
        "C018/C018-D02#0001",
        "C018/C018-D03#0001",
    ]
    assert [hit.rank for hit in hits] == [1, 2, 3]


def test_load_case_chunks_sorts_in_reading_order_across_documents_and_parts() -> None:
    docs = [
        _case_doc("C018/C018-D02#0002", doc_id="C018-D02", page_start=2, part=1),
        _case_doc("C018/C018-D01#0004", doc_id="C018-D01", page_start=2, part=2),
        _case_doc("C018/C018-D01#0002", doc_id="C018-D01", page_start=1, part=1),
        _case_doc("C018/C018-D01#0001", doc_id="C018-D01", page_start=1, part=None),
        _case_doc("C018/C018-D01#0003", doc_id="C018-D01", page_start=2, part=1),
        _case_doc("C018/C018-D02#0001b", doc_id="C018-D02", page_start=1, part=1),
        _case_doc("C018/C018-D02#0001a", doc_id="C018-D02", page_start=1, part=1),
    ]
    fake = _FakeCaseIndex([docs])

    hits = load_case_chunks(index=fake, case_id="C018")

    assert [hit.id for hit in hits] == [
        "C018/C018-D01#0001",  # D01, page 1, part None (0)
        "C018/C018-D01#0002",  # D01, page 1, part 1
        "C018/C018-D01#0003",  # D01, page 2, part 1
        "C018/C018-D01#0004",  # D01, page 2, part 2
        "C018/C018-D02#0001a",  # D02, page 1, part 1, id tie-break
        "C018/C018-D02#0001b",  # D02, page 1, part 1, id tie-break
        "C018/C018-D02#0002",  # D02, page 2, part 1
    ]
    assert [hit.rank for hit in hits] == list(range(1, 8))
    assert all(hit.score == 0.0 for hit in hits)


def test_load_case_chunks_deduplicates_records_across_pages() -> None:
    shared = _case_doc("C018/C018-D01#0002", doc_id="C018-D01", page_start=2)
    page_1 = [
        _case_doc("C018/C018-D01#0001", doc_id="C018-D01", page_start=1),
        shared,
    ]
    page_2 = [
        shared,
        _case_doc("C018/C018-D01#0003", doc_id="C018-D01", page_start=3),
    ]
    fake = _FakeCaseIndex([page_1, page_2])

    hits = load_case_chunks(index=fake, case_id="C018")

    assert [hit.id for hit in hits] == [
        "C018/C018-D01#0001",
        "C018/C018-D01#0002",
        "C018/C018-D01#0003",
    ]
    assert [hit.rank for hit in hits] == [1, 2, 3]


def test_load_case_chunks_raises_when_pagination_hits_page_cap() -> None:
    pages = [
        [_case_doc(f"C018/C018-D01#{idx:04d}", page_start=idx + 1)]
        for idx in range(_MAX_FETCH_PAGES + 1)
    ]
    fake = _FakeCaseIndex(pages)

    with pytest.raises(CaseLoadIncompleteError, match="C018"):
        load_case_chunks(index=fake, case_id="C018")

    assert len(fake.documents.fetch_calls) == _MAX_FETCH_PAGES


def test_load_case_chunks_succeeds_at_exact_page_cap_without_next_token() -> None:
    pages = [
        [_case_doc(f"C018/C018-D01#{idx:04d}", page_start=idx + 1)]
        for idx in range(_MAX_FETCH_PAGES)
    ]
    fake = _FakeCaseIndex(pages)

    hits = load_case_chunks(index=fake, case_id="C018")

    assert len(hits) == _MAX_FETCH_PAGES
    assert len(fake.documents.fetch_calls) == _MAX_FETCH_PAGES


@pytest.mark.parametrize("foreign_case_id", ["C019", "", None])
def test_load_case_chunks_raises_on_foreign_or_missing_case_id(
    foreign_case_id: str | None,
) -> None:
    docs = [
        _case_doc("C018/C018-D01#0001", case_id="C018"),
        _case_doc("C019/C019-D01#0001", case_id=foreign_case_id),
    ]
    fake = _FakeCaseIndex([docs])

    with pytest.raises(CaseIsolationError, match="C018"):
        load_case_chunks(index=fake, case_id="C018")


@pytest.mark.parametrize("bad_case_id", ["", "C0/18", "C#1", "-C018", "a" * 65])
def test_load_case_chunks_rejects_invalid_case_id_before_calling_index(
    bad_case_id: str,
) -> None:
    fake = _FakeCaseIndex()

    with pytest.raises(ValueError, match="invalid case_id"):
        load_case_chunks(index=fake, case_id=bad_case_id)

    assert fake.documents.fetch_calls == []


def test_load_case_chunks_requires_keyword_only_arguments() -> None:
    fake = _FakeCaseIndex()
    untyped = cast(Any, load_case_chunks)

    with pytest.raises(TypeError):
        untyped(fake, "C018")

    with pytest.raises(TypeError, match="case_id"):
        untyped(index=fake)

    assert fake.documents.fetch_calls == []


def test_load_case_chunks_returns_empty_list_for_empty_case() -> None:
    fake = _FakeCaseIndex([])

    hits = load_case_chunks(index=fake, case_id="C018")

    assert hits == []
    assert len(fake.documents.fetch_calls) == 1


def test_load_case_chunks_debug_log_omits_chunk_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_text = "CONFIDENTIAL-PATIENT-DIAGNOSIS-887766"
    fake = _FakeCaseIndex(
        [[_case_doc("C018/C018-D01#0001", case_id="C018", text=secret_text)]]
    )

    with caplog.at_level(logging.DEBUG, logger="proviso_core.retrieval"):
        load_case_chunks(index=fake, case_id="C018")

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    line = messages[0]
    assert "namespace=case-C018" in line
    assert "case_id=C018" in line
    assert "chunks=1" in line
    assert "elapsed_ms=" in line
    assert secret_text not in line
