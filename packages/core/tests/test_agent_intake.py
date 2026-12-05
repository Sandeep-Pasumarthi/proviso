"""Unit and node tests for ``load_case``, ``build_snapshot`` and ``build_digest``."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pinecone.models.documents.document import Document
from pinecone.models.documents.responses import (
    FetchDocumentsResponse,
    SearchDocumentsResponse,
)
from pinecone.models.vectors.responses import Pagination

from proviso_core.agent.deps import AgentContext, ModelRole, SchemaT
from proviso_core.agent.nodes.intake import (
    DIGEST_PRIORITY_TYPES,
    CaseNotFoundError,
    build_digest,
    build_snapshot,
    load_case,
    to_case_chunk,
)
from proviso_core.agent.state import CaseChunk, CaseState, PolicyFacts
from proviso_core.agent.text import CHARS_PER_TOKEN, estimate_tokens
from proviso_core.config import Settings
from proviso_core.retrieval import Hit
from proviso_core.vectorstore import TEXT_FIELD


class _FakeCaseDocuments:
    """Fake Pinecone documents client serving configured fetch pages."""

    def __init__(self, pages: Sequence[Sequence[Document]] = ()) -> None:
        self._pages = [list(page) for page in pages]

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
        raise AssertionError("load_case must use fetch(), not search()")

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
        del filter, include_fields, limit, timeout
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
    """Minimal fake satisfying ``SearchIndex`` for ``load_case``."""

    def __init__(self, pages: Sequence[Sequence[Document]] = ()) -> None:
        self.documents = _FakeCaseDocuments(pages)


class _UnusedModels:
    """ModelFactory stub that fails if ``load_case`` unexpectedly calls an LLM."""

    def structured(
        self, role: ModelRole, schema: type[SchemaT]
    ) -> Runnable[Sequence[BaseMessage], SchemaT]:
        raise AssertionError(f"load_case must not call model ({role}, {schema})")


class _UnusedPolicyLookup:
    """PolicyLookup stub that fails if ``load_case`` unexpectedly invokes it."""

    async def lookup(self, *, case_id: str, stated: PolicyFacts) -> PolicyFacts:
        raise AssertionError(f"load_case must not call policy_lookup ({case_id})")


def _case_doc(
    record_id: str,
    *,
    case_id: str = "C018",
    doc_id: str = "C018-D01",
    doc_type: str = "claim_form",
    page_start: int = 1,
    page_end: int | None = None,
    part: int | None = 1,
    parts: int = 1,
    text: str = "Sample text.",
) -> Document:
    payload: dict[str, Any] = {
        "_id": record_id,
        TEXT_FIELD: text,
        "case_id": case_id,
        "doc_id": doc_id,
        "doc_type": doc_type,
        "page_start": page_start,
        "page_end": page_end if page_end is not None else page_start,
        "parts": parts,
    }
    if part is not None:
        payload["part"] = part
    return Document(payload)


def _chunk(
    chunk_id: str,
    *,
    doc_id: str = "C018-D01",
    doc_type: str | None = "claim_form",
    page_start: int = 1,
    page_end: int | None = None,
    part: int | None = 1,
    text: str = "abcd",
) -> CaseChunk:
    return CaseChunk(
        id=chunk_id,
        doc_id=doc_id,
        doc_type=doc_type,
        page_start=page_start,
        page_end=page_end if page_end is not None else page_start,
        part=part,
        text=text,
    )


def _context(
    pages: Sequence[Sequence[Document]],
    *,
    max_case_tokens: int = 100,
    digest_tokens: int = 50,
) -> AgentContext:
    settings = Settings.model_validate(
        {
            "agent_max_case_tokens": max_case_tokens,
            "agent_digest_tokens": digest_tokens,
        }
    )
    return AgentContext(
        settings=settings,
        index=_FakeCaseIndex(pages),
        reranker=None,
        models=_UnusedModels(),
        policy_lookup=_UnusedPolicyLookup(),
        clock=lambda: 0.0,
        deadline=300.0,
    )


def test_to_case_chunk_maps_hit_fields() -> None:
    hit = Hit(
        id="C018/C018-D01#0002",
        score=0.0,
        rank=1,
        text="Body text",
        clause_id=None,
        doc_id="C018-D01",
        page_start=2,
        page_end=3,
        part=1,
        parent_id=None,
        section_path=None,
        metadata={"doc_type": "policy_schedule", "parts": 2, "case_id": "C018"},
    )

    chunk = to_case_chunk(hit)

    assert chunk == CaseChunk(
        id="C018/C018-D01#0002",
        doc_id="C018-D01",
        doc_type="policy_schedule",
        page_start=2,
        page_end=3,
        part=1,
        text="Body text",
    )


@pytest.mark.parametrize(
    ("total_tokens", "cap", "expected_mode"),
    [
        (40, 50, "whole"),
        (50, 50, "whole"),
        (51, 50, "search"),
    ],
)
def test_load_case_mode_below_at_and_above_cap(
    total_tokens: int, cap: int, expected_mode: str
) -> None:
    # Split across two pages so search mode can pick a smaller digest.
    p1_tokens = 20
    p2_tokens = total_tokens - p1_tokens
    docs = [
        _case_doc(
            "C018/C018-D01#0000",
            doc_id="C018-D01",
            doc_type="policy_schedule",
            page_start=1,
            text="a" * (p1_tokens * CHARS_PER_TOKEN),
        ),
        _case_doc(
            "C018/C018-D01#0001",
            doc_id="C018-D01",
            doc_type="policy_schedule",
            page_start=2,
            text="b" * (p2_tokens * CHARS_PER_TOKEN),
        ),
    ]
    ctx = _context([docs], max_case_tokens=cap, digest_tokens=p1_tokens)

    update = asyncio.run(load_case({"case_id": "C018"}, Runtime(context=ctx)))

    assert update["case_mode"] == expected_mode
    assert update["case_tokens"] == total_tokens
    if expected_mode == "whole":
        assert len(update["case_chunks"]) == 2
        assert "case_mode:search" not in update["flags"]
    else:
        assert [c.id for c in update["case_chunks"]] == ["C018/C018-D01#0000"]
        assert "case_mode:search" in update["flags"]


def test_build_digest_priority_tiers_skips_oversized_and_returns_reading_order() -> (
    None
):
    # Build chunks across all four priority tiers plus page 3 (never picked).
    chunks = [
        _chunk(
            "C/D99#p1",
            doc_id="D99",
            doc_type="policy_schedule",
            page_start=1,
            text="a" * 40,  # 10 tokens (tier 1, rank 0)
        ),
        _chunk(
            "C/D50#p1",
            doc_id="D50",
            doc_type="complaint_letter",
            page_start=1,
            text="b" * 120,  # 30 tokens (tier 1, rank 1 -> too big for remaining 25!)
        ),
        _chunk(
            "C/D20#p1",
            doc_id="D20",
            doc_type="claim_form",
            page_start=1,
            text="c" * 40,  # 10 tokens (tier 1, rank 4 -> fits after skipping D50)
        ),
        _chunk(
            "C/D01#p1",
            doc_id="D01",
            doc_type="hospital_bill",
            page_start=1,
            text="d" * 20,  # 5 tokens (tier 2 -> fits!)
        ),
        _chunk(
            "C/D99#p2",
            doc_id="D99",
            doc_type="policy_schedule",
            page_start=2,
            text="e" * 20,  # 5 tokens (tier 3 -> fits!)
        ),
        _chunk(
            "C/D01#p2",
            doc_id="D01",
            doc_type="hospital_bill",
            page_start=2,
            text="f" * 20,  # 5 tokens (tier 4 -> fits!)
        ),
        _chunk(
            "C/D01#p3",
            doc_id="D01",
            doc_type="hospital_bill",
            page_start=3,
            text="g" * 4,  # 1 token (page 3 -> never picked)
        ),
    ]

    # Budget = 35 tokens:
    # D99#p1 (10) -> used 10
    # D50#p1 (30) -> skipped (10 + 30 > 35), never cut!
    # D20#p1 (10) -> used 20
    # D01#p1 (5)  -> used 25
    # D99#p2 (5)  -> used 30
    # D01#p2 (5)  -> used 35
    # D01#p3 (1)  -> excluded because page 3 is outside tiers 1..4
    digest = build_digest(chunks, budget_tokens=35)

    assert [c.id for c in digest] == [
        "C/D01#p1",
        "C/D01#p2",
        "C/D20#p1",
        "C/D99#p1",
        "C/D99#p2",
    ]
    assert sum(estimate_tokens(c.text) for c in digest) == 35
    # No chunk text was truncated.
    originals = {c.id: c.text for c in chunks}
    assert all(c.text == originals[c.id] for c in digest)


def test_build_digest_respects_exact_priority_type_ordering() -> None:
    # Give every priority type a page-1 chunk of 10 tokens; budget allows only 3.
    chunks = [
        _chunk(
            f"C/D0{idx}#p1",
            doc_id=f"D0{idx}",
            doc_type=doc_type,
            page_start=1,
            text="x" * 40,
        )
        for idx, doc_type in enumerate(reversed(DIGEST_PRIORITY_TYPES), start=1)
    ]

    digest = build_digest(chunks, budget_tokens=30)

    picked_types = {c.doc_type for c in digest}
    assert picked_types == {
        "policy_schedule",
        "complaint_letter",
        "decision_letter",
    }


def test_build_snapshot_fingerprint_is_stable_and_order_sensitive() -> None:
    c1 = _chunk("C018/C018-D01#0000", doc_id="C018-D01", page_start=1, text="First")
    c2 = _chunk("C018/C018-D02#0000", doc_id="C018-D02", page_start=1, text="Second")
    c2_edited = _chunk(
        "C018/C018-D02#0000", doc_id="C018-D02", page_start=1, text="Second!"
    )

    snap_a = build_snapshot([c1, c2], {})
    snap_b = build_snapshot([c1, c2], {})
    snap_reordered = build_snapshot([c2, c1], {})
    snap_edited = build_snapshot([c1, c2_edited], {})

    assert snap_a.fingerprint == snap_b.fingerprint
    assert snap_a.fingerprint != snap_reordered.fingerprint
    assert snap_a.fingerprint != snap_edited.fingerprint
    assert [doc.doc_id for doc in snap_reordered.documents] == [
        "C018-D01",
        "C018-D02",
    ]
    assert all(doc.expected_chunks is None for doc in snap_a.documents)


def test_build_snapshot_flags_page_gaps_and_missing_parts() -> None:
    chunks = [
        # D01: pages 1 and 3 present -> missing page 2; page 3 is part 1 of 2 -> missing part.
        _chunk("C018/C018-D01#0000", doc_id="C018-D01", page_start=1, part=1),
        _chunk("C018/C018-D01#0001", doc_id="C018-D01", page_start=3, part=1),
        # D02: pages 2 only -> missing page 1.
        _chunk("C018/C018-D02#0000", doc_id="C018-D02", page_start=2, part=1),
        # D03: multi-page chunk 1-2 + complete split page 3 (parts 1 and 2 of 2) -> no flags!
        _chunk(
            "C018/C018-D03#0000", doc_id="C018-D03", page_start=1, page_end=2, part=1
        ),
        _chunk("C018/C018-D03#0001", doc_id="C018-D03", page_start=3, part=1),
        _chunk("C018/C018-D03#0002", doc_id="C018-D03", page_start=3, part=2),
    ]
    parts: dict[str, int | None] = {
        "C018/C018-D01#0000": 1,
        "C018/C018-D01#0001": 2,
        "C018/C018-D02#0000": 1,
        "C018/C018-D03#0000": 1,
        "C018/C018-D03#0001": 2,
        "C018/C018-D03#0002": 2,
    }

    snapshot = build_snapshot(chunks, parts)

    assert "page_gap:C018-D01:2" in snapshot.flags
    assert "page_gap:C018-D02:1" in snapshot.flags
    assert "missing_part:C018-D01:p3" in snapshot.flags
    assert not any("C018-D03" in flag for flag in snapshot.flags)


def test_load_case_empty_raises_case_not_found() -> None:
    ctx = _context([])

    with pytest.raises(CaseNotFoundError, match="C404"):
        asyncio.run(load_case({"case_id": "C404"}, Runtime(context=ctx)))


def test_load_case_logs_counts_and_mode_without_chunk_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "CONFIDENTIAL-CLAIMANT-DIAGNOSIS-XYZ99"
    docs = [
        _case_doc(
            "C018/C018-D01#0000",
            doc_id="C018-D01",
            doc_type="policy_schedule",
            page_start=2,
            text=secret,
        )
    ]
    ctx = _context([docs], max_case_tokens=100)

    with caplog.at_level(logging.DEBUG, logger="proviso_core.agent.nodes.intake"):
        update = asyncio.run(load_case({"case_id": "C018"}, Runtime(context=ctx)))

    assert "page_gap:C018-D01:1" in update["flags"]
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.__dict__["case_id"] == "C018"
    assert record.__dict__["case_mode"] == "whole"
    assert record.__dict__["total_chunks"] == 1
    assert record.__dict__["selected_chunks"] == 1
    assert record.__dict__["case_tokens"] == estimate_tokens(secret)
    assert secret not in caplog.text
    assert all(secret not in str(v) for v in record.__dict__.values())


def test_load_case_runs_inside_langgraph_state_graph_with_context_schema() -> None:
    docs = [
        _case_doc(
            "C018/C018-D01#0000",
            doc_id="C018-D01",
            doc_type="policy_schedule",
            page_start=1,
            text="Arogya Sanjeevani schedule.",
        )
    ]
    ctx = _context([docs], max_case_tokens=100)

    builder: StateGraph[CaseState, AgentContext] = StateGraph(
        CaseState, context_schema=AgentContext
    )
    builder.add_node("load_case", load_case)
    builder.add_edge(START, "load_case")
    builder.add_edge("load_case", END)
    graph = builder.compile()

    result = asyncio.run(graph.ainvoke({"case_id": "C018"}, context=ctx))

    assert result["case_mode"] == "whole"
    assert len(result["case_chunks"]) == 1
    assert result["snapshot"].documents[0].doc_id == "C018-D01"
