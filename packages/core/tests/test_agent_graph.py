"""End-to-end component tests for the compiled LangGraph workflow and ``run_case``."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langgraph.types import RetryPolicy
from pinecone.models.documents.document import Document
from pinecone.models.documents.responses import (
    FetchDocumentsResponse,
    SearchDocumentsResponse,
)

import proviso_core.agent.graph as graph_module
from proviso_core.agent.deps import AgentContext, ModelRole, SchemaT
from proviso_core.agent.facts import (
    DocumentPolicyLookup,
    ExtractedFacts,
    ExtractedValue,
)
from proviso_core.agent.nodes.intake import IssuePlan, PlannedIssue
from proviso_core.agent.nodes.investigate import ChunkGrade, GradeResult, RewriteResult
from proviso_core.agent.retry import should_retry
from proviso_core.agent.run import (
    FLAG_LIMIT_DEADLINE,
    FLAG_LIMIT_RECURSION,
    run_case,
)
from proviso_core.config import Settings
from proviso_core.vectorstore import POLICY_NAMESPACE, TEXT_FIELD, case_namespace

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICIES_DIR = REPO_ROOT / "data" / "policies"
SOPS_DIR = REPO_ROOT / "data" / "sops"

CASE_ID = "C001"
DOC1_CHUNK_ID = "C001/C001-D01#0001"
DOC2_CHUNK_ID = "C001/C001-D02#0001"
POL_CATARACT_ID = "health:v2:4.2#0001"
POL_ROOM_ID = "health:v2:4.1#0001"
POL_GENERAL_ID = "health:v2:3.1#0001"

CASE_SENTINEL = "UNQUOTED_CASE_BODY_SENTINEL_9988"
POLICY_SENTINEL = "UNQUOTED_POLICY_BODY_SENTINEL_7766"


def _make_doc(record_id: str, **fields: Any) -> Document:
    return Document({"_id": record_id, "_score": 0.9, **fields})


def _case_docs() -> list[Document]:
    return [
        _make_doc(
            DOC1_CHUNK_ID,
            **{
                TEXT_FIELD: (
                    "Policy Schedule\n"
                    "Policy Number: PGI/HLT/2025/001\n"
                    "Policyholder: Asha Devi\n"
                    "Product: Arogya Sanjeevani Policy\n"
                    "Policy Period Start: 01/01/2025\n"
                    "First Inception: 01/01/2023\n"
                    f"Notes: {CASE_SENTINEL}"
                ),
                "case_id": CASE_ID,
                "doc_id": "C001-D01",
                "doc_type": "policy_schedule",
                "page_start": 1,
                "page_end": 1,
                "part": 1,
                "parts": 1,
            },
        ),
        _make_doc(
            DOC2_CHUNK_ID,
            **{
                TEXT_FIELD: (
                    "Decision Letter\n"
                    "Event Date: 10/05/2025\n"
                    "Claim Date: 15/05/2025\n"
                    "Decision Date: 20/05/2025\n"
                    "Diagnosis: Cataract\n"
                    "Claimed Amount: Rs. 1,50,000\n"
                    "Settled Amount: Rs. 40,000\n"
                    "Decision Reason: Cataract sub-limit and room rent cap applied.\n"
                    f"Internal memo: {CASE_SENTINEL}"
                ),
                "case_id": CASE_ID,
                "doc_id": "C001-D02",
                "doc_type": "decision_letter",
                "page_start": 1,
                "page_end": 1,
                "part": 1,
                "parts": 1,
            },
        ),
    ]


def _policy_docs() -> dict[str, Document]:
    return {
        "cataract": _make_doc(
            POL_CATARACT_ID,
            **{
                TEXT_FIELD: (
                    f"Cataract treatment is subject to sub-limit. {POLICY_SENTINEL}"
                ),
                "clause_id": "health:v2:4.2",
                "product": "health",
                "version": "v2",
                "effective_from": 20241001,
                "effective_to": 99991231,
                "page_start": 5,
                "page_end": 5,
            },
        ),
        "room": _make_doc(
            POL_ROOM_ID,
            **{
                TEXT_FIELD: (
                    f"Room rent is capped at 2 percent of sum insured. {POLICY_SENTINEL}"
                ),
                "clause_id": "health:v2:4.1",
                "product": "health",
                "version": "v2",
                "effective_from": 20241001,
                "effective_to": 99991231,
                "page_start": 4,
                "page_end": 4,
            },
        ),
        "general": _make_doc(
            POL_GENERAL_ID,
            **{
                TEXT_FIELD: f"General coverage definitions. {POLICY_SENTINEL}",
                "clause_id": "health:v2:3.1",
                "product": "health",
                "version": "v2",
                "effective_from": 20241001,
                "effective_to": 99991231,
                "page_start": 2,
                "page_end": 2,
            },
        ),
    }


@dataclass(frozen=True, slots=True)
class _RecordedSearch:
    namespace: str
    query: str
    filter: dict[str, Any] | None


class _FakeDocuments:
    """Thread-safe fake Pinecone Documents client supporting fetch and hybrid search."""

    def __init__(self, case_docs: Sequence[Document]) -> None:
        self._case_docs = list(case_docs)
        self._pol = _policy_docs()
        self._lock = threading.Lock()
        self.search_calls: list[_RecordedSearch] = []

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
        if pagination_token is not None:
            return FetchDocumentsResponse(documents={}, namespace=namespace)
        if namespace == case_namespace(CASE_ID):
            return FetchDocumentsResponse(
                documents={doc.id: doc for doc in self._case_docs},
                namespace=namespace,
            )
        return FetchDocumentsResponse(documents={}, namespace=namespace)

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
        del include_fields, timeout
        query = str(score_by[0]["query"])
        with self._lock:
            self.search_calls.append(
                _RecordedSearch(
                    namespace=namespace,
                    query=query,
                    filter=dict(filter) if filter is not None else None,
                )
            )

        if namespace == POLICY_NAMESPACE:
            lowered = query.casefold()
            if "cataract" in lowered:
                hits = [self._pol["cataract"], self._pol["general"]]
            elif "room" in lowered:
                hits = [self._pol["room"], self._pol["general"]]
            else:
                hits = [self._pol["general"]]
            return SearchDocumentsResponse(
                matches=hits[:top_k],
                namespace=namespace,
            )

        if namespace == case_namespace(CASE_ID):
            return SearchDocumentsResponse(
                matches=[self._case_docs[1]][:top_k],
                namespace=namespace,
            )

        return SearchDocumentsResponse(matches=[], namespace=namespace)


class _FakeIndex:
    def __init__(self, case_docs: Sequence[Document] | None = None) -> None:
        self.documents = _FakeDocuments(
            case_docs if case_docs is not None else _case_docs()
        )


def _valid_extracted_facts() -> ExtractedFacts:
    return ExtractedFacts(
        policy_number=ExtractedValue(
            value="PGI/HLT/2025/001",
            chunk_id=DOC1_CHUNK_ID,
            quote="Policy Number: PGI/HLT/2025/001",
        ),
        holder=ExtractedValue(
            value="Asha Devi",
            chunk_id=DOC1_CHUNK_ID,
            quote="Policyholder: Asha Devi",
        ),
        product=ExtractedValue(
            value="health",
            chunk_id=DOC1_CHUNK_ID,
            quote="Product: Arogya Sanjeevani Policy",
        ),
        policy_period_start=ExtractedValue(
            value="2025-01-01",
            chunk_id=DOC1_CHUNK_ID,
            quote="Policy Period Start: 01/01/2025",
        ),
        first_inception=ExtractedValue(
            value="2023-01-01",
            chunk_id=DOC1_CHUNK_ID,
            quote="First Inception: 01/01/2023",
        ),
        event_date=ExtractedValue(
            value="2025-05-10",
            chunk_id=DOC2_CHUNK_ID,
            quote="Event Date: 10/05/2025",
        ),
        claim_date=ExtractedValue(
            value="2025-05-15",
            chunk_id=DOC2_CHUNK_ID,
            quote="Claim Date: 15/05/2025",
        ),
        decision_date=ExtractedValue(
            value="2025-05-20",
            chunk_id=DOC2_CHUNK_ID,
            quote="Decision Date: 20/05/2025",
        ),
        claimed_amount=ExtractedValue(
            value="150000",
            chunk_id=DOC2_CHUNK_ID,
            quote="Claimed Amount: Rs. 1,50,000",
        ),
        settled_amount=ExtractedValue(
            value="40000",
            chunk_id=DOC2_CHUNK_ID,
            quote="Settled Amount: Rs. 40,000",
        ),
        diagnosis=ExtractedValue(
            value="Cataract",
            chunk_id=DOC2_CHUNK_ID,
            quote="Diagnosis: Cataract",
        ),
        decision_reason=ExtractedValue(
            value="Cataract sub-limit and room rent cap applied.",
            chunk_id=DOC2_CHUNK_ID,
            quote="Decision Reason: Cataract sub-limit and room rent cap applied.",
        ),
        conflicts=[],
    )


def _two_issue_plan(*, search_mode: bool = False) -> IssuePlan:
    return IssuePlan(
        complaint_type="deduction",
        issues=[
            PlannedIssue(
                title="Cataract sub-limit deduction",
                policy_queries=["cataract sub-limit"],
                case_queries=["cataract decision deduction"] if search_mode else [],
                case_refs=[] if search_mode else [DOC2_CHUNK_ID],
            ),
            PlannedIssue(
                title="Room rent cap deduction",
                policy_queries=["room rent cap"],
                case_queries=["room rent decision letter"] if search_mode else [],
                case_refs=[] if search_mode else [DOC2_CHUNK_ID],
            ),
        ],
    )


def _issue_title_from_messages(messages: Sequence[BaseMessage]) -> str:
    user_text = str(messages[-1].content)
    first_line = user_text.splitlines()[0] if user_text else ""
    return first_line.removeprefix("Issue: ").strip()


class _ScriptedModelFactory:
    """Thread-safe fake ModelFactory dispatching scripted outputs by schema and issue."""

    def __init__(
        self,
        *,
        facts: ExtractedFacts | BaseException | None = None,
        plan: IssuePlan | BaseException | None = None,
        grade_handler: Callable[[str, int], GradeResult] | None = None,
        rewrite_handler: Callable[[str, int], RewriteResult] | None = None,
    ) -> None:
        self._facts = facts if facts is not None else _valid_extracted_facts()
        self._plan = plan if plan is not None else _two_issue_plan()
        self._grade_handler = grade_handler
        self._rewrite_handler = rewrite_handler
        self._lock = threading.Lock()
        self.call_counts: dict[tuple[str, str], int] = {}

    def structured(
        self, role: ModelRole, schema: type[SchemaT]
    ) -> Runnable[Sequence[BaseMessage], SchemaT]:
        def _invoke(
            messages: Sequence[BaseMessage],
            config: RunnableConfig | None = None,
        ) -> SchemaT:
            del config
            if schema is ExtractedFacts:
                assert role == "agent"
                with self._lock:
                    self.call_counts[("ExtractedFacts", "")] = (
                        self.call_counts.get(("ExtractedFacts", ""), 0) + 1
                    )
                if isinstance(self._facts, BaseException):
                    raise self._facts
                return cast(SchemaT, self._facts)

            if schema is IssuePlan:
                assert role == "agent"
                with self._lock:
                    self.call_counts[("IssuePlan", "")] = (
                        self.call_counts.get(("IssuePlan", ""), 0) + 1
                    )
                if isinstance(self._plan, BaseException):
                    raise self._plan
                return cast(SchemaT, self._plan)

            title = _issue_title_from_messages(messages)
            if schema is GradeResult:
                assert role == "grader"
                with self._lock:
                    key = ("GradeResult", title)
                    call_num = self.call_counts.get(key, 0) + 1
                    self.call_counts[key] = call_num
                assert self._grade_handler is not None
                return cast(SchemaT, self._grade_handler(title, call_num))

            if schema is RewriteResult:
                assert role == "agent"
                with self._lock:
                    key = ("RewriteResult", title)
                    call_num = self.call_counts.get(key, 0) + 1
                    self.call_counts[key] = call_num
                assert self._rewrite_handler is not None
                return cast(SchemaT, self._rewrite_handler(title, call_num))

            raise AssertionError(f"unexpected schema {schema.__name__}")

        async def _ainvoke(
            messages: Sequence[BaseMessage],
            config: RunnableConfig | None = None,
        ) -> SchemaT:
            return _invoke(messages, config)

        return RunnableLambda(_invoke, afunc=_ainvoke)


class _FakeClock:
    def __init__(self, start: float = 100.0, step: float = 0.1) -> None:
        self.now = start
        self._step = step

    def __call__(self) -> float:
        current = self.now
        self.now += self._step
        return current


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        cache_dir=tmp_path,
        policies_dir=POLICIES_DIR,
        sops_dir=SOPS_DIR,
        **overrides,
    )


def _make_context_factory(
    *,
    settings: Settings,
    index: _FakeIndex,
    models: _ScriptedModelFactory,
    clock: _FakeClock,
    deadline: float | None = None,
) -> Callable[[float], AgentContext]:
    def _factory(_started: float) -> AgentContext:
        effective_deadline = (
            deadline if deadline is not None else clock.now + settings.agent_deadline_s
        )
        return AgentContext(
            settings=settings,
            index=index,
            reranker=None,
            models=models,
            policy_lookup=DocumentPolicyLookup(settings.policies_dir),
            clock=clock,
            deadline=effective_deadline,
        )

    return _factory


def test_happy_path_two_issues_sufficient_merged_and_sorted(tmp_path: Path) -> None:
    def _grade(title: str, call_num: int) -> GradeResult:
        assert call_num == 1
        if "Cataract" in title:
            return GradeResult(
                grades=[
                    ChunkGrade(id=POL_CATARACT_ID, grade="relevant"),
                    ChunkGrade(id=POL_GENERAL_ID, grade="partial"),
                ],
                sufficient=True,
                missing=None,
            )
        return GradeResult(
            grades=[
                ChunkGrade(id=POL_ROOM_ID, grade="relevant"),
                ChunkGrade(id=POL_GENERAL_ID, grade="irrelevant"),
            ],
            sufficient=True,
            missing=None,
        )

    index = _FakeIndex()
    models = _ScriptedModelFactory(grade_handler=_grade)
    updates_seen: list[str] = []

    record = asyncio.run(
        run_case(
            CASE_ID,
            run_id="run-happy",
            context_factory=_make_context_factory(
                settings=_settings(tmp_path),
                index=index,
                models=models,
                clock=_FakeClock(),
            ),
            on_update=lambda node, _upd: updates_seen.append(node),
        )
    )

    assert record.status == "complete"
    assert record.error is None
    assert record.case_mode == "whole"
    assert record.complaint_type == "deduction"
    assert [w.version for w in record.wordings] == ["v2"]
    assert [o.issue_id for o in record.outcomes] == ["I1", "I2"]
    assert all(o.status == "sufficient" for o in record.outcomes)
    assert all(o.attempts == 1 and o.rewrites == 0 for o in record.outcomes)
    assert len({(e.issue_id, e.chunk_id) for e in record.evidence}) == len(
        record.evidence
    )
    assert "load_case" in updates_seen
    assert "extract_facts" in updates_seen
    assert "plan_issues" in updates_seen
    assert "investigate_issue" in updates_seen
    assert "merge_evidence" in updates_seen


def test_rewrite_path_dedupes_repeated_chunk_keeping_best_grade(
    tmp_path: Path,
) -> None:
    def _grade(title: str, call_num: int) -> GradeResult:
        if "Cataract" in title:
            if call_num == 1:
                return GradeResult(
                    grades=[
                        ChunkGrade(id=POL_CATARACT_ID, grade="partial"),
                        ChunkGrade(id=POL_GENERAL_ID, grade="irrelevant"),
                    ],
                    sufficient=False,
                    missing="Need exact cataract limit clause",
                )
            return GradeResult(
                grades=[
                    ChunkGrade(id=POL_CATARACT_ID, grade="relevant"),
                    ChunkGrade(id=POL_GENERAL_ID, grade="partial"),
                ],
                sufficient=True,
                missing=None,
            )
        return GradeResult(
            grades=[
                ChunkGrade(id=POL_ROOM_ID, grade="relevant"),
                ChunkGrade(id=POL_GENERAL_ID, grade="irrelevant"),
            ],
            sufficient=True,
            missing=None,
        )

    def _rewrite(title: str, call_num: int) -> RewriteResult:
        assert "Cataract" in title and call_num == 1
        return RewriteResult(
            policy_queries=["cataract sub-limit percentage per eye"],
            case_queries=[],
        )

    record = asyncio.run(
        run_case(
            CASE_ID,
            run_id="run-rewrite",
            context_factory=_make_context_factory(
                settings=_settings(tmp_path),
                index=_FakeIndex(),
                models=_ScriptedModelFactory(
                    grade_handler=_grade,
                    rewrite_handler=_rewrite,
                ),
                clock=_FakeClock(),
            ),
        )
    )

    assert record.status == "complete"
    by_id = {o.issue_id: o for o in record.outcomes}
    assert by_id["I1"].status == "sufficient"
    assert by_id["I1"].attempts == 2
    assert by_id["I1"].rewrites == 1
    assert by_id["I2"].attempts == 1
    assert by_id["I2"].rewrites == 0

    i1_cataract = [
        e
        for e in record.evidence
        if e.issue_id == "I1" and e.chunk_id == POL_CATARACT_ID
    ]
    assert len(i1_cataract) == 1
    assert i1_cataract[0].grade == "relevant"
    assert i1_cataract[0].attempt == 2


def test_insufficient_evidence_after_max_rewrites(tmp_path: Path) -> None:
    def _grade(title: str, call_num: int) -> GradeResult:
        del call_num
        chunk_id = POL_CATARACT_ID if "Cataract" in title else POL_ROOM_ID
        return GradeResult(
            grades=[
                ChunkGrade(id=chunk_id, grade="partial"),
                ChunkGrade(id=POL_GENERAL_ID, grade="irrelevant"),
            ],
            sufficient=False,
            missing="Missing schedule endorsement",
        )

    def _rewrite(title: str, call_num: int) -> RewriteResult:
        del call_num
        query = "cataract endorsement" if "Cataract" in title else "room rent schedule"
        return RewriteResult(policy_queries=[query], case_queries=[])

    record = asyncio.run(
        run_case(
            CASE_ID,
            run_id="run-insufficient",
            context_factory=_make_context_factory(
                settings=_settings(tmp_path, agent_max_rewrites=1),
                index=_FakeIndex(),
                models=_ScriptedModelFactory(
                    grade_handler=_grade,
                    rewrite_handler=_rewrite,
                ),
                clock=_FakeClock(),
            ),
        )
    )

    assert record.status == "complete"
    assert [o.status for o in record.outcomes] == [
        "insufficient_evidence",
        "insufficient_evidence",
    ]
    assert all(o.attempts == 2 and o.rewrites == 1 for o in record.outcomes)


def test_zero_issues_routes_straight_to_merge(tmp_path: Path) -> None:
    empty_plan = IssuePlan(complaint_type="other", issues=[])
    index = _FakeIndex()
    updates_seen: list[str] = []

    record = asyncio.run(
        run_case(
            CASE_ID,
            run_id="run-zero",
            context_factory=_make_context_factory(
                settings=_settings(tmp_path),
                index=index,
                models=_ScriptedModelFactory(plan=empty_plan),
                clock=_FakeClock(),
            ),
            on_update=lambda node, _upd: updates_seen.append(node),
        )
    )

    assert record.status == "complete"
    assert record.issues == ()
    assert record.outcomes == ()
    assert record.evidence == ()
    assert "plan:no_issues" in record.flags
    assert "investigate_issue" not in updates_seen
    assert "merge_evidence" in updates_seen
    assert index.documents.search_calls == []


def test_non_retryable_branch_error_records_error_outcome_and_completes_sibling(
    tmp_path: Path,
) -> None:
    secret_error_text = "SECRET_DOC_TEXT_IN_NON_RETRYABLE_EXC"

    def _grade(title: str, call_num: int) -> GradeResult:
        del call_num
        if "Room rent" in title:
            raise ValueError(secret_error_text)
        return GradeResult(
            grades=[
                ChunkGrade(id=POL_CATARACT_ID, grade="relevant"),
                ChunkGrade(id=POL_GENERAL_ID, grade="irrelevant"),
            ],
            sufficient=True,
            missing=None,
        )

    models = _ScriptedModelFactory(grade_handler=_grade)
    record = asyncio.run(
        run_case(
            CASE_ID,
            run_id="run-branch-err",
            context_factory=_make_context_factory(
                settings=_settings(tmp_path),
                index=_FakeIndex(),
                models=models,
                clock=_FakeClock(),
            ),
        )
    )

    assert record.status == "complete"
    assert record.error is None
    by_id = {o.issue_id: o for o in record.outcomes}
    assert by_id["I1"].status == "sufficient"
    assert by_id["I2"].status == "error"
    assert by_id["I2"].note == "ValueError"
    assert models.call_counts[("GradeResult", "Room rent cap deduction")] == 1
    assert secret_error_text not in json.dumps(record.to_json_dict())


def test_retryable_branch_error_retries_and_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fast_retry = RetryPolicy(
        max_attempts=3,
        initial_interval=0.0,
        backoff_factor=1.0,
        max_interval=0.0,
        jitter=False,
        retry_on=should_retry,
    )
    monkeypatch.setattr(graph_module, "NODE_RETRY", fast_retry)

    def _grade(title: str, call_num: int) -> GradeResult:
        if "Room rent" in title and call_num == 1:
            raise TimeoutError("transient timeout")
        chunk_id = POL_CATARACT_ID if "Cataract" in title else POL_ROOM_ID
        return GradeResult(
            grades=[
                ChunkGrade(id=chunk_id, grade="relevant"),
                ChunkGrade(id=POL_GENERAL_ID, grade="irrelevant"),
            ],
            sufficient=True,
            missing=None,
        )

    models = _ScriptedModelFactory(grade_handler=_grade)
    record = asyncio.run(
        run_case(
            CASE_ID,
            run_id="run-retry-ok",
            context_factory=_make_context_factory(
                settings=_settings(tmp_path),
                index=_FakeIndex(),
                models=models,
                clock=_FakeClock(),
            ),
        )
    )

    assert record.status == "complete"
    assert [o.status for o in record.outcomes] == ["sufficient", "sufficient"]
    assert models.call_counts[("GradeResult", "Room rent cap deduction")] == 2
    assert models.call_counts[("GradeResult", "Cataract sub-limit deduction")] == 1


def test_low_recursion_limit_returns_incomplete_with_limit_flag(tmp_path: Path) -> None:
    record = asyncio.run(
        run_case(
            CASE_ID,
            run_id="run-recursion",
            context_factory=_make_context_factory(
                settings=_settings(tmp_path, agent_recursion_limit=2),
                index=_FakeIndex(),
                models=_ScriptedModelFactory(),
                clock=_FakeClock(),
            ),
        )
    )

    assert record.status == "incomplete"
    assert FLAG_LIMIT_RECURSION in record.flags
    assert record.case_mode == "whole"
    assert record.facts is not None
    assert record.error is None


def test_deadline_in_past_flags_limit_deadline_and_skips_searches(
    tmp_path: Path,
) -> None:
    index = _FakeIndex()
    clock = _FakeClock(start=200.0)

    record = asyncio.run(
        run_case(
            CASE_ID,
            run_id="run-deadline",
            context_factory=_make_context_factory(
                settings=_settings(tmp_path),
                index=index,
                models=_ScriptedModelFactory(),
                clock=clock,
                deadline=150.0,
            ),
        )
    )

    assert record.status == "incomplete"
    assert FLAG_LIMIT_DEADLINE in record.flags
    assert [o.status for o in record.outcomes] == ["deadline", "deadline"]
    assert index.documents.search_calls == []


def test_search_mode_with_tiny_token_cap_scopes_case_searches(tmp_path: Path) -> None:
    def _grade(title: str, call_num: int) -> GradeResult:
        del call_num
        pol_id = POL_CATARACT_ID if "Cataract" in title else POL_ROOM_ID
        return GradeResult(
            grades=[
                ChunkGrade(id=pol_id, grade="relevant"),
                ChunkGrade(id=POL_GENERAL_ID, grade="irrelevant"),
                ChunkGrade(id=DOC2_CHUNK_ID, grade="relevant"),
            ],
            sufficient=True,
            missing=None,
        )

    index = _FakeIndex()
    record = asyncio.run(
        run_case(
            CASE_ID,
            run_id="run-search-mode",
            forced_search=True,
            context_factory=_make_context_factory(
                settings=_settings(
                    tmp_path,
                    agent_max_case_tokens=10,
                    agent_digest_tokens=500,
                ),
                index=index,
                models=_ScriptedModelFactory(
                    plan=_two_issue_plan(search_mode=True),
                    grade_handler=_grade,
                ),
                clock=_FakeClock(),
            ),
        )
    )

    assert record.status == "complete"
    assert record.case_mode == "search"
    assert record.forced_search is True
    assert "case_mode:search" in record.flags

    case_searches = [
        call
        for call in index.documents.search_calls
        if call.namespace != POLICY_NAMESPACE
    ]
    assert case_searches
    assert all(call.namespace == case_namespace(CASE_ID) for call in case_searches)
    assert any(
        ev.source == "case" and ev.doc_id == "C001-D02" for ev in record.evidence
    )
