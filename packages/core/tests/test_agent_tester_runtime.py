"""Independent verification suite for the claims-dispute agent (T11-T18).

Covers retry classification, model fallback policy, graph branch error
isolation, document text leak prevention, prompt integrity, usage attribution,
CLI guards and end-to-end determinism using in-memory fakes only (no network,
no API keys, no Postgres, no sleeps).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import httpx
import httpx2
import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langgraph.errors import NodeTimeoutError
from openrouter.errors import NoResponseError, OpenRouterDefaultError, OpenRouterError
from pinecone.models.documents.document import Document
from pinecone.models.documents.responses import (
    FetchDocumentsResponse,
    SearchDocumentsResponse,
)
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

import proviso_core.agent.cli as cli_module
import proviso_core.agent.prompts as prompts_pkg
from proviso_core.agent.config import PROMPTS, ModelSpec
from proviso_core.agent.deps import AgentContext, ModelFactory, ModelRole, SchemaT
from proviso_core.agent.facts import (
    DocumentPolicyLookup,
    ExtractedFacts,
    ExtractedValue,
)
from proviso_core.agent.llm import (
    USAGE_LOG_FILENAME,
    OpenRouterModelFactory,
    StructuredOutputError,
)
from proviso_core.agent.nodes.intake import IssuePlan, PlannedIssue
from proviso_core.agent.nodes.investigate import ChunkGrade, GradeResult, RewriteResult
from proviso_core.agent.prompts import load_prompt
from proviso_core.agent.retry import should_retry
from proviso_core.agent.run import RunRecord, run_case, write_record
from proviso_core.config import Settings
from proviso_core.rerank import Reranker
from proviso_core.vectorstore import POLICY_NAMESPACE, TEXT_FIELD

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICIES_DIR = REPO_ROOT / "data" / "policies"
SOPS_DIR = REPO_ROOT / "data" / "sops"
SENTINEL = "SENTINEL-7f3a"


# ---------------------------------------------------------------------------
# Helpers and in-memory fakes
# ---------------------------------------------------------------------------


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        cache_dir=tmp_path,
        policies_dir=POLICIES_DIR,
        sops_dir=SOPS_DIR,
        openrouter_api_key=SecretStr("sk-or-fake-test-key"),
        **overrides,
    )


class _FakeClock:
    def __init__(self, start: float = 100.0, step: float = 0.05) -> None:
        self.now = start
        self._step = step

    def __call__(self) -> float:
        current = self.now
        self.now += self._step
        return current


def _http_response(status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
        json={"error": {"code": status_code, "message": f"http {status_code}"}},
    )


def _openrouter_error(status_code: int) -> OpenRouterDefaultError:
    return OpenRouterDefaultError(f"http {status_code}", _http_response(status_code))


def _ai_msg(
    content: str = "{}", *, inp: int = 100, out: int = 25, cost: float = 0.002
) -> AIMessage:
    usage: UsageMetadata = {
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": inp + out,
    }
    usage["input_token_details"] = {"cache_read": 10}  # type: ignore[typeddict-item]
    usage["output_token_details"] = {"reasoning": 5}
    return AIMessage(
        content=content, usage_metadata=usage, response_metadata={"cost": cost}
    )


class _StrictSample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int


def _make_validation_error() -> ValidationError:
    try:
        _StrictSample.model_validate({"count": "not-an-int"})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected ValidationError")


class _ScriptedChatModel(BaseChatModel):
    responder: Callable[[type[Any], list[BaseMessage]], Any]

    @property
    def _llm_type(self) -> str:
        return "tester-scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=_ai_msg())])

    def with_structured_output(  # type: ignore[override]
        self,
        schema: dict[str, Any] | type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        del include_raw, kwargs
        assert isinstance(schema, type)
        target = schema

        def _call(
            messages: LanguageModelInput, config: RunnableConfig | None = None
        ) -> Any:
            del config
            msgs = list(messages) if isinstance(messages, Sequence) else []
            outcome = self.responder(target, msgs)  # type: ignore[arg-type]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        async def _acall(
            messages: LanguageModelInput, config: RunnableConfig | None = None
        ) -> Any:
            res = _call(messages, config)
            return await res if asyncio.iscoroutine(res) else res

        return RunnableLambda(_call, afunc=_acall)  # type: ignore[return-value]


class _ParserChatModel(BaseChatModel):
    """Fake BaseChatModel parsing AIMessages through the real PydanticOutputParser."""

    script: list[AIMessage]

    @property
    def _llm_type(self) -> str:
        return "tester-parser-backed"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=_ai_msg())])

    def with_structured_output(  # type: ignore[override]
        self,
        schema: dict[str, Any] | type[BaseModel],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        del include_raw, kwargs
        assert isinstance(schema, type) and issubclass(schema, BaseModel)
        parser = PydanticOutputParser(pydantic_object=schema)

        def _call(
            messages: LanguageModelInput, config: RunnableConfig | None = None
        ) -> dict[str, Any]:
            del messages, config
            item = self.script.pop(0)
            try:
                return {
                    "raw": item,
                    "parsed": parser.parse_result([ChatGeneration(message=item)]),
                    "parsing_error": None,
                }
            except BaseException as exc:  # noqa: BLE001
                return {"raw": item, "parsed": None, "parsing_error": exc}

        async def _acall(
            messages: LanguageModelInput, config: RunnableConfig | None = None
        ) -> dict[str, Any]:
            return _call(messages, config)

        return RunnableLambda(_call, afunc=_acall)  # type: ignore[return-value]


class _SimpleModels:
    def __init__(
        self, handler: Callable[[ModelRole, type[Any], list[BaseMessage]], Any]
    ) -> None:
        self._handler = handler

    def structured(
        self, role: ModelRole, schema: type[SchemaT]
    ) -> Runnable[Sequence[BaseMessage], SchemaT]:
        def _invoke(
            messages: Sequence[BaseMessage], config: RunnableConfig | None = None
        ) -> SchemaT:
            del config
            return cast(SchemaT, self._handler(role, schema, list(messages)))

        async def _ainvoke(
            messages: Sequence[BaseMessage], config: RunnableConfig | None = None
        ) -> SchemaT:
            return _invoke(messages, config)

        return RunnableLambda(_invoke, afunc=_ainvoke)


@dataclass(frozen=True, slots=True)
class _FakeDocuments:
    case_docs: list[Document]
    policy: dict[str, list[Document]]
    case_matches: list[Document]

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
        return FetchDocumentsResponse(
            documents={d.id: d for d in self.case_docs}, namespace=namespace
        )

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
        del include_fields, filter, timeout
        if namespace != POLICY_NAMESPACE:
            return SearchDocumentsResponse(
                matches=self.case_matches[:top_k], namespace=namespace
            )
        lowered = str(score_by[0]["query"]).casefold()
        for kw, docs in self.policy.items():
            if kw and kw in lowered:
                return SearchDocumentsResponse(
                    matches=docs[:top_k], namespace=namespace
                )
        return SearchDocumentsResponse(
            matches=self.policy.get("", [])[:top_k], namespace=namespace
        )


class _FakeIndex:
    def __init__(
        self,
        *,
        case_docs: Sequence[Document],
        policy_by_keyword: Mapping[str, Sequence[Document]],
        case_matches: Sequence[Document] = (),
    ) -> None:
        self.documents = _FakeDocuments(
            case_docs=list(case_docs),
            policy={k: list(v) for k, v in policy_by_keyword.items()},
            case_matches=list(case_matches),
        )


def _mock_reranker(settings: Settings, *, cost: float = 0.0022) -> Reranker:
    def _handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode("utf-8"))
        n = min(body["top_n"], len(body["documents"]))
        return httpx2.Response(
            200,
            json={
                "provider": "azure",
                "results": [
                    {"index": i, "relevance_score": round(1.0 - i * 0.05, 4)}
                    for i in range(n)
                ],
                "usage": {"cost": cost, "search_units": 1},
            },
        )

    return Reranker(
        settings, client=httpx2.Client(transport=httpx2.MockTransport(_handler))
    )


def _ev(value: str, chunk_id: str, quote: str) -> ExtractedValue:
    return ExtractedValue(value=value, chunk_id=chunk_id, quote=quote)


def _doc(record_id: str, **fields: Any) -> Document:
    return Document({"_id": record_id, "_score": 0.9, **fields})


def _full_case_fixture(
    *,
    case_id: str = "C001",
    body_tag: str = "body",
    search_mode: bool = False,
    query_tag: str = "",
) -> tuple[list[Document], dict[str, list[Document]], ExtractedFacts, IssuePlan]:
    c1, c2 = f"{case_id}/{case_id}-D01#0001", f"{case_id}/{case_id}-D02#0001"
    sfx = f" {query_tag}" if query_tag else ""
    case_docs = [
        _doc(
            c1,
            **{
                TEXT_FIELD: (
                    "Arogya Sanjeevani Policy Schedule\n"
                    "Policy Number: PGI/HLT/2025/1001\nPolicyholder: Kiran Rao\n"
                    "Policy Period Start: 01/11/2024\nContinuous Cover Since: 01/05/2021\n"
                    f"Schedule footer: {body_tag}"
                ),
                "case_id": case_id,
                "doc_id": f"{case_id}-D01",
                "doc_type": "policy_schedule",
                "page_start": 1,
                "page_end": 1,
                "part": 1,
                "parts": 1,
            },
        ),
        _doc(
            c2,
            **{
                TEXT_FIELD: (
                    "Decision Letter dated 20/03/2025\nAdmission Date: 10/03/2025\n"
                    "Claimed Amount: Rs. 1,25,000\nSettled Amount: Nil\nDiagnosis: Cataract\n"
                    "Rejected under Clause 4.1(ii) waiting period.\n"
                    f"Letter footer: {body_tag}"
                ),
                "case_id": case_id,
                "doc_id": f"{case_id}-D02",
                "doc_type": "decision_letter",
                "page_start": 1,
                "page_end": 1,
                "part": 1,
                "parts": 1,
            },
        ),
    ]
    pol_meta = {
        "product": "health",
        "version": "v2",
        "effective_from": 20241001,
        "effective_to": 99991231,
        "page_start": 4,
        "page_end": 4,
    }
    p_gen = _doc(
        "health:v2:3.1#0001",
        **pol_meta,
        clause_id="health:v2:3.1",
        **{TEXT_FIELD: f"General definitions. {body_tag}"},
    )
    p_wait = _doc(
        "health:v2:4.1.ii#0001",
        **pol_meta,
        clause_id="health:v2:4.1.ii",
        **{TEXT_FIELD: f"Waiting period 24 months. {body_tag}"},
    )
    p_cat = _doc(
        "health:v2:4.2#0001",
        **pol_meta,
        clause_id="health:v2:4.2",
        **{TEXT_FIELD: f"Cataract sub-limit per eye. {body_tag}"},
    )
    pol_docs = {"cataract": [p_cat, p_gen], "waiting": [p_wait, p_gen], "": [p_gen]}
    facts = ExtractedFacts(
        policy_number=_ev("PGI/HLT/2025/1001", c1, "Policy Number: PGI/HLT/2025/1001"),
        holder=_ev("Kiran Rao", c1, "Policyholder: Kiran Rao"),
        product=_ev("health", c1, "Arogya Sanjeevani Policy Schedule"),
        policy_period_start=_ev("2024-11-01", c1, "Policy Period Start: 01/11/2024"),
        first_inception=_ev("2021-05-01", c1, "Continuous Cover Since: 01/05/2021"),
        event_date=_ev("2025-03-10", c2, "Admission Date: 10/03/2025"),
        claim_date=None,
        decision_date=_ev("2025-03-20", c2, "Decision Letter dated 20/03/2025"),
        claimed_amount=_ev("125000", c2, "Claimed Amount: Rs. 1,25,000"),
        settled_amount=_ev("0", c2, "Settled Amount: Nil"),
        diagnosis=_ev("Cataract", c2, "Diagnosis: Cataract"),
        decision_reason=_ev(
            "Clause 4.1(ii) waiting period",
            c2,
            "Rejected under Clause 4.1(ii) waiting period.",
        ),
        conflicts=[],
    )
    plan = IssuePlan(
        complaint_type="rejection",
        issues=[
            PlannedIssue(
                title="Does Clause 4.1(ii) waiting period apply?",
                policy_queries=[f"Clause 4.1(ii) waiting period{sfx}"],
                case_queries=[f"Clause 4.1(ii) decision letter{sfx}"]
                if search_mode
                else [],
                case_refs=[] if search_mode else [c2],
            ),
            PlannedIssue(
                title="Does cataract sub-limit apply?",
                policy_queries=[f"cataract sub-limit{sfx}"],
                case_queries=[f"cataract admission{sfx}"] if search_mode else [],
                case_refs=[] if search_mode else [c2],
            ),
        ],
    )
    return case_docs, pol_docs, facts, plan


def _make_rewrite_responder(
    facts: ExtractedFacts, plan: IssuePlan, *, flip_branch_order: bool | None = None
) -> Callable[[type[Any], list[BaseMessage]], Any]:
    lock = threading.Lock()
    grade_counts: dict[str, int] = {}

    async def _respond(schema: type[Any], msgs: list[BaseMessage]) -> dict[str, Any]:
        if schema is ExtractedFacts:
            return {"raw": _ai_msg(), "parsed": facts, "parsing_error": None}
        if schema is IssuePlan:
            return {"raw": _ai_msg(), "parsed": plan, "parsing_error": None}
        title = str(msgs[-1].content).splitlines()[0]
        if schema is GradeResult:
            if flip_branch_order is not None and (
                ("Clause 4.1(ii)" in title) ^ flip_branch_order
            ):
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            with lock:
                n = grade_counts.get(title, 0) + 1
                grade_counts[title] = n
            if "Clause 4.1(ii)" in title and n == 1:
                return {
                    "raw": _ai_msg(),
                    "parsed": GradeResult(
                        grades=[
                            ChunkGrade(id="health:v2:4.1.ii#0001", grade="partial"),
                            ChunkGrade(id="health:v2:3.1#0001", grade="irrelevant"),
                            ChunkGrade(id="C001/C001-D02#0001", grade="partial"),
                        ],
                        sufficient=False,
                        missing="waiting period detail",
                    ),
                    "parsing_error": None,
                }
            return {
                "raw": _ai_msg(),
                "parsed": GradeResult(
                    grades=[
                        ChunkGrade(id="health:v2:4.1.ii#0001", grade="relevant"),
                        ChunkGrade(id="health:v2:4.2#0001", grade="relevant"),
                        ChunkGrade(id="health:v2:3.1#0001", grade="irrelevant"),
                        ChunkGrade(id="C001/C001-D02#0001", grade="relevant"),
                    ],
                    sufficient=True,
                    missing=None,
                ),
                "parsing_error": None,
            }
        return {
            "raw": _ai_msg(),
            "parsed": RewriteResult(
                policy_queries=["Clause 4.1(ii) specified disease waiting period"],
                case_queries=["Clause 4.1(ii) decision letter"],
            ),
            "parsing_error": None,
        }

    return _respond


def _ctx(
    settings: Settings,
    index: _FakeIndex,
    models: ModelFactory,
    *,
    reranker: Reranker | None = None,
    clock: Callable[[], float] | None = None,
) -> AgentContext:
    return AgentContext(
        settings=settings,
        index=index,
        reranker=reranker,
        models=models,
        policy_lookup=DocumentPolicyLookup(POLICIES_DIR),
        clock=clock if clock is not None else _FakeClock(),
        deadline=5_000.0,
    )


# ---------------------------------------------------------------------------
# T11: Retry classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        *(
            OpenRouterError(f"http {c}", _http_response(c))
            for c in (408, 429, 500, 502, 503, 504, 524, 529)
        ),
        httpx.ReadTimeout("read"),
        httpx.ConnectTimeout("connect"),
        httpx.ConnectError("conn"),
        httpx.ReadError("read"),
        NoResponseError("empty"),
        TimeoutError("timeout"),
        ConnectionResetError("reset"),
        NodeTimeoutError("investigate_issue", 241.0, kind="run", run_timeout=240.0),
    ],
)
def test_t11_should_retry_true_for_transient_failures(exc: BaseException) -> None:
    assert should_retry(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        *(_openrouter_error(c) for c in (400, 401, 402, 403, 404, 413, 422)),
        _make_validation_error(),
        StructuredOutputError(
            model="anthropic/claude-sonnet-5.5",
            schema_name="_StrictSample",
            validation_error="bad",
        ),
        ValueError("bad value"),
        RuntimeError("unexpected"),
    ],
)
def test_t11_should_retry_false_for_non_retryable_errors(exc: BaseException) -> None:
    assert should_retry(exc) is False


# ---------------------------------------------------------------------------
# T12: Fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "outage_exc",
    [
        *(_openrouter_error(c) for c in (500, 502, 503, 504, 524, 529)),
        httpx.ReadTimeout("read"),
        httpx.ConnectTimeout("connect"),
        httpx.ConnectError("conn"),
        NoResponseError("empty"),
        TimeoutError("timeout"),
        ConnectionResetError("reset"),
    ],
)
def test_t12_agent_role_falls_back_on_outages(
    tmp_path: Path, outage_exc: BaseException
) -> None:
    expected = _StrictSample(count=7)
    primary = _ScriptedChatModel(responder=lambda _s, _m: outage_exc)
    fallback = _ScriptedChatModel(
        responder=lambda _s, _m: {
            "raw": _ai_msg(),
            "parsed": expected,
            "parsing_error": None,
        }
    )
    built: list[str] = []

    def _build(spec: ModelSpec) -> BaseChatModel:
        built.append(spec.model)
        return primary if spec.model == "anthropic/claude-sonnet-5.5" else fallback

    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=_build)
    res = asyncio.run(
        factory.structured("agent", _StrictSample).ainvoke([HumanMessage(content="go")])
    )

    assert res == expected
    assert built == ["anthropic/claude-sonnet-5.5", "openai/gpt-6.2-sol"]


@pytest.mark.parametrize("status", [429, 400, 401, 402, 403, 404, 408, 413, 422])
def test_t12_agent_role_never_falls_back_on_429_or_4xx(
    tmp_path: Path, status: int
) -> None:
    primary = _ScriptedChatModel(responder=lambda _s, _m: _openrouter_error(status))
    built: list[str] = []

    def _build(spec: ModelSpec) -> BaseChatModel:
        built.append(spec.model)
        return primary

    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=_build)
    with pytest.raises(OpenRouterDefaultError):
        asyncio.run(
            factory.structured("agent", _StrictSample).ainvoke(
                [HumanMessage(content="go")]
            )
        )
    assert built == ["anthropic/claude-sonnet-5.5"]


def test_t12_agent_role_never_falls_back_on_invalid_output(tmp_path: Path) -> None:
    primary = _ParserChatModel(script=[_ai_msg("{}"), _ai_msg("{}")])
    built: list[str] = []

    def _build(spec: ModelSpec) -> BaseChatModel:
        built.append(spec.model)
        return primary

    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=_build)
    with pytest.raises(StructuredOutputError):
        asyncio.run(
            factory.structured("agent", _StrictSample).ainvoke(
                [HumanMessage(content="go")]
            )
        )
    assert built == ["anthropic/claude-sonnet-5.5"]


@pytest.mark.parametrize(
    "outage_exc",
    [
        *(_openrouter_error(c) for c in (500, 503, 504, 524, 529)),
        httpx.ReadTimeout("read"),
        TimeoutError("timeout"),
        ConnectionError("conn"),
    ],
)
def test_t12_grader_role_never_falls_back(
    tmp_path: Path, outage_exc: BaseException
) -> None:
    grader = _ScriptedChatModel(responder=lambda _s, _m: outage_exc)
    built: list[str] = []

    def _build(spec: ModelSpec) -> BaseChatModel:
        built.append(spec.model)
        return grader

    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=_build)
    with pytest.raises(type(outage_exc)):
        asyncio.run(
            factory.structured("grader", _StrictSample).ainvoke(
                [HumanMessage(content="g")]
            )
        )
    assert built == ["anthropic/claude-haiku-5.5"]


# ---------------------------------------------------------------------------
# T13: Error isolation in the graph
# ---------------------------------------------------------------------------


def test_t13_one_non_retryable_branch_error_isolates_and_merges_once(
    tmp_path: Path,
) -> None:
    case_docs, pol_docs, facts, _ = _full_case_fixture()
    plan = IssuePlan(
        complaint_type="rejection",
        issues=[
            PlannedIssue(
                title="Issue Alpha",
                policy_queries=["waiting"],
                case_queries=[],
                case_refs=[],
            ),
            PlannedIssue(
                title="Issue Beta",
                policy_queries=["cataract"],
                case_queries=[],
                case_refs=[],
            ),
            PlannedIssue(
                title="Issue Gamma",
                policy_queries=["waiting"],
                case_queries=[],
                case_refs=[],
            ),
        ],
    )
    lock = threading.Lock()
    grade_attempts: dict[str, int] = {}

    def _handler(_role: ModelRole, schema: type[Any], msgs: list[BaseMessage]) -> Any:
        if schema is ExtractedFacts:
            return facts
        if schema is IssuePlan:
            return plan
        first_line = str(msgs[-1].content).splitlines()[0]
        with lock:
            grade_attempts[first_line] = grade_attempts.get(first_line, 0) + 1
        if "Issue Beta" in first_line:
            raise StructuredOutputError(
                model="anthropic/claude-haiku-5.5",
                schema_name="GradeResult",
                validation_error="bad",
            )
        return GradeResult(
            grades=[
                ChunkGrade(id="health:v2:4.1.ii#0001", grade="relevant"),
                ChunkGrade(id="health:v2:3.1#0001", grade="irrelevant"),
            ],
            sufficient=True,
            missing=None,
        )

    nodes_seen: list[str] = []
    record = asyncio.run(
        run_case(
            "C001",
            run_id="run-iso-err",
            context_factory=lambda _s: _ctx(
                _settings(tmp_path),
                _FakeIndex(case_docs=case_docs, policy_by_keyword=pol_docs),
                _SimpleModels(_handler),
            ),
            on_update=lambda node, _upd: nodes_seen.append(node),
        )
    )

    assert record.status == "complete" and record.error is None
    by_id = {o.issue_id: o for o in record.outcomes}
    assert by_id["I1"].status == "sufficient" and by_id["I3"].status == "sufficient"
    assert by_id["I2"].status == "error" and by_id["I2"].note == "StructuredOutputError"
    assert grade_attempts["Issue: Issue Beta"] == 1
    assert nodes_seen.count("merge_evidence") == 1


# ---------------------------------------------------------------------------
# T14: No document text leaks
# ---------------------------------------------------------------------------


def test_t14_sentinel_never_leaks_in_logs_record_usage_or_cli_report(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    case_docs, pol_docs, facts, plan = _full_case_fixture(
        body_tag=SENTINEL, search_mode=True
    )
    settings = _settings(tmp_path, agent_max_case_tokens=10, agent_digest_tokens=500)
    reranker = _mock_reranker(settings)
    chat = _ScriptedChatModel(responder=_make_rewrite_responder(facts, plan))
    models = OpenRouterModelFactory(settings, chat_model=lambda _spec: chat)
    index = _FakeIndex(
        case_docs=case_docs, policy_by_keyword=pol_docs, case_matches=[case_docs[1]]
    )
    progress_lines: list[str] = []

    with caplog.at_level(logging.DEBUG):
        record = asyncio.run(
            run_case(
                "C001",
                run_id="run-no-leak",
                forced_search=True,
                context_factory=lambda _s: _ctx(
                    settings, index, models, reranker=reranker
                ),
                on_update=lambda n, u: progress_lines.append(
                    cli_module.format_progress(n, u)
                ),
            )
        )
    reranker.close()

    assert record.status == "complete"
    assert record.usage.llm_calls > 0 and record.usage.rerank_calls > 0
    assert caplog.records
    for rec in caplog.records:
        assert SENTINEL not in rec.getMessage()
        assert all(SENTINEL not in str(v) for v in rec.__dict__.values())

    assert SENTINEL not in json.dumps(record.to_json_dict())
    usage_text = (tmp_path / USAGE_LOG_FILENAME).read_text(encoding="utf-8")
    assert usage_text.strip() and SENTINEL not in usage_text

    record_path = write_record(record, tmp_path / "runs")
    assert SENTINEL not in cli_module.format_report(record, record_path)
    assert all(SENTINEL not in line for line in progress_lines)

    assert record.facts is not None and record.facts.policy.holder is not None
    quoted_holder = replace(
        record.facts.policy.holder,
        source=replace(
            record.facts.policy.holder.source, quote=f"Holder: Kiran Rao {SENTINEL}"
        ),
    )
    quoted_record = replace(
        record,
        facts=replace(
            record.facts, policy=replace(record.facts.policy, holder=quoted_holder)
        ),
    )
    assert SENTINEL not in cli_module.format_report(quoted_record, record_path)


@pytest.mark.parametrize(
    "bad_content",
    [
        f"not valid json {SENTINEL}",
        json.dumps({"complaint_type": SENTINEL, "issues": []}),
    ],
)
def test_t14_structured_output_error_hides_sentinel_on_bad_json_and_bad_value(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, bad_content: str
) -> None:
    chat = _ParserChatModel(script=[_ai_msg(bad_content), _ai_msg(bad_content)])
    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=lambda _spec: chat)

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(StructuredOutputError) as exc_info:
            asyncio.run(
                factory.structured("agent", IssuePlan).ainvoke(
                    [HumanMessage(content=f"chunk {SENTINEL}")]
                )
            )
    err = exc_info.value
    assert SENTINEL not in err.validation_error and SENTINEL not in str(err)
    assert all(SENTINEL not in rec.getMessage() for rec in caplog.records)


def test_t14_structured_output_error_hides_sentinel_in_extra_json_key(
    tmp_path: Path,
) -> None:
    payload = json.dumps(
        {"complaint_type": "rejection", "issues": [], SENTINEL: "injected"}
    )
    chat = _ParserChatModel(script=[_ai_msg(payload), _ai_msg(payload)])
    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=lambda _spec: chat)

    with pytest.raises(StructuredOutputError) as exc_info:
        asyncio.run(
            factory.structured("agent", IssuePlan).ainvoke(
                [HumanMessage(content="plan")]
            )
        )
    assert SENTINEL not in exc_info.value.validation_error
    assert SENTINEL not in str(exc_info.value)


def test_t14_structured_output_error_hides_sentinel_on_model_refusal(
    tmp_path: Path,
) -> None:
    refusal = AIMessage(
        content=[{"type": "refusal", "refusal": f"Cannot process {SENTINEL}"}]
    )
    chat = _ParserChatModel(script=[refusal, refusal])
    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=lambda _spec: chat)

    with pytest.raises(StructuredOutputError) as exc_info:
        asyncio.run(
            factory.structured("agent", IssuePlan).ainvoke(
                [HumanMessage(content="plan")]
            )
        )
    assert SENTINEL not in exc_info.value.validation_error
    assert SENTINEL not in str(exc_info.value)


# ---------------------------------------------------------------------------
# T15: Prompt integrity
# ---------------------------------------------------------------------------


def test_t15_all_prompts_load_match_sha256_and_use_lf_only() -> None:
    assert prompts_pkg.__file__ is not None
    prompts_dir = Path(prompts_pkg.__file__).parent
    assert len(PROMPTS) > 0

    for name, ref in PROMPTS.items():
        loaded = load_prompt(ref)
        raw_bytes = (prompts_dir / f"{ref.name}-v{ref.version}.md").read_bytes()

        assert loaded.name == name and loaded.version == ref.version
        assert b"\r" not in raw_bytes and "\r" not in loaded.text
        assert loaded.text == raw_bytes.decode("utf-8")
        assert loaded.sha256 == hashlib.sha256(raw_bytes).hexdigest()


# ---------------------------------------------------------------------------
# T16: Usage attribution
# ---------------------------------------------------------------------------


def test_t16_usage_lines_attributed_to_run_id_and_isolated_from_other_runs(
    tmp_path: Path,
) -> None:
    usage_path = tmp_path / USAGE_LOG_FILENAME
    seed = [
        {
            "ts": "2026-01-01T00:00:00Z",
            "run_id": "other-run",
            "kind": "llm",
            "input_tokens": 9999,
            "output_tokens": 9999,
            "cost": 50.0,
        },
        {"ts": "2026-01-01T00:00:01Z", "run_id": None, "kind": "rerank", "cost": 25.0},
    ]
    usage_path.write_text(
        "\n".join(json.dumps(r) for r in seed) + "\n", encoding="utf-8"
    )
    settings = _settings(tmp_path)

    def _build_run(
        case_id: str, query_tag: str, tok_in: int, llm_cost: float, rr_cost: float
    ) -> tuple[Callable[[float], AgentContext], Reranker]:
        case_docs, pol_docs, facts, plan = _full_case_fixture(
            case_id=case_id, search_mode=False, query_tag=query_tag
        )
        reranker = _mock_reranker(settings, cost=rr_cost)

        def _respond(schema: type[Any], _msgs: list[BaseMessage]) -> dict[str, Any]:
            raw = _ai_msg(inp=tok_in, out=20, cost=llm_cost)
            if schema is ExtractedFacts:
                return {"raw": raw, "parsed": facts, "parsing_error": None}
            if schema is IssuePlan:
                return {"raw": raw, "parsed": plan, "parsing_error": None}
            return {
                "raw": raw,
                "parsed": GradeResult(
                    grades=[
                        ChunkGrade(id="health:v2:4.1.ii#0001", grade="relevant"),
                        ChunkGrade(id="health:v2:4.2#0001", grade="relevant"),
                        ChunkGrade(id="health:v2:3.1#0001", grade="irrelevant"),
                    ],
                    sufficient=True,
                    missing=None,
                ),
                "parsing_error": None,
            }

        chat = _ScriptedChatModel(responder=_respond)
        models = OpenRouterModelFactory(settings, chat_model=lambda _s: chat)
        index = _FakeIndex(case_docs=case_docs, policy_by_keyword=pol_docs)
        return (lambda _s: _ctx(settings, index, models, reranker=reranker)), reranker

    fac_a, rr_a = _build_run("C001", "alpha", 100, 0.01, 0.002)
    fac_b, rr_b = _build_run("C002", "beta", 250, 0.03, 0.005)

    async def _run_both() -> tuple[RunRecord, RunRecord]:
        return await asyncio.gather(
            run_case("C001", run_id="run-alpha", context_factory=fac_a),
            run_case("C002", run_id="run-beta", context_factory=fac_b),
        )

    rec_a, rec_b = asyncio.run(_run_both())
    rr_a.close()
    rr_b.close()

    lines = [
        json.loads(line)
        for line in usage_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    a_lines = [entry for entry in lines if entry["run_id"] == "run-alpha"]
    b_lines = [entry for entry in lines if entry["run_id"] == "run-beta"]

    assert sum(1 for e in a_lines if e["kind"] == "llm") == 4
    assert sum(1 for e in a_lines if e["kind"] == "rerank") == 2
    assert sum(1 for e in b_lines if e["kind"] == "llm") == 4
    assert sum(1 for e in b_lines if e["kind"] == "rerank") == 2
    assert rec_a.usage.llm_calls == 4 and rec_a.usage.rerank_calls == 2
    assert rec_a.usage.input_tokens == 400
    assert rec_a.usage.cost_usd == pytest.approx(4 * 0.01 + 2 * 0.002)
    assert rec_b.usage.llm_calls == 4 and rec_b.usage.rerank_calls == 2
    assert rec_b.usage.input_tokens == 1000
    assert rec_b.usage.cost_usd == pytest.approx(4 * 0.03 + 2 * 0.005)


# ---------------------------------------------------------------------------
# T17: CLI guards
# ---------------------------------------------------------------------------


def _write_split_file(tmp_path: Path) -> Path:
    path = tmp_path / "split.json"
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "cases": {"C001": {"split": "dev"}, "C003": {"split": "test"}},
            }
        ),
        encoding="utf-8",
    )
    return path


def _patch_cli_infra(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **setting_overrides: Any
) -> list[str]:
    events: list[str] = []
    fake_settings = _settings(tmp_path, **setting_overrides)
    monkeypatch.setattr(cli_module, "load_dotenv", lambda: events.append("load_dotenv"))
    monkeypatch.setattr(cli_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(
        cli_module, "configure_logging", lambda _s: events.append("configure_logging")
    )
    monkeypatch.setattr(
        cli_module, "shutdown_tracing", lambda: events.append("shutdown_tracing")
    )
    monkeypatch.setattr(
        cli_module, "stop_logging", lambda: events.append("stop_logging")
    )
    return events


def test_t17_cli_refuses_test_split_without_allow_test(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _patch_cli_infra(monkeypatch, tmp_path)
    split_file = _write_split_file(tmp_path)

    code = cli_module.main(["run", "--case", "C003", "--split-file", str(split_file)])

    assert code == cli_module.EXIT_USAGE
    assert "--allow-test" in capsys.readouterr().err
    assert events == []


@pytest.mark.parametrize(
    "bad_id", ["", "C1", "C12", "C0001", "c001", "../C001", "C001\n"]
)
def test_t17_cli_malformed_case_id_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_id: str
) -> None:
    events = _patch_cli_infra(monkeypatch, tmp_path)
    split_file = _write_split_file(tmp_path)

    code = cli_module.main(["run", "--case", bad_id, "--split-file", str(split_file)])

    assert code == cli_module.EXIT_USAGE and events == []


def test_t17_cli_max_case_tokens_below_config_sets_forced_search_in_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _patch_cli_infra(monkeypatch, tmp_path, agent_max_case_tokens=5_000)
    split_file = _write_split_file(tmp_path)
    case_docs, pol_docs, facts, plan = _full_case_fixture(search_mode=True)

    def _fake_ctx(
        settings: Settings, started_mono: float, reranker_holder: list[Reranker]
    ) -> AgentContext:
        del started_mono, reranker_holder
        return _ctx(
            settings,
            _FakeIndex(
                case_docs=case_docs,
                policy_by_keyword=pol_docs,
                case_matches=[case_docs[1]],
            ),
            _SimpleModels(
                lambda _r, s, _m: (
                    facts
                    if s is ExtractedFacts
                    else plan
                    if s is IssuePlan
                    else GradeResult(
                        grades=[
                            ChunkGrade(id="health:v2:4.1.ii#0001", grade="relevant"),
                            ChunkGrade(id="health:v2:4.2#0001", grade="relevant"),
                            ChunkGrade(id="health:v2:3.1#0001", grade="irrelevant"),
                            ChunkGrade(id="C001/C001-D02#0001", grade="relevant"),
                        ],
                        sufficient=True,
                        missing=None,
                    )
                )
            ),
        )

    monkeypatch.setattr(cli_module, "_build_runtime_context", _fake_ctx)

    out_low = tmp_path / "runs_low"
    code_low = cli_module.main(
        [
            "run",
            "--case",
            "C001",
            "--max-case-tokens",
            "10",
            "--out",
            str(out_low),
            "--split-file",
            str(split_file),
        ]
    )
    assert code_low == cli_module.EXIT_COMPLETE
    saved_low = json.loads(
        next(out_low.glob("C001-*.json")).read_text(encoding="utf-8")
    )
    assert saved_low["forced_search"] is True and saved_low["case_mode"] == "search"

    out_eq = tmp_path / "runs_eq"
    code_eq = cli_module.main(
        [
            "run",
            "--case",
            "C001",
            "--max-case-tokens",
            "5000",
            "--out",
            str(out_eq),
            "--split-file",
            str(split_file),
        ]
    )
    assert code_eq == cli_module.EXIT_COMPLETE
    saved_eq = json.loads(next(out_eq.glob("C001-*.json")).read_text(encoding="utf-8"))
    assert saved_eq["forced_search"] is False
    assert "shutdown_tracing" in events


def test_t17_cli_calls_shutdown_tracing_when_run_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _patch_cli_infra(monkeypatch, tmp_path)
    split_file = _write_split_file(tmp_path)

    async def _boom(*args: Any, **kwargs: Any) -> RunRecord:
        del args, kwargs
        raise RuntimeError("run exploded")

    monkeypatch.setattr(cli_module, "run_case", _boom)

    with pytest.raises(RuntimeError, match="run exploded"):
        cli_module.main(
            [
                "run",
                "--case",
                "C001",
                "--out",
                str(tmp_path / "runs"),
                "--split-file",
                str(split_file),
            ]
        )

    assert "shutdown_tracing" in events and "stop_logging" in events


# ---------------------------------------------------------------------------
# T18: Determinism
# ---------------------------------------------------------------------------


def _strip_volatile(record_dict: dict[str, Any]) -> dict[str, Any]:
    cleaned = copy.deepcopy(record_dict)
    for key in ("run_id", "started_at", "finished_at", "latency_ms", "trace_id"):
        cleaned.pop(key, None)
    for outcome in cleaned.get("outcomes", []):
        outcome.pop("latency_ms", None)
    return cleaned


def test_t18_two_runs_with_same_scripted_models_produce_identical_records(
    tmp_path: Path,
) -> None:
    case_docs, pol_docs, facts, plan = _full_case_fixture(search_mode=True)

    def _execute_run(run_dir: Path, *, flip_branch_order: bool) -> RunRecord:
        settings = _settings(run_dir, agent_max_case_tokens=10, agent_digest_tokens=500)
        chat = _ScriptedChatModel(
            responder=_make_rewrite_responder(
                facts, plan, flip_branch_order=flip_branch_order
            )
        )
        models = OpenRouterModelFactory(settings, chat_model=lambda _s: chat)
        index = _FakeIndex(
            case_docs=case_docs, policy_by_keyword=pol_docs, case_matches=[case_docs[1]]
        )
        clock = _FakeClock(start=50.0 if not flip_branch_order else 999.0)
        return asyncio.run(
            run_case(
                "C001",
                context_factory=lambda _s: _ctx(settings, index, models, clock=clock),
            )
        )

    rec_1 = _execute_run(tmp_path / "r1", flip_branch_order=False)
    rec_2 = _execute_run(tmp_path / "r2", flip_branch_order=True)

    assert rec_1.run_id != rec_2.run_id
    assert rec_1.status == "complete" and rec_2.status == "complete"
    assert _strip_volatile(rec_1.to_json_dict()) == _strip_volatile(
        rec_2.to_json_dict()
    )
