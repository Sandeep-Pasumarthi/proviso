"""Tests for RunRecord serialization, atomic write_record, summarize_usage and run_case errors."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langgraph.errors import NodeTimeoutError

import proviso_core.agent.run as run_module
from proviso_core.agent.config import PROMPTS
from proviso_core.agent.deps import AgentContext, ModelRole, SchemaT
from proviso_core.agent.run import (
    FLAG_LIMIT_TIMEOUT,
    RUN_RECORD_SCHEMA_VERSION,
    EvidenceRecord,
    PromptRecord,
    RunRecord,
    run_case,
    write_record,
)
from proviso_core.agent.state import (
    CaseDocument,
    CaseFacts,
    CaseSnapshot,
    EvidenceItem,
    FactSource,
    GoverningWording,
    Issue,
    IssueOutcome,
    PolicyFacts,
    SourcedAmount,
    SourcedDate,
    SourcedText,
)
from proviso_core.config import Settings
from proviso_core.usage import UsageSummary, summarize_usage


class _DummyIndex:
    @property
    def documents(self) -> Any:
        raise AssertionError("index should not be called directly in stubbed run tests")


class _DummyModels:
    def structured(
        self, role: ModelRole, schema: type[SchemaT]
    ) -> Runnable[Sequence[BaseMessage], SchemaT]:
        raise AssertionError(f"unexpected model call: {role} {schema}")


class _DummyPolicyLookup:
    async def lookup(self, *, case_id: str, stated: PolicyFacts) -> PolicyFacts:
        del case_id
        return stated


class _StepClock:
    def __init__(self, start: float = 50.0, step: float = 0.25) -> None:
        self._now = start
        self._step = step

    def __call__(self) -> float:
        current = self._now
        self._now += self._step
        return current


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(_env_file=None, cache_dir=tmp_path, **overrides)  # type: ignore[call-arg]


def _sample_facts() -> CaseFacts:
    src = FactSource(
        system="documents",
        chunk_id="C001/C001-D01#0001",
        doc_id="C001-D01",
        quote="Arogya Sanjeevani Policy start 2025-01-01",
    )
    policy = PolicyFacts(
        policy_number=SourcedText(value="PGI/HLT/2025/001", source=src),
        holder=SourcedText(value="Test Holder", source=src),
        product=SourcedText(value="health", source=src),
        policy_period_start=SourcedDate(value=date(2025, 1, 1), source=src),
        first_inception=SourcedDate(value=date(2023, 1, 1), source=src),
        wordings=(GoverningWording(product="health", version="v2", kind="base"),),
        conflicts=(),
        missing=("settled_amount",),
    )
    return CaseFacts(
        policy=policy,
        event_date=SourcedDate(value=date(2025, 5, 10), source=src),
        claim_date=SourcedDate(value=date(2025, 5, 15), source=src),
        decision_date=SourcedDate(value=date(2025, 5, 25), source=src),
        claimed_amount=SourcedAmount(value=150000, source=src),
        settled_amount=None,
        diagnosis=SourcedText(value="Cataract", source=src),
        decision_reason=SourcedText(value="Sub-limit applied", source=src),
    )


def _sample_record() -> RunRecord:
    facts = _sample_facts()
    return RunRecord(
        run_id="run123",
        case_id="C001",
        status="complete",
        started_at="2026-01-01T10:00:00+00:00",
        finished_at="2026-01-01T10:00:05+00:00",
        latency_ms=5000.0,
        case_mode="whole",
        forced_search=False,
        case_tokens=420,
        snapshot=CaseSnapshot(
            documents=(
                CaseDocument(
                    doc_id="C001-D01",
                    doc_type="policy_schedule",
                    chunk_count=2,
                    expected_chunks=2,
                ),
            ),
            fingerprint="deadbeef",
            flags=(),
        ),
        facts=facts,
        wordings=facts.policy.wordings,
        complaint_type="deduction",
        issues=(
            Issue(
                issue_id="I1",
                title="Cataract sub-limit",
                policy_queries=("cataract sub-limit",),
                case_queries=(),
                case_refs=("C001/C001-D01#0001",),
            ),
        ),
        outcomes=(
            IssueOutcome(
                issue_id="I1",
                status="sufficient",
                attempts=1,
                rewrites=0,
                queries=("policy:cataract sub-limit",),
                relevant=1,
                partial=0,
                irrelevant=0,
                reranked=True,
                latency_ms=120.5,
                cost_usd=0.0022,
                note=None,
            ),
        ),
        evidence=(
            EvidenceRecord(
                issue_id="I1",
                source="policy",
                chunk_id="health:v2:4.1#0001",
                attempt=1,
                rank=1,
                grade="relevant",
                clause_id="health:v2:4.1",
                doc_id=None,
                pages="3-4",
            ),
        ),
        flags=(),
        models={
            "agent": "anthropic/claude-sonnet-5.5",
            "grader": "anthropic/claude-haiku-5.5",
        },
        prompts={"extract_facts": PromptRecord(version=1, sha256="a" * 64)},
        trace_id=None,
        usage=UsageSummary(
            llm_calls=3,
            rerank_calls=1,
            input_tokens=1000,
            output_tokens=200,
            cache_read_tokens=300,
            reasoning_tokens=50,
            cost_usd=0.015,
            unknown_cost_calls=0,
            malformed_lines=0,
        ),
        error=None,
    )


def test_run_record_to_json_dict_round_trips_and_contains_no_chunk_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_sentinel = "CASE_CHUNK_SECRET_BODY_SENTINEL_884422"
    policy_sentinel = "POLICY_CHUNK_SECRET_BODY_SENTINEL_773311"
    facts = _sample_facts()
    evidence_with_text = EvidenceItem(
        issue_id="I1",
        source="policy",
        chunk_id="health:v2:4.1#0001",
        attempt=1,
        rank=1,
        grade="relevant",
        clause_id="health:v2:4.1",
        doc_id=None,
        page_start=3,
        page_end=4,
        text=policy_sentinel,
    )
    case_evidence_with_text = EvidenceItem(
        issue_id="I1",
        source="case",
        chunk_id="C001/C001-D02#0001",
        attempt=1,
        rank=2,
        grade="partial",
        clause_id=None,
        doc_id="C001-D02",
        page_start=2,
        page_end=2,
        text=case_sentinel,
    )

    class _FakeGraph:
        async def astream(
            self,
            initial: Mapping[str, Any],
            *,
            config: Any,
            context: AgentContext,
            stream_mode: list[str],
        ) -> AsyncIterator[tuple[str, Mapping[str, Any]]]:
            del config, context, stream_mode
            final_state = {
                **initial,
                "case_mode": "whole",
                "case_tokens": 350,
                "case_chunks": [
                    # Raw chunk text lives in CaseState but must never reach RunRecord.
                    type(
                        "Chunk", (), {"id": "C001/C001-D02#0001", "text": case_sentinel}
                    )(),
                ],
                "snapshot": CaseSnapshot(documents=(), fingerprint="abc", flags=()),
                "facts": facts,
                "complaint_type": "deduction",
                "issues": list(_sample_record().issues),
                "outcomes": list(_sample_record().outcomes),
                "evidence": [evidence_with_text, case_evidence_with_text],
                "flags": [],
            }
            yield ("updates", {"merge_evidence": {"evidence": final_state["evidence"]}})
            yield ("values", final_state)

    monkeypatch.setattr(run_module, "build_graph", lambda: _FakeGraph())
    settings = _settings(tmp_path)
    clock = _StepClock()

    record = asyncio.run(
        run_case(
            "C001",
            run_id="run-json-1",
            context_factory=lambda _started: AgentContext(
                settings=settings,
                index=_DummyIndex(),
                reranker=None,
                models=_DummyModels(),
                policy_lookup=_DummyPolicyLookup(),
                clock=clock,
                deadline=clock() + 300.0,
            ),
        )
    )

    as_dict = record.to_json_dict()
    encoded = json.dumps(as_dict)
    decoded = json.loads(encoded)

    assert decoded["schema_version"] == RUN_RECORD_SCHEMA_VERSION
    assert decoded["run_id"] == "run-json-1"
    assert decoded["case_id"] == "C001"
    assert decoded["status"] == "complete"
    assert decoded["facts"]["policy"]["policy_period_start"]["value"] == "2025-01-01"
    assert decoded["facts"]["event_date"]["value"] == "2025-05-10"
    assert decoded["wordings"] == [
        {"product": "health", "version": "v2", "kind": "base"}
    ]
    assert set(decoded["prompts"].keys()) == set(PROMPTS.keys())
    for prompt_info in decoded["prompts"].values():
        assert isinstance(prompt_info["version"], int)
        assert len(prompt_info["sha256"]) == 64

    assert len(decoded["evidence"]) == 2
    assert decoded["evidence"][0] == {
        "issue_id": "I1",
        "source": "policy",
        "chunk_id": "health:v2:4.1#0001",
        "attempt": 1,
        "rank": 1,
        "grade": "relevant",
        "clause_id": "health:v2:4.1",
        "doc_id": None,
        "pages": "3-4",
    }
    assert decoded["evidence"][1]["pages"] == "2"
    assert all("text" not in item for item in decoded["evidence"])
    assert case_sentinel not in encoded
    assert policy_sentinel not in encoded


def test_write_record_is_atomic_and_validates_filename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _sample_record()
    out_dir = tmp_path / "runs"

    written = write_record(record, out_dir)
    assert written == out_dir / "C001-run123.json"
    assert written.is_file()
    raw = written.read_text(encoding="utf-8")
    assert "\n  " in raw
    assert json.loads(raw) == record.to_json_dict()
    assert list(out_dir.glob("*.tmp")) == []

    # Failed atomic replace must preserve existing file and clean up temp file.
    def _fail_replace(src: Any, dst: Any) -> None:
        del src, dst
        raise OSError("disk full")

    monkeypatch.setattr(run_module.os, "replace", _fail_replace)
    with pytest.raises(OSError, match="disk full"):
        write_record(record, out_dir)
    assert written.read_text(encoding="utf-8") == raw
    assert list(out_dir.glob("*.tmp")) == []

    bad = replace(record, run_id="../escape")
    with pytest.raises(ValueError, match="invalid record filename"):
        write_record(bad, out_dir)


def test_summarize_usage_filters_sums_and_tolerates_missing_and_bad_lines(
    tmp_path: Path,
) -> None:
    usage_path = tmp_path / "usage.jsonl"

    # Missing file returns zeroed summary without raising.
    assert summarize_usage(usage_path, "run-1") == UsageSummary()

    lines = [
        json.dumps(
            {
                "ts": "2026-01-01T00:00:00Z",
                "run_id": "run-1",
                "kind": "llm",
                "input_tokens": 100,
                "output_tokens": 40,
                "cache_read": 25,
                "reasoning_tokens": 10,
                "cost": 0.005,
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:01Z",
                "run_id": "run-1",
                "kind": "llm",
                "input_tokens": 200,
                "output_tokens": 60,
                "cache_read": None,
                "reasoning_tokens": None,
                "cost": None,
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:02Z",
                "run_id": "run-1",
                "kind": "rerank",
                "cost": 0.0022,
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:03Z",
                "run_id": "run-other",
                "kind": "llm",
                "input_tokens": 9999,
                "output_tokens": 9999,
                "cost": 99.0,
            }
        ),
        json.dumps(
            {
                "ts": "2026-01-01T00:00:04Z",
                "run_id": None,
                "kind": "rerank",
                "cost": 0.5,
            }
        ),
        "",
        "   ",
        "{not-valid-json",
        "[1, 2, 3]",
        json.dumps({"run_id": "run-1", "kind": "unknown_kind", "cost": 0.1}),
        json.dumps(
            {
                "run_id": "run-1",
                "kind": "llm",
                "input_tokens": "bad",
                "cost": 0.1,
            }
        ),
    ]
    usage_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = summarize_usage(usage_path, "run-1")
    assert summary.llm_calls == 2
    assert summary.rerank_calls == 1
    assert summary.input_tokens == 300
    assert summary.output_tokens == 100
    assert summary.cache_read_tokens == 25
    assert summary.reasoning_tokens == 10
    assert summary.cost_usd == pytest.approx(0.0072)
    assert summary.unknown_cost_calls == 1
    assert summary.malformed_lines == 4

    # All-unknown cost calls produce cost_usd=None; explicit zero cost produces 0.0.
    unknown_path = tmp_path / "unknown.jsonl"
    unknown_path.write_text(
        json.dumps({"run_id": "r-none", "kind": "llm", "cost": None})
        + "\n"
        + json.dumps({"run_id": "r-zero", "kind": "rerank", "cost": 0.0})
        + "\n",
        encoding="utf-8",
    )
    none_summary = summarize_usage(unknown_path, "r-none")
    assert none_summary.cost_usd is None
    assert none_summary.unknown_cost_calls == 1

    zero_summary = summarize_usage(unknown_path, "r-zero")
    assert zero_summary.cost_usd == 0.0
    assert zero_summary.unknown_cost_calls == 0


def test_run_case_handles_node_timeout_and_unexpected_error_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = _settings(tmp_path)
    secret_msg = "SECRET_CLAIM_TEXT_DO_NOT_LOG_5511"

    class _TimeoutGraph:
        async def astream(
            self,
            initial: Mapping[str, Any],
            *,
            config: Any,
            context: AgentContext,
            stream_mode: list[str],
        ) -> AsyncIterator[tuple[str, Mapping[str, Any]]]:
            del config, context, stream_mode
            yield ("values", {**initial, "case_mode": "whole", "case_tokens": 111})
            raise NodeTimeoutError(
                "extract_facts", elapsed=180.1, kind="run", run_timeout=180.0
            )

    monkeypatch.setattr(run_module, "build_graph", lambda: _TimeoutGraph())
    timeout_record = asyncio.run(
        run_case(
            "C001",
            run_id="run-timeout",
            context_factory=lambda _s: AgentContext(
                settings=settings,
                index=_DummyIndex(),
                reranker=None,
                models=_DummyModels(),
                policy_lookup=_DummyPolicyLookup(),
                clock=_StepClock(),
                deadline=999.0,
            ),
        )
    )
    assert timeout_record.status == "incomplete"
    assert FLAG_LIMIT_TIMEOUT in timeout_record.flags
    assert timeout_record.case_mode == "whole"
    assert timeout_record.case_tokens == 111
    assert timeout_record.error is None

    class _CrashGraph:
        async def astream(
            self,
            initial: Mapping[str, Any],
            *,
            config: Any,
            context: AgentContext,
            stream_mode: list[str],
        ) -> AsyncIterator[tuple[str, Mapping[str, Any]]]:
            del initial, config, context, stream_mode
            if False:
                yield ("values", {})
            raise RuntimeError(secret_msg)

    monkeypatch.setattr(run_module, "build_graph", lambda: _CrashGraph())
    with caplog.at_level(logging.WARNING, logger=run_module.__name__):
        failed_record = asyncio.run(
            run_case(
                "C001",
                run_id="run-crash",
                context_factory=lambda _s: AgentContext(
                    settings=settings,
                    index=_DummyIndex(),
                    reranker=None,
                    models=_DummyModels(),
                    policy_lookup=_DummyPolicyLookup(),
                    clock=_StepClock(),
                    deadline=999.0,
                ),
            )
        )

    assert failed_record.status == "failed"
    assert failed_record.error == "RuntimeError"
    assert secret_msg not in json.dumps(failed_record.to_json_dict())
    for rec in caplog.records:
        assert secret_msg not in rec.getMessage()
        assert rec.exc_info is None
