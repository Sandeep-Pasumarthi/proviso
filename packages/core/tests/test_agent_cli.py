"""Tests for the ``proviso run`` CLI, split guard, report formatting and cleanup."""

from __future__ import annotations

import io
import json
import sys
import time
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pytest

import proviso_core.agent.cli as cli_module
from proviso_core.agent.cli import (
    EXIT_COMPLETE,
    EXIT_FAILED,
    EXIT_INCOMPLETE,
    EXIT_USAGE,
    MAX_QUOTE_CHARS,
    format_report,
    main,
)
from proviso_core.agent.deps import AgentContext
from proviso_core.agent.facts import DocumentPolicyLookup
from proviso_core.agent.llm import OpenRouterModelFactory
from proviso_core.agent.run import EvidenceRecord, PromptRecord, RunRecord, RunStatus
from proviso_core.agent.state import (
    CaseDocument,
    CaseFacts,
    CaseSnapshot,
    FactSource,
    GoverningWording,
    Issue,
    IssueOutcome,
    PolicyFacts,
    SourcedAmount,
    SourcedDate,
    SourcedText,
)
from proviso_core.rerank import Reranker
from proviso_core.usage import UsageSummary


def _write_split_file(tmp_path: Path) -> Path:
    split_file = tmp_path / "split.json"
    split_file.write_text(
        json.dumps(
            {
                "schema": 1,
                "cases": {
                    "C001": {"split": "dev"},
                    "C003": {"split": "test"},
                },
            }
        ),
        encoding="utf-8",
    )
    return split_file


def _canned_record(
    *,
    case_id: str = "C001",
    status: RunStatus = "complete",
    forced_search: bool = False,
    long_reason: str | None = None,
    quote_sentinel: str = "LONG_QUOTE_SENTINEL_MUST_NOT_PRINT",
    error: str | None = None,
) -> RunRecord:
    src = FactSource(
        system="documents",
        chunk_id="C001/C001-D01#0001",
        doc_id="C001-D01",
        quote=f"{quote_sentinel} " + ("q" * 200),
    )
    policy = PolicyFacts(
        policy_number=SourcedText(value="PGI/HLT/2025/001", source=src),
        holder=SourcedText(value="Asha Devi", source=src),
        product=SourcedText(value="health", source=src),
        policy_period_start=SourcedDate(value=date(2025, 1, 1), source=src),
        first_inception=None,
        wordings=(GoverningWording(product="health", version="v2", kind="base"),),
        conflicts=(),
        missing=("first_inception",),
    )
    facts = CaseFacts(
        policy=policy,
        event_date=SourcedDate(value=date(2025, 5, 10), source=src),
        claim_date=None,
        decision_date=None,
        claimed_amount=SourcedAmount(value=150000, source=src),
        settled_amount=SourcedAmount(value=40000, source=src),
        diagnosis=SourcedText(value="Cataract", source=src),
        decision_reason=SourcedText(
            value=long_reason or "Cataract sub-limit applied",
            source=src,
        ),
    )
    return RunRecord(
        run_id="runabc123",
        case_id=case_id,
        status=status,
        started_at="2026-01-01T10:00:00+00:00",
        finished_at="2026-01-01T10:00:02+00:00",
        latency_ms=2000.0,
        case_mode="search" if forced_search else "whole",
        forced_search=forced_search,
        case_tokens=600,
        snapshot=CaseSnapshot(
            documents=(
                CaseDocument(
                    doc_id="C001-D01",
                    doc_type="policy_schedule",
                    chunk_count=1,
                    expected_chunks=1,
                ),
            ),
            fingerprint="abcdef",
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
                partial=1,
                irrelevant=1,
                reranked=True,
                latency_ms=250.0,
                cost_usd=0.0022,
                note=None,
            ),
        ),
        evidence=(
            EvidenceRecord(
                issue_id="I1",
                source="policy",
                chunk_id="health:v2:4.2#0001",
                attempt=1,
                rank=1,
                grade="relevant",
                clause_id="health:v2:4.2",
                doc_id=None,
                pages="5",
            ),
            EvidenceRecord(
                issue_id="I1",
                source="case",
                chunk_id="C001/C001-D02#0001",
                attempt=1,
                rank=2,
                grade="partial",
                clause_id=None,
                doc_id="C001-D02",
                pages="2",
            ),
            EvidenceRecord(
                issue_id="I1",
                source="policy",
                chunk_id="health:v2:9.9#0001",
                attempt=1,
                rank=3,
                grade="irrelevant",
                clause_id="health:v2:9.9",
                doc_id=None,
                pages="9",
            ),
        ),
        flags=("case_mode:search",) if forced_search else (),
        models={
            "agent": "anthropic/claude-sonnet-5.5",
            "grader": "anthropic/claude-haiku-5.5",
        },
        prompts={"extract_facts": PromptRecord(version=1, sha256="b" * 64)},
        trace_id="trace-xyz-123",
        usage=UsageSummary(
            llm_calls=3,
            rerank_calls=1,
            input_tokens=800,
            output_tokens=150,
            cache_read_tokens=200,
            reasoning_tokens=30,
            cost_usd=0.0123,
            unknown_cost_calls=0,
            malformed_lines=0,
        ),
        error=error,
    )


def _patch_cli_side_effects(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(cli_module, "load_dotenv", lambda: events.append("load_dotenv"))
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


def test_test_split_case_refused_without_allow_test(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _patch_cli_side_effects(monkeypatch)
    split_file = _write_split_file(tmp_path)

    code = main(["run", "--case", "C003", "--split-file", str(split_file)])

    assert code == EXIT_USAGE
    assert "--allow-test" in capsys.readouterr().err
    assert events == []


def test_test_split_case_allowed_with_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _patch_cli_side_effects(monkeypatch)
    split_file = _write_split_file(tmp_path)
    record = _canned_record(case_id="C003")

    async def _fake_run_case(case_id: str, **kwargs: Any) -> RunRecord:
        del kwargs
        assert case_id == "C003"
        return record

    monkeypatch.setattr(cli_module, "run_case", _fake_run_case)

    code = main(
        [
            "run",
            "--case",
            "C003",
            "--allow-test",
            "--out",
            str(tmp_path / "runs"),
            "--split-file",
            str(split_file),
        ]
    )

    assert code == EXIT_COMPLETE
    assert "shutdown_tracing" in events


def test_unknown_case_and_bad_case_id_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cli_side_effects(monkeypatch)
    split_file = _write_split_file(tmp_path)

    unknown_code = main(["run", "--case", "C999", "--split-file", str(split_file)])
    assert unknown_code == EXIT_USAGE
    assert "C999" in capsys.readouterr().err

    bad_code = main(["run", "--case", "case-1", "--split-file", str(split_file)])
    assert bad_code == EXIT_USAGE
    assert "invalid --case" in capsys.readouterr().err


def test_max_case_tokens_sets_forced_search_and_overrides_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cli_side_effects(monkeypatch)
    split_file = _write_split_file(tmp_path)
    seen: list[tuple[bool, int]] = []

    class _FakePineconeClient:
        def index(self, *, name: str) -> Any:
            return {"index_name": name}

    monkeypatch.setattr(cli_module, "get_client", lambda _s: _FakePineconeClient())

    async def _fake_run_case(
        case_id: str,
        *,
        context_factory: Callable[[float], AgentContext],
        forced_search: bool = False,
        on_update: Callable[[str, Mapping[str, object]], None] | None = None,
    ) -> RunRecord:
        del on_update
        ctx = context_factory(100.0)
        assert ctx.clock is time.monotonic
        assert ctx.deadline == pytest.approx(100.0 + ctx.settings.agent_deadline_s)
        assert isinstance(ctx.reranker, Reranker)
        assert isinstance(ctx.models, OpenRouterModelFactory)
        assert isinstance(ctx.policy_lookup, DocumentPolicyLookup)
        seen.append((forced_search, ctx.settings.agent_max_case_tokens))
        return _canned_record(case_id=case_id, forced_search=forced_search)

    monkeypatch.setattr(cli_module, "run_case", _fake_run_case)

    low_code = main(
        [
            "run",
            "--case",
            "C001",
            "--max-case-tokens",
            "500",
            "--out",
            str(tmp_path / "runs"),
            "--split-file",
            str(split_file),
        ]
    )
    high_code = main(
        [
            "run",
            "--case",
            "C001",
            "--max-case-tokens",
            "50000",
            "--out",
            str(tmp_path / "runs"),
            "--split-file",
            str(split_file),
        ]
    )

    assert low_code == EXIT_COMPLETE
    assert high_code == EXIT_COMPLETE
    assert seen == [(True, 500), (False, 50000)]


def test_printed_report_has_expected_lines_truncates_long_text_and_hides_sentinels(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _patch_cli_side_effects(monkeypatch)
    split_file = _write_split_file(tmp_path)
    long_reason = "R" * (MAX_QUOTE_CHARS + 60)
    quote_sentinel = "CHUNK_OR_QUOTE_SENTINEL_991122"
    canned = _canned_record(
        long_reason=long_reason,
        quote_sentinel=quote_sentinel,
    )

    async def _fake_run_case(
        case_id: str,
        *,
        context_factory: Callable[[float], AgentContext],
        forced_search: bool = False,
        on_update: Callable[[str, Mapping[str, object]], None] | None = None,
    ) -> RunRecord:
        del case_id, context_factory, forced_search
        assert on_update is not None
        on_update("load_case", {"case_mode": "whole", "case_tokens": 600})
        on_update("investigate_issue", {"outcomes": list(canned.outcomes)})
        return canned

    monkeypatch.setattr(cli_module, "run_case", _fake_run_case)

    code = main(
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
    out = capsys.readouterr().out

    assert code == EXIT_COMPLETE
    assert "[load_case] mode=whole tokens=600" in out
    assert "[investigate_issue] I1 (sufficient)" in out
    assert "Mode: whole" in out
    assert "policy_number: PGI/HLT/2025/001 [C001/C001-D01#0001]" in out
    assert "health v2 (base)" in out
    assert "Flags: none" in out
    assert "status=sufficient attempts=1 rewrites=0 queries=1" in out
    assert "relevant policy health:v2:4.2" in out
    assert "partial case C001-D02 p2" in out
    assert "health:v2:9.9" not in out  # irrelevant evidence omitted from report
    assert "llm_calls=3 rerank_calls=1" in out
    assert "Cost: $0.0123" in out
    assert "Trace ID: trace-xyz-123" in out
    assert "C001-runabc123.json" in out
    assert "\x1b[" not in out
    assert quote_sentinel not in out
    assert long_reason not in out
    assert ("R" * (MAX_QUOTE_CHARS - 3) + "...") in out
    assert "shutdown_tracing" in events

    # Also verify format_report directly for incomplete/failed statuses.
    report_str = format_report(canned, tmp_path / "runs" / "C001-runabc123.json")
    assert "Case: C001" in report_str


def test_shutdown_tracing_called_on_failed_incomplete_and_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split_file = _write_split_file(tmp_path)

    # 1. Incomplete record -> exit 3, shutdown_tracing called.
    events_inc = _patch_cli_side_effects(monkeypatch)

    async def _incomplete_run(case_id: str, **kwargs: Any) -> RunRecord:
        del kwargs
        return _canned_record(case_id=case_id, status="incomplete")

    monkeypatch.setattr(cli_module, "run_case", _incomplete_run)
    code_inc = main(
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
    assert code_inc == EXIT_INCOMPLETE
    assert "shutdown_tracing" in events_inc

    # 2. Failed record -> exit 1, shutdown_tracing called.
    events_fail = _patch_cli_side_effects(monkeypatch)

    async def _failed_run(case_id: str, **kwargs: Any) -> RunRecord:
        del kwargs
        return _canned_record(
            case_id=case_id, status="failed", error="CaseNotFoundError"
        )

    monkeypatch.setattr(cli_module, "run_case", _failed_run)
    code_fail = main(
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
    assert code_fail == EXIT_FAILED
    assert "shutdown_tracing" in events_fail

    # 3. Unhandled exception -> shutdown_tracing still called in finally.
    events_exc = _patch_cli_side_effects(monkeypatch)

    async def _exploding_run(case_id: str, **kwargs: Any) -> RunRecord:
        del case_id, kwargs
        raise RuntimeError("boom")

    monkeypatch.setattr(cli_module, "run_case", _exploding_run)
    with pytest.raises(RuntimeError, match="boom"):
        main(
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
    assert "shutdown_tracing" in events_exc


def test_main_reconfigures_utf8_streams_when_text_io_wrapper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeTextIOWrapper(io.TextIOWrapper):
        def __init__(self) -> None:
            super().__init__(io.BytesIO(), encoding="ascii")
            self.reconfigure_calls: list[dict[str, Any]] = []

        def reconfigure(self, **kwargs: Any) -> None:
            self.reconfigure_calls.append(kwargs)
            super().reconfigure(**kwargs)

    fake_stdout = _FakeTextIOWrapper()
    fake_stderr = _FakeTextIOWrapper()
    monkeypatch.setattr(sys, "stdout", fake_stdout)
    monkeypatch.setattr(sys, "stderr", fake_stderr)
    _patch_cli_side_effects(monkeypatch)
    split_file = _write_split_file(tmp_path)

    code = main(["run", "--case", "C003", "--split-file", str(split_file)])

    assert code == EXIT_USAGE
    assert fake_stdout.reconfigure_calls == [{"encoding": "utf-8", "errors": "replace"}]
    assert fake_stderr.reconfigure_calls == [{"encoding": "utf-8", "errors": "replace"}]
