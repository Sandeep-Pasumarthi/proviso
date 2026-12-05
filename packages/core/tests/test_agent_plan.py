"""Unit and end-to-end node tests for ``validate_plan``, ``extract_facts`` and ``plan_issues``."""

from __future__ import annotations

import asyncio
import logging
import shutil
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, cast

import pytest
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pinecone.models.documents.responses import (
    FetchDocumentsResponse,
    SearchDocumentsResponse,
)

from proviso_core.agent.config import PROMPTS
from proviso_core.agent.deps import AgentContext, ModelRole, SchemaT
from proviso_core.agent.facts import (
    DocumentPolicyLookup,
    ExtractedFacts,
    ExtractedValue,
)
from proviso_core.agent.nodes.intake import (
    IssuePlan,
    PlannedIssue,
    extract_facts,
    plan_issues,
    validate_plan,
)
from proviso_core.agent.prompts import load_prompt
from proviso_core.agent.state import (
    CaseChunk,
    CaseFacts,
    CaseMode,
    CaseState,
    FactSource,
    GoverningWording,
    PolicyFacts,
    SourcedAmount,
    SourcedDate,
    SourcedText,
)
from proviso_core.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[3]
REPO_MANIFEST = REPO_ROOT / "data" / "policies" / "manifest.json"


class _UnusedDocuments:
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
        raise AssertionError("index should not be called by extract_facts/plan_issues")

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
        raise AssertionError("index should not be called by extract_facts/plan_issues")


class _UnusedIndex:
    def __init__(self) -> None:
        self.documents = _UnusedDocuments()


class _ScriptedModelFactory:
    """Fake ``ModelFactory`` returning ``RunnableLambda`` runnables with scripted outputs."""

    def __init__(self, responses: Mapping[type[Any], Any]) -> None:
        self._responses = dict(responses)
        self.calls: list[tuple[ModelRole, type[Any], list[BaseMessage]]] = []

    def structured(
        self, role: ModelRole, schema: type[SchemaT]
    ) -> Runnable[Sequence[BaseMessage], SchemaT]:
        def _invoke(messages: Sequence[BaseMessage]) -> SchemaT:
            self.calls.append((role, schema, list(messages)))
            return cast(SchemaT, self._responses[schema])

        async def _ainvoke(messages: Sequence[BaseMessage]) -> SchemaT:
            return _invoke(messages)

        return RunnableLambda(_invoke, afunc=_ainvoke)


def _setup_dirs(tmp_path: Path) -> tuple[Path, Path]:
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    shutil.copy2(REPO_MANIFEST, policies_dir / "manifest.json")

    sops_dir = tmp_path / "sops"
    sops_dir.mkdir()
    (sops_dir / "complaint-handling.md").write_text(
        "# Complaint Handling SOP\nCOMPLAINT_SOP_MARKER\n", encoding="utf-8"
    )
    (sops_dir / "health-claims.md").write_text(
        "# Health Claims SOP\nHEALTH_SOP_MARKER\n", encoding="utf-8"
    )
    (sops_dir / "motor-claims.md").write_text(
        "# Motor Claims SOP\nMOTOR_SOP_MARKER\n", encoding="utf-8"
    )
    return policies_dir, sops_dir


def _chunk(
    chunk_id: str,
    *,
    doc_id: str = "C001-D01",
    doc_type: str = "policy_schedule",
    text: str = "Arogya Sanjeevani Policy",
) -> CaseChunk:
    return CaseChunk(
        id=chunk_id,
        doc_id=doc_id,
        doc_type=doc_type,
        page_start=1,
        page_end=1,
        part=1,
        text=text,
    )


def _sample_facts(product: str | None) -> CaseFacts:
    src = FactSource(
        system="documents",
        chunk_id="C001/C001-D01#0000",
        doc_id="C001-D01",
        quote="Schedule quote",
    )
    wordings = (
        (GoverningWording(product=product, version="v2", kind="base"),)
        if product in {"health", "motor"}
        else ()
    )
    policy = PolicyFacts(
        policy_number=SourcedText(value="PGI/HLT/2025/318742", source=src),
        holder=SourcedText(value="Asha Sharma", source=src),
        product=SourcedText(value=product, source=src) if product is not None else None,
        policy_period_start=SourcedDate(value=date(2025, 11, 1), source=src),
        first_inception=None,
        wordings=wordings,
        conflicts=(),
        missing=("first_inception", "settled_amount")
        if product is not None
        else ("product", "first_inception", "settled_amount"),
    )
    return CaseFacts(
        policy=policy,
        event_date=SourcedDate(value=date(2025, 12, 10), source=src),
        claim_date=None,
        decision_date=None,
        claimed_amount=SourcedAmount(value=125_000, source=src),
        settled_amount=None,
        diagnosis=SourcedText(value="Cholecystectomy", source=src),
        decision_reason=SourcedText(
            value="Pre-existing disease under Clause 4.1(ii)", source=src
        ),
    )


def test_issue_plan_schema_is_strict_with_all_fields_required() -> None:
    plan_schema = IssuePlan.model_json_schema()
    issue_schema = PlannedIssue.model_json_schema()

    assert plan_schema["additionalProperties"] is False
    assert set(plan_schema["required"]) == {"complaint_type", "issues"}
    assert issue_schema["additionalProperties"] is False
    assert set(issue_schema["required"]) == {
        "title",
        "policy_queries",
        "case_queries",
        "case_refs",
    }


def test_validate_plan_truncates_more_than_five_issues_and_assigns_ids() -> None:
    plan = IssuePlan(
        complaint_type="rejection",
        issues=[
            PlannedIssue(
                title=f"Issue {idx}",
                policy_queries=[f"waiting period query {idx}"],
                case_queries=[],
                case_refs=["C001/C001-D01#0000"],
            )
            for idx in range(1, 8)
        ],
    )

    issues, flags = validate_plan(
        plan,
        case_mode="whole",
        chunk_ids={"C001/C001-D01#0000"},
        source_text="waiting period",
    )

    assert [issue.issue_id for issue in issues] == ["I1", "I2", "I3", "I4", "I5"]
    assert "plan:truncated" in flags


def test_validate_plan_flags_zero_issues() -> None:
    plan = IssuePlan(complaint_type="other", issues=[])

    issues, flags = validate_plan(
        plan,
        case_mode="whole",
        chunk_ids=set(),
        source_text="",
    )

    assert issues == []
    assert flags == ["plan:no_issues"]


def test_validate_plan_strips_caps_queries_and_enforces_identifier_guard() -> None:
    # Source text contains Clause 4.1(ii) from case text and 2025-11-01 from verified facts.
    source_text = (
        "Decision letter cites Clause 4.1(ii) for pre-existing disease.\n"
        "2025-11-01\n"
        "PGI/HLT/2025/318742\n"
    )
    plan = IssuePlan(
        complaint_type="rejection",
        issues=[
            PlannedIssue(
                title="  Verify Clause 4.1(ii) application  ",
                policy_queries=[
                    "  ",
                    "Clause 4.1(ii) pre-existing disease",
                    "waiting period 2025-11-01",
                    "Clause 9.9 invented exclusion",
                    "fourth query dropped by cap",
                ],
                case_queries=[
                    "PGI/HLT/2025/318742 admission",
                    "CLM-FAKE-99999 invented ref",
                    "discharge summary",
                    "fourth case query dropped by cap",
                ],
                case_refs=["C001/C001-D01#0000"],
            ),
            PlannedIssue(
                title="Issue whose only policy query invents a clause with too few words left",
                policy_queries=["Clause 77.7 exclusion"],
                case_queries=["discharge summary"],
                case_refs=[],
            ),
        ],
    )

    issues, flags = validate_plan(
        plan,
        case_mode="search",
        chunk_ids={"C001/C001-D01#0000"},
        source_text=source_text,
    )

    assert len(issues) == 1
    issue = issues[0]
    assert issue.issue_id == "I1"
    assert issue.title == "Verify Clause 4.1(ii) application"
    assert issue.policy_queries == (
        "Clause 4.1(ii) pre-existing disease",
        "waiting period 2025-11-01",
        "invented exclusion",
    )
    assert issue.case_queries == (
        "PGI/HLT/2025/318742 admission",
        "invented ref",
        "discharge summary",
    )
    assert issue.case_refs == ()
    assert "plan:policy_queries_truncated:I1" in flags
    assert "plan:case_queries_truncated:I1" in flags
    assert "plan:invented_identifier:I1" in flags
    assert "plan:invented_identifier:I2" in flags
    assert "plan:no_policy_query:I2" in flags


def test_validate_plan_whole_vs_search_mode_filtering() -> None:
    plan = IssuePlan(
        complaint_type="deduction",
        issues=[
            PlannedIssue(
                title="Check room rent limit",
                policy_queries=["room rent limit proportionate deduction"],
                case_queries=["hospital bill room rent"],
                case_refs=[
                    "C001/C001-D01#0000",
                    "C001/C001-D99#0000",
                    "C001/C001-D01#0000",
                ],
            )
        ],
    )

    whole_issues, whole_flags = validate_plan(
        plan,
        case_mode="whole",
        chunk_ids={"C001/C001-D01#0000"},
        source_text="hospital bill",
    )
    assert len(whole_issues) == 1
    assert whole_issues[0].case_queries == ()
    assert whole_issues[0].case_refs == ("C001/C001-D01#0000",)
    assert whole_flags == ["plan:unknown_case_ref:I1"]

    search_plan = IssuePlan(
        complaint_type="deduction",
        issues=[
            PlannedIssue(
                title="Check room rent limit",
                policy_queries=["room rent limit proportionate deduction"],
                case_queries=[],
                case_refs=["C001/C001-D01#0000"],
            )
        ],
    )
    search_issues, search_flags = validate_plan(
        search_plan,
        case_mode="search",
        chunk_ids={"C001/C001-D01#0000"},
        source_text="hospital bill",
    )
    assert len(search_issues) == 1
    assert search_issues[0].case_refs == ()
    assert search_issues[0].case_queries == ()
    assert search_flags == ["plan:no_case_query:I1"]


def test_validate_plan_all_issues_dropped_emits_no_issues_flag() -> None:
    plan = IssuePlan(
        complaint_type="rejection",
        issues=[
            PlannedIssue(
                title="Bad issue",
                policy_queries=["Clause 99.9 exclusion"],
                case_queries=[],
                case_refs=[],
            )
        ],
    )

    issues, flags = validate_plan(
        plan,
        case_mode="whole",
        chunk_ids=set(),
        source_text="no clause here",
    )

    assert issues == []
    assert "plan:no_issues" in flags
    assert "plan:no_policy_query:I1" in flags
    assert "plan:invented_identifier:I1" in flags


def test_validate_plan_strips_invented_policy_number_and_preserves_issue() -> None:
    plan = IssuePlan(
        complaint_type="delay",
        issues=[
            PlannedIssue(
                title="Delay in claim settlement",
                policy_queries=["PGI/HLT/9999/000001 claim settlement delay interest"],
                case_queries=[],
                case_refs=[],
            )
        ],
    )

    issues, flags = validate_plan(
        plan,
        case_mode="whole",
        chunk_ids=set(),
        source_text="Claim settlement delayed beyond 30 days.",
    )

    assert len(issues) == 1
    assert issues[0].policy_queries == ("claim settlement delay interest",)
    assert flags == ["plan:invented_identifier:I1"]


def test_validate_plan_deduplicates_stripped_queries_before_cap() -> None:
    plan = IssuePlan(
        complaint_type="rejection",
        issues=[
            PlannedIssue(
                title="Waiting period check",
                policy_queries=[
                    "Clause 99.9 waiting period",
                    "Clause 88.8 waiting period",
                    "room rent limit",
                    "cataract sub-limit",
                ],
                case_queries=[],
                case_refs=[],
            )
        ],
    )

    issues, flags = validate_plan(
        plan,
        case_mode="whole",
        chunk_ids=set(),
        source_text="no clauses here",
    )

    assert len(issues) == 1
    assert issues[0].policy_queries == (
        "waiting period",
        "room rent limit",
        "cataract sub-limit",
    )
    assert flags == ["plan:invented_identifier:I1"]


def test_plan_issues_grounds_policy_clause_refs_but_strips_case_clause_refs(
    tmp_path: Path,
) -> None:
    _, sops_dir = _setup_dirs(tmp_path)
    real_policies_dir = REPO_ROOT / "data" / "policies"
    chunk = _chunk(
        "C001/C001-D01#0000",
        text="Claimant seeks settlement delay interest after hospitalisation.",
    )
    facts = _sample_facts("health")
    scripted_plan = IssuePlan(
        complaint_type="delay",
        issues=[
            PlannedIssue(
                title="Claim settlement timeline",
                policy_queries=["Section 7.1 claim settlement timeline"],
                case_queries=["Section 7.1 discharge summary"],
                case_refs=[],
            )
        ],
    )
    models = _ScriptedModelFactory({IssuePlan: scripted_plan})
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        policies_dir=real_policies_dir,
        sops_dir=sops_dir,
    )
    ctx = AgentContext(
        settings=settings,
        index=_UnusedIndex(),
        reranker=None,
        models=models,
        policy_lookup=DocumentPolicyLookup(real_policies_dir),
        clock=lambda: 0.0,
        deadline=300.0,
    )
    state: CaseState = {
        "case_id": "C001",
        "case_mode": "search",
        "case_chunks": [chunk],
        "facts": facts,
    }

    update = asyncio.run(plan_issues(state, Runtime(context=ctx)))

    assert len(update["issues"]) == 1
    # Policy query keeps "Section 7.1" grounded in health v2 wording.
    assert update["issues"][0].policy_queries == (
        "Section 7.1 claim settlement timeline",
    )
    # Case query is not wording-grounded, so "Section 7.1" is stripped and flagged.
    assert update["issues"][0].case_queries == ("discharge summary",)
    assert update["flags"] == ["plan:invented_identifier:I1"]


@pytest.mark.parametrize(
    ("product", "case_mode", "expect_health", "expect_motor"),
    [
        ("health", "whole", True, False),
        ("motor", "search", False, True),
        (None, "search", True, True),
    ],
)
def test_plan_issues_node_selects_sops_states_mode_and_omits_text_from_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    product: str | None,
    case_mode: CaseMode,
    expect_health: bool,
    expect_motor: bool,
) -> None:
    policies_dir, sops_dir = _setup_dirs(tmp_path)
    secret_chunk_text = (
        "SECRET-PATIENT-RECORD-998877 Decision cites Clause 4.1(ii) on 10/12/2025."
    )
    chunk = _chunk("C001/C001-D01#0000", text=secret_chunk_text)
    facts = _sample_facts(product)

    scripted_plan = IssuePlan(
        complaint_type="rejection",
        issues=[
            PlannedIssue(
                title="Check Clause 4.1(ii) exclusion",
                policy_queries=["Clause 4.1(ii) pre-existing disease 2025-12-10"],
                case_queries=["discharge summary 2025-12-10"]
                if case_mode == "search"
                else [],
                case_refs=[chunk.id] if case_mode == "whole" else [],
            )
        ],
    )
    models = _ScriptedModelFactory({IssuePlan: scripted_plan})
    settings = Settings.model_validate(
        {"policies_dir": policies_dir, "sops_dir": sops_dir}
    )
    ctx = AgentContext(
        settings=settings,
        index=_UnusedIndex(),
        reranker=None,
        models=models,
        policy_lookup=DocumentPolicyLookup(policies_dir),
        clock=lambda: 0.0,
        deadline=300.0,
    )
    state: CaseState = {
        "case_id": "C001",
        "case_mode": case_mode,
        "case_chunks": [chunk],
        "facts": facts,
    }

    with caplog.at_level(logging.DEBUG, logger="proviso_core.agent.nodes.intake"):
        update = asyncio.run(plan_issues(state, Runtime(context=ctx)))

    assert update["complaint_type"] == "rejection"
    assert len(update["issues"]) == 1
    assert update["issues"][0].issue_id == "I1"
    # Date 2025-12-10 came from verified facts (chunk printed 10/12/2025), so guard keeps it.
    assert update["issues"][0].policy_queries == (
        "Clause 4.1(ii) pre-existing disease 2025-12-10",
    )
    assert update["flags"] == []

    assert len(models.calls) == 1
    role, schema, messages = models.calls[0]
    assert role == "agent"
    assert schema is IssuePlan
    system_text = str(messages[0].content)
    user_text = str(messages[1].content)

    plan_prompt = load_prompt(PROMPTS["plan_issues"])
    assert plan_prompt.text.strip() in system_text
    assert "COMPLAINT_SOP_MARKER" in system_text
    assert ("HEALTH_SOP_MARKER" in system_text) is expect_health
    assert ("MOTOR_SOP_MARKER" in system_text) is expect_motor

    assert f"Mode: {case_mode}" in user_text
    assert "PGI/HLT/2025/318742" in user_text
    assert chunk.id in user_text
    assert "Missing facts:" in user_text
    assert "<case_document " in user_text

    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.__dict__["prompt_name"] == plan_prompt.name
    assert record.__dict__["prompt_version"] == plan_prompt.version
    assert record.__dict__["prompt_sha256"] == plan_prompt.sha256
    assert "SECRET-PATIENT-RECORD-998877" not in caplog.text
    assert "Asha Sharma" not in caplog.text
    assert "COMPLAINT_SOP_MARKER" not in caplog.text


def test_extract_facts_and_plan_issues_end_to_end_in_state_graph(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    policies_dir, sops_dir = _setup_dirs(tmp_path)
    schedule = _chunk(
        "C010/C010-D01#0000",
        doc_id="C010-D01",
        doc_type="policy_schedule",
        text=(
            "Arogya Sanjeevani Policy Schedule\n"
            "Policy Number: PGI/HLT/2025/900123\n"
            "Policyholder: Meera Nair\n"
            "Continuous Cover Since: 01/04/2021\n"
            "Policy Period: 01/11/2025 to 31/10/2026\n"
        ),
    )
    decision = _chunk(
        "C010/C010-D02#0000",
        doc_id="C010-D02",
        doc_type="decision_letter",
        text=(
            "Claims Department Decision dated 15/01/2026.\n"
            "Claimed Amount: Rs. 1,25,000. Approved: Rs. 0.\n"
            "Rejected under Clause 4.1(ii) pre-existing disease.\n"
        ),
    )

    scripted_facts = ExtractedFacts(
        policy_number=ExtractedValue(
            value="PGI/HLT/2025/900123",
            chunk_id=schedule.id,
            quote="Policy Number: PGI/HLT/2025/900123",
        ),
        holder=ExtractedValue(
            value="Meera Nair",
            chunk_id=schedule.id,
            quote="Policyholder: Meera Nair",
        ),
        product=ExtractedValue(
            value="health",
            chunk_id=schedule.id,
            quote="Arogya Sanjeevani Policy Schedule",
        ),
        policy_period_start=ExtractedValue(
            value="2025-11-01",
            chunk_id=schedule.id,
            quote="Policy Period: 01/11/2025 to 31/10/2026",
        ),
        first_inception=ExtractedValue(
            value="2021-04-01",
            chunk_id=schedule.id,
            quote="Continuous Cover Since: 01/04/2021",
        ),
        event_date=None,
        claim_date=None,
        decision_date=ExtractedValue(
            value="2026-01-15",
            chunk_id=decision.id,
            quote="Decision dated 15/01/2026.",
        ),
        claimed_amount=ExtractedValue(
            value="125000",
            chunk_id=decision.id,
            quote="Claimed Amount: Rs. 1,25,000.",
        ),
        settled_amount=ExtractedValue(
            value="0",
            chunk_id=decision.id,
            quote="Approved: Rs. 0.",
        ),
        diagnosis=ExtractedValue(
            value="Hallucinated diagnosis",
            chunk_id=decision.id,
            quote="This quote does not appear in the chunk",
        ),
        decision_reason=ExtractedValue(
            value="Clause 4.1(ii) pre-existing disease",
            chunk_id=decision.id,
            quote="Rejected under Clause 4.1(ii) pre-existing disease.",
        ),
        conflicts=[],
    )
    scripted_plan = IssuePlan(
        complaint_type="rejection",
        issues=[
            PlannedIssue(
                title="Does Clause 4.1(ii) apply given continuous cover since 2021-04-01?",
                policy_queries=["Clause 4.1(ii) pre-existing disease waiting period"],
                case_queries=[],
                case_refs=[schedule.id, decision.id],
            )
        ],
    )

    models = _ScriptedModelFactory(
        {
            ExtractedFacts: scripted_facts,
            IssuePlan: scripted_plan,
        }
    )
    settings = Settings.model_validate(
        {"policies_dir": policies_dir, "sops_dir": sops_dir}
    )
    ctx = AgentContext(
        settings=settings,
        index=_UnusedIndex(),
        reranker=None,
        models=models,
        policy_lookup=DocumentPolicyLookup(policies_dir),
        clock=lambda: 0.0,
        deadline=300.0,
    )

    builder: StateGraph[CaseState, AgentContext] = StateGraph(
        CaseState, context_schema=AgentContext
    )
    builder.add_node("extract_facts", extract_facts)
    builder.add_node("plan_issues", plan_issues)
    builder.add_edge(START, "extract_facts")
    builder.add_edge("extract_facts", "plan_issues")
    builder.add_edge("plan_issues", END)
    graph = builder.compile()

    initial: CaseState = {
        "case_id": "C010",
        "case_mode": "whole",
        "case_chunks": [schedule, decision],
    }

    with caplog.at_level(logging.DEBUG, logger="proviso_core.agent.nodes.intake"):
        final = asyncio.run(graph.ainvoke(initial, context=ctx))

    facts = final["facts"]
    assert facts.policy.wordings == (
        GoverningWording(product="health", version="v2", kind="base"),
    )
    assert facts.diagnosis is None
    assert "diagnosis" in facts.policy.missing
    assert "unverified_fact:diagnosis" in final["flags"]
    assert final["complaint_type"] == "rejection"
    assert [issue.issue_id for issue in final["issues"]] == ["I1"]
    assert final["issues"][0].case_refs == (schedule.id, decision.id)

    # Check extract_facts message layout.
    extract_role, extract_schema, extract_msgs = models.calls[0]
    assert extract_role == "agent"
    assert extract_schema is ExtractedFacts
    extract_prompt = load_prompt(PROMPTS["extract_facts"])
    assert extract_prompt.text.strip() in str(extract_msgs[0].content)
    assert "COMPLAINT_SOP_MARKER" in str(extract_msgs[0].content)
    assert "<case_document " in str(extract_msgs[1].content)

    # Check extract_facts log metadata and zero text/value leakage.
    extract_log = caplog.records[0]
    assert extract_log.__dict__["prompt_name"] == extract_prompt.name
    assert extract_log.__dict__["prompt_version"] == extract_prompt.version
    assert extract_log.__dict__["prompt_sha256"] == extract_prompt.sha256
    assert extract_log.__dict__["verified_count"] == 9
    assert extract_log.__dict__["unverified_count"] == 1
    assert extract_log.__dict__["missing_count"] == 3
    for forbidden in (
        "Meera Nair",
        "PGI/HLT/2025/900123",
        "Arogya Sanjeevani",
        "Hallucinated diagnosis",
        "COMPLAINT_SOP_MARKER",
    ):
        assert forbidden not in caplog.text
        assert all(
            forbidden not in str(v)
            for rec in caplog.records
            for v in rec.__dict__.values()
        )
