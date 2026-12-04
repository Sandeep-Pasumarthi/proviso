"""Bounded LangGraph workflow wiring intake, parallel issue investigation and merge.

Targets ``langgraph`` 1.2.25:

* ``StateGraph(CaseState, context_schema=AgentContext)`` injects run-time
  dependencies into nodes via ``Runtime[AgentContext]``.
* ``extract_facts``, ``plan_issues`` and ``investigate_issue`` attach
  :data:`NODE_RETRY` and per-attempt :class:`TimeoutPolicy` run timeouts.
* ``investigate_issue`` registers :func:`investigate_error` via
  ``add_node(..., error_handler=...)``. In LangGraph 1.2.25, when a ``Send``
  branch fails after retries are exhausted, the error handler receives the
  failing branch's :class:`IssueTask` as ``state`` and a :class:`NodeError`
  as ``error``. Returning ``Command(update=..., goto="merge_evidence")`` ensures
  ``merge_evidence`` still runs even if every issue branch fails.
"""

from __future__ import annotations

import logging
from typing import Any, Final, Literal, cast

from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Send, TimeoutPolicy

from proviso_core.agent.deps import AgentContext
from proviso_core.agent.nodes.intake import extract_facts, load_case, plan_issues
from proviso_core.agent.nodes.investigate import investigate_issue
from proviso_core.agent.nodes.merge import merge_evidence
from proviso_core.agent.retry import NODE_RETRY
from proviso_core.agent.state import CaseState, IssueOutcome, IssueTask

logger = logging.getLogger(__name__)

NODE_LOAD_CASE: Final = "load_case"
NODE_EXTRACT_FACTS: Final = "extract_facts"
NODE_PLAN_ISSUES: Final = "plan_issues"
NODE_INVESTIGATE_ISSUE: Final = "investigate_issue"
NODE_MERGE_EVIDENCE: Final = "merge_evidence"

# Per-attempt wall-clock caps for async LLM/retrieval nodes (in seconds).
EXTRACT_FACTS_TIMEOUT_S: Final = 180.0
PLAN_ISSUES_TIMEOUT_S: Final = 180.0
INVESTIGATE_ISSUE_TIMEOUT_S: Final = 240.0


def route_issues(state: CaseState) -> list[Send] | str:
    """Fan out one ``Send`` branch per planned issue, or skip straight to merge.

    Args:
        state: Graph state populated by ``load_case``, ``extract_facts`` and
            ``plan_issues``.

    Returns:
        A list of ``Send("investigate_issue", IssueTask(...))`` packets in issue
        order, or ``"merge_evidence"`` when no issues were planned.

    Raises:
        ValueError: If issues exist but required routing fields (``run_id``,
            ``case_id``, ``case_mode`` or ``facts``) are missing from state.
    """
    issues = state.get("issues") or []
    if not issues:
        return NODE_MERGE_EVIDENCE

    run_id = state.get("run_id")
    if run_id is None:
        raise ValueError("state is missing required key 'run_id'")
    case_id = state.get("case_id")
    if case_id is None:
        raise ValueError("state is missing required key 'case_id'")
    case_mode = state.get("case_mode")
    if case_mode is None:
        raise ValueError("state is missing required key 'case_mode'")
    facts = state.get("facts")
    if facts is None:
        raise ValueError("state is missing required key 'facts'")

    return [
        Send(
            NODE_INVESTIGATE_ISSUE,
            IssueTask(
                run_id=run_id,
                case_id=case_id,
                case_mode=case_mode,
                issue=issue,
                policy=facts.policy,
            ),
        )
        for issue in issues
    ]


async def investigate_error(
    state: IssueTask,
    error: NodeError,
) -> Command[Literal["merge_evidence"]]:
    """Convert an exhausted ``investigate_issue`` failure into an error outcome.

    Invoked by LangGraph 1.2.25 after ``NODE_RETRY`` has either declined to
    retry or exhausted attempts for one parallel ``Send`` branch. Records only
    the exception type name (never ``str(exc)``, which could contain document
    text) and routes the branch forward to ``merge_evidence`` so sibling issues
    and the overall run complete cleanly.

    Args:
        state: The failing branch's :class:`IssueTask` input.
        error: LangGraph :class:`NodeError` carrying the failing node name and
            exception instance.

    Returns:
        A :class:`Command` appending an error :class:`IssueOutcome` and empty
        evidence list, targeting ``"merge_evidence"``.
    """
    exc_type = type(error.error).__name__
    issue = state["issue"]
    logger.warning(
        "issue investigation failed after retries",
        extra={
            "run_id": state["run_id"],
            "case_id": state["case_id"],
            "issue_id": issue.issue_id,
            "error_type": exc_type,
        },
    )
    outcome = IssueOutcome(
        issue_id=issue.issue_id,
        status="error",
        attempts=0,
        rewrites=0,
        queries=(),
        relevant=0,
        partial=0,
        irrelevant=0,
        reranked=False,
        latency_ms=0.0,
        cost_usd=None,
        note=exc_type,
    )
    return Command(
        update={"evidence": [], "outcomes": [outcome]},
        goto=NODE_MERGE_EVIDENCE,
    )


def build_graph() -> CompiledStateGraph[CaseState, AgentContext, CaseState, CaseState]:
    """Compile the claims-dispute investigation workflow without a checkpointer.

    Topology::

        START -> load_case -> extract_facts -> plan_issues
              -> (route_issues) -> investigate_issue [parallel] -> merge_evidence -> END
                                -> merge_evidence -> END  (when zero issues)

    Returns:
        Compiled LangGraph workflow bound to :class:`CaseState` and
        :class:`AgentContext`.
    """
    builder: StateGraph[CaseState, AgentContext, CaseState, CaseState] = StateGraph(
        CaseState,
        context_schema=AgentContext,
    )

    # load_case has no retry so Pinecone errors and CaseNotFoundError propagate.
    builder.add_node(NODE_LOAD_CASE, load_case)
    builder.add_node(
        NODE_EXTRACT_FACTS,
        extract_facts,
        retry_policy=NODE_RETRY,
        timeout=TimeoutPolicy(run_timeout=EXTRACT_FACTS_TIMEOUT_S),
    )
    builder.add_node(
        NODE_PLAN_ISSUES,
        plan_issues,
        retry_policy=NODE_RETRY,
        timeout=TimeoutPolicy(run_timeout=PLAN_ISSUES_TIMEOUT_S),
    )
    # LangGraph 1.2.25's StateNode typing alias omits the `error: NodeError`
    # parameter protocol even though _runnable.py injects it at runtime.
    builder.add_node(
        NODE_INVESTIGATE_ISSUE,
        investigate_issue,
        input_schema=IssueTask,
        retry_policy=NODE_RETRY,
        error_handler=cast(Any, investigate_error),
        timeout=TimeoutPolicy(run_timeout=INVESTIGATE_ISSUE_TIMEOUT_S),
    )
    builder.add_node(NODE_MERGE_EVIDENCE, merge_evidence)

    builder.add_edge(START, NODE_LOAD_CASE)
    builder.add_edge(NODE_LOAD_CASE, NODE_EXTRACT_FACTS)
    builder.add_edge(NODE_EXTRACT_FACTS, NODE_PLAN_ISSUES)
    builder.add_conditional_edges(
        NODE_PLAN_ISSUES,
        route_issues,
        [NODE_INVESTIGATE_ISSUE, NODE_MERGE_EVIDENCE],
    )
    builder.add_edge(NODE_INVESTIGATE_ISSUE, NODE_MERGE_EVIDENCE)
    builder.add_edge(NODE_MERGE_EVIDENCE, END)

    return builder.compile()
