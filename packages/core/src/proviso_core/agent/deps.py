"""Run-time dependencies injected into graph nodes through LangGraph's ``context_schema``.

Nodes never build clients themselves; tests pass fakes here and run with no network.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from proviso_core.agent.policy import PolicyLookup
from proviso_core.config import Settings
from proviso_core.retrieval import Reranking, SearchIndex

ModelRole = Literal["agent", "grader"]
"""``agent``: extraction, planning and rewriting. ``grader``: the cheap batch chunk grader."""

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class ModelFactory(Protocol):
    """Builds structured-output model calls for a role (one factory for all chat models)."""

    def structured(
        self, role: ModelRole, schema: type[SchemaT]
    ) -> Runnable[Sequence[BaseMessage], SchemaT]:
        """Return a runnable that sends messages and returns a validated ``schema`` instance.

        The runnable owns the provider settings, the single repair retry on invalid output and
        the fallback model; it raises a typed error when the output stays invalid.
        """
        ...


@dataclass(frozen=True, slots=True)
class AgentContext:
    """Everything a node needs besides the state.

    Attributes:
        settings: Application settings (models, limits).
        index: Pinecone index handle; only ``proviso_core.retrieval`` functions use it.
        reranker: Cross-encoder reranker for hybrid search (D19), or ``None`` to skip reranking.
        models: Chat-model factory.
        policy_lookup: Resolves the policy facts (D23).
        clock: Monotonic clock in seconds; injectable so limits test without sleeping.
        deadline: Monotonic time after which no new retrieval attempt starts.
    """

    settings: Settings
    index: SearchIndex
    reranker: Reranking | None
    models: ModelFactory
    policy_lookup: PolicyLookup
    clock: Callable[[], float]
    deadline: float
