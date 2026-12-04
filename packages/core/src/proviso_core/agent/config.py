"""Versioned model configuration and prompt references for the claims-dispute agent.

All model IDs, provider routing constraints, token caps, reasoning effort, timeouts and
prompt versions are defined here so nodes never hard-code LLM parameters.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from proviso_core.agent.deps import ModelRole
from proviso_core.config import Settings

ReasoningEffort = Literal["low", "medium", "high"]

AGENT_MAX_TOKENS: Final = 8_000
AGENT_REASONING_EFFORT: Final[ReasoningEffort] = "low"
AGENT_TIMEOUT_S: Final = 120.0

GRADER_MAX_TOKENS: Final = 4_000
GRADER_REASONING_EFFORT: Final[ReasoningEffort] = "low"
GRADER_TIMEOUT_S: Final = 60.0

# OpenAI models on OpenRouter are pinned to first-party / Azure providers; other models
# leave provider selection to OpenRouter so its own failover stays active.
PROVIDERS_BY_MODEL_PREFIX: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "openai/": ("openai", "azure"),
    }
)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Resolved execution limits and routing settings for one OpenRouter model.

    Attributes:
        model: OpenRouter model identifier, e.g. ``anthropic/claude-sonnet-5.5``.
        providers: Optional provider allow-list passed to OpenRouter's ``provider.only``
            field, or ``None`` to let OpenRouter choose and fail over across providers.
        max_tokens: Maximum output tokens (reasoning tokens count toward this cap).
        reasoning_effort: Reasoning budget sent to OpenRouter's ``reasoning.effort``.
        timeout_s: Per-request HTTP timeout in seconds.
    """

    model: str
    providers: tuple[str, ...] | None
    max_tokens: int
    reasoning_effort: ReasoningEffort
    timeout_s: float


@dataclass(frozen=True, slots=True)
class PromptRef:
    """Immutable reference to a versioned prompt file (``{name}-v{version}.md``).

    Attributes:
        name: Logical prompt name, e.g. ``extract_facts``.
        version: Positive integer version; bump instead of editing prompts in place.
    """

    name: str
    version: int


PROMPTS: Final[Mapping[str, PromptRef]] = MappingProxyType(
    {
        "extract_facts": PromptRef(name="extract_facts", version=1),
        "plan_issues": PromptRef(name="plan_issues", version=1),
        "grade_evidence": PromptRef(name="grade_evidence", version=3),
        "rewrite_queries": PromptRef(name="rewrite_queries", version=1),
    }
)


def _providers_for_model(model: str) -> tuple[str, ...] | None:
    """Return the provider allow-list for ``model``, or ``None`` for OpenRouter default routing."""
    for prefix, providers in PROVIDERS_BY_MODEL_PREFIX.items():
        if model.startswith(prefix):
            return providers
    return None


def model_specs(settings: Settings) -> dict[ModelRole, ModelSpec]:
    """Build primary ``ModelSpec`` entries for each agent role from ``settings``.

    Args:
        settings: Application settings supplying the configured model IDs.

    Returns:
        Mapping from ``ModelRole`` (``"agent"``, ``"grader"``) to its resolved ``ModelSpec``.
    """
    return {
        "agent": ModelSpec(
            model=settings.agent_model,
            providers=_providers_for_model(settings.agent_model),
            max_tokens=AGENT_MAX_TOKENS,
            reasoning_effort=AGENT_REASONING_EFFORT,
            timeout_s=AGENT_TIMEOUT_S,
        ),
        "grader": ModelSpec(
            model=settings.grader_model,
            providers=_providers_for_model(settings.grader_model),
            max_tokens=GRADER_MAX_TOKENS,
            reasoning_effort=GRADER_REASONING_EFFORT,
            timeout_s=GRADER_TIMEOUT_S,
        ),
    }


def fallback_spec(settings: Settings) -> ModelSpec:
    """Build the outage-fallback ``ModelSpec`` for the ``agent`` role.

    Uses the same token, reasoning and timeout limits as the primary ``agent`` model.

    Args:
        settings: Application settings supplying ``agent_fallback_model``.

    Returns:
        Resolved ``ModelSpec`` for the configured fallback model.
    """
    return ModelSpec(
        model=settings.agent_fallback_model,
        providers=_providers_for_model(settings.agent_fallback_model),
        max_tokens=AGENT_MAX_TOKENS,
        reasoning_effort=AGENT_REASONING_EFFORT,
        timeout_s=AGENT_TIMEOUT_S,
    )
