"""Tests for agent model config and versioned prompt loader."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from proviso_core.agent import prompts as prompts_pkg
from proviso_core.agent.config import (
    AGENT_MAX_TOKENS,
    AGENT_REASONING_EFFORT,
    AGENT_TIMEOUT_S,
    GRADER_MAX_TOKENS,
    GRADER_REASONING_EFFORT,
    GRADER_TIMEOUT_S,
    PROMPTS,
    PROVIDERS_BY_MODEL_PREFIX,
    ModelSpec,
    PromptRef,
    fallback_spec,
    model_specs,
)
from proviso_core.agent.prompts import PromptNotFoundError, load_prompt
from proviso_core.config import Settings


def _settings(**overrides: Any) -> Settings:
    """Build Settings from defaults plus overrides without reading .env or env vars."""
    return Settings.model_validate(overrides)


def test_default_model_specs_and_fallback_spec() -> None:
    settings = _settings()

    specs = model_specs(settings)
    fallback = fallback_spec(settings)

    assert specs["agent"] == ModelSpec(
        model="anthropic/claude-sonnet-5.5",
        providers=None,
        max_tokens=AGENT_MAX_TOKENS,
        reasoning_effort=AGENT_REASONING_EFFORT,
        timeout_s=AGENT_TIMEOUT_S,
    )
    assert specs["grader"] == ModelSpec(
        model="anthropic/claude-haiku-5.5",
        providers=None,
        max_tokens=GRADER_MAX_TOKENS,
        reasoning_effort=GRADER_REASONING_EFFORT,
        timeout_s=GRADER_TIMEOUT_S,
    )
    assert fallback == ModelSpec(
        model="openai/gpt-6.2-sol",
        providers=("openai", "azure"),
        max_tokens=AGENT_MAX_TOKENS,
        reasoning_effort=AGENT_REASONING_EFFORT,
        timeout_s=AGENT_TIMEOUT_S,
    )
    assert PROVIDERS_BY_MODEL_PREFIX["openai/"] == ("openai", "azure")


def test_model_specs_respect_settings_overrides_and_provider_mapping() -> None:
    settings = _settings(
        agent_model="openai/gpt-6.2-sol",
        agent_fallback_model="anthropic/claude-sonnet-5.5",
        grader_model="openai/gpt-6.2-mini",
    )

    specs = model_specs(settings)
    fallback = fallback_spec(settings)

    assert specs["agent"].model == "openai/gpt-6.2-sol"
    assert specs["agent"].providers == ("openai", "azure")
    assert specs["grader"].model == "openai/gpt-6.2-mini"
    assert specs["grader"].providers == ("openai", "azure")
    assert fallback.model == "anthropic/claude-sonnet-5.5"
    assert fallback.providers is None


def test_all_registered_prompts_load_with_stable_sha256() -> None:
    expected_names = {
        "extract_facts",
        "plan_issues",
        "grade_evidence",
        "rewrite_queries",
    }
    assert set(PROMPTS.keys()) == expected_names

    prompts_dir = Path(prompts_pkg.__file__).parent
    for key, ref in PROMPTS.items():
        assert ref == PromptRef(name=key, version=1)
        loaded_first = load_prompt(ref)
        loaded_second = load_prompt(ref)

        raw_bytes = (prompts_dir / f"{ref.name}-v{ref.version}.md").read_bytes()
        expected_sha = hashlib.sha256(raw_bytes).hexdigest()

        assert loaded_first is loaded_second
        assert loaded_first.name == ref.name
        assert loaded_first.version == ref.version
        assert loaded_first.text == raw_bytes.decode("utf-8")
        assert loaded_first.text.strip() != ""
        assert loaded_first.sha256 == expected_sha


def test_unknown_prompt_version_raises_prompt_not_found() -> None:
    with pytest.raises(PromptNotFoundError):
        load_prompt(PromptRef(name="extract_facts", version=99))


def test_unknown_prompt_name_raises_prompt_not_found() -> None:
    with pytest.raises(PromptNotFoundError):
        load_prompt(PromptRef(name="nonexistent_prompt", version=1))
