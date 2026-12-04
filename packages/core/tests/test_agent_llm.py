"""Tests for OpenRouterModelFactory, repair retry, outage fallback and usage logging."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from openrouter.errors import NoResponseError, OpenRouterDefaultError
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

import proviso_core.agent.llm as llm_module
from proviso_core.agent.config import ModelSpec
from proviso_core.agent.deps import ModelFactory
from proviso_core.agent.llm import (
    MAX_REPAIR_ERROR_CHARS,
    USAGE_LOG_FILENAME,
    OpenRouterModelFactory,
    StructuredOutputError,
    is_outage,
)
from proviso_core.config import Settings
from proviso_core.usage import bind_run_id


class _SampleOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    verdict: str
    score: int


class _ScriptedChatModel(BaseChatModel):
    """Fake BaseChatModel whose ``with_structured_output`` replays scripted outcomes."""

    script: list[dict[str, Any] | BaseException]
    calls: list[list[BaseMessage]]
    structured_kwargs: list[dict[str, Any]]

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="{}"))])

    def with_structured_output(  # type: ignore[override]
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        self.structured_kwargs.append(
            {"schema": schema, "include_raw": include_raw, **kwargs}
        )

        def _next(
            messages: LanguageModelInput,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            if isinstance(messages, Sequence):
                self.calls.append(list(messages))  # type: ignore[arg-type]
            outcome = self.script.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        async def _anext(
            messages: LanguageModelInput,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            return _next(messages, config)

        return RunnableLambda(_next, afunc=_anext)  # type: ignore[return-value]


def _make_fake(script: list[dict[str, Any] | BaseException]) -> _ScriptedChatModel:
    return _ScriptedChatModel(script=list(script), calls=[], structured_kwargs=[])


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "openrouter_api_key": SecretStr("sk-or-test-key"),
        "cache_dir": tmp_path,
    }
    values.update(overrides)
    return Settings.model_validate(values)


def _ai_message(
    content: str = '{"verdict":"ok","score":1}',
    *,
    input_tokens: int = 120,
    output_tokens: int = 30,
    cache_read: int | None = 40,
    cache_creation: int | None = 10,
    reasoning: int | None = 12,
    cost: float | None = 0.0042,
) -> AIMessage:
    usage: UsageMetadata = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    input_details: dict[str, int] = {}
    if cache_read is not None:
        input_details["cache_read"] = cache_read
    if cache_creation is not None:
        input_details["cache_creation"] = cache_creation
    if input_details:
        usage["input_token_details"] = input_details  # type: ignore[typeddict-item]
    if reasoning is not None:
        usage["output_token_details"] = {"reasoning": reasoning}
    response_metadata: dict[str, Any] = {}
    if cost is not None:
        response_metadata["cost"] = cost
    return AIMessage(
        content=content,
        usage_metadata=usage,
        response_metadata=response_metadata,
    )


def _openrouter_error(status_code: int) -> OpenRouterDefaultError:
    response = httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
        json={"error": {"code": status_code, "message": f"http {status_code}"}},
    )
    return OpenRouterDefaultError(f"http {status_code}", response)


def _read_usage_lines(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / USAGE_LOG_FILENAME
    assert path.is_file()
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_valid_output_returned_sync_and_async_with_usage_logged(
    tmp_path: Path,
) -> None:
    expected = _SampleOutput(verdict="covered", score=9)
    fake = _make_fake(
        [
            {"raw": _ai_message(), "parsed": expected, "parsing_error": None},
            {
                "raw": _ai_message(input_tokens=80, output_tokens=20, cost=0.002),
                "parsed": expected,
                "parsing_error": None,
            },
        ]
    )
    factory: ModelFactory = OpenRouterModelFactory(
        _settings(tmp_path),
        chat_model=lambda _spec: fake,
    )
    runnable = factory.structured("agent", _SampleOutput)
    secret_prompt = "CONFIDENTIAL_CLAIMANT_NAME_9911"

    sync_result = runnable.invoke([HumanMessage(content=secret_prompt)])
    with bind_run_id("run-llm-42"):
        async_result = asyncio.run(
            runnable.ainvoke([HumanMessage(content=secret_prompt)])
        )

    assert sync_result == expected
    assert async_result == expected
    assert fake.structured_kwargs == [
        {
            "schema": _SampleOutput,
            "method": "json_schema",
            "strict": True,
            "include_raw": True,
        },
        {
            "schema": _SampleOutput,
            "method": "json_schema",
            "strict": True,
            "include_raw": True,
        },
    ]

    usage_lines = _read_usage_lines(tmp_path)
    assert len(usage_lines) == 2
    first = usage_lines[0]
    assert set(first.keys()) == {
        "ts",
        "run_id",
        "kind",
        "role",
        "model",
        "schema",
        "input_tokens",
        "output_tokens",
        "cache_read",
        "cache_creation",
        "reasoning_tokens",
        "cost",
        "latency_ms",
        "repair",
    }
    assert first["run_id"] is None
    assert usage_lines[1]["run_id"] == "run-llm-42"
    assert first["kind"] == "llm"
    assert first["role"] == "agent"
    assert first["model"] == "anthropic/claude-sonnet-5.5"
    assert first["schema"] == "_SampleOutput"
    assert first["input_tokens"] == 120
    assert first["output_tokens"] == 30
    assert first["cache_read"] == 40
    assert first["cache_creation"] == 10
    assert first["reasoning_tokens"] == 12
    assert first["cost"] == pytest.approx(0.0042)
    assert isinstance(first["latency_ms"], float)
    assert first["repair"] is False

    raw_usage_text = (tmp_path / USAGE_LOG_FILENAME).read_text(encoding="utf-8")
    assert secret_prompt not in raw_usage_text


def test_invalid_then_valid_runs_single_repair_with_error_message(
    tmp_path: Path,
) -> None:
    repaired = _SampleOutput(verdict="repaired", score=7)
    bad_raw = _ai_message(content='{"verdict": "ok"}')
    fake = _make_fake(
        [
            {
                "raw": bad_raw,
                "parsed": None,
                "parsing_error": ValueError("missing required field: score"),
            },
            {
                "raw": _ai_message(content='{"verdict": "repaired", "score": 7}'),
                "parsed": repaired,
                "parsing_error": None,
            },
        ]
    )
    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=lambda _spec: fake)
    runnable = factory.structured("agent", _SampleOutput)
    initial = [HumanMessage(content="extract fields")]

    result = asyncio.run(runnable.ainvoke(initial))

    assert result == repaired
    assert len(fake.calls) == 2
    assert len(fake.calls[0]) == 1
    assert len(fake.calls[1]) == 3
    assert fake.calls[1][0] == initial[0]
    assert fake.calls[1][1] is bad_raw
    assert isinstance(fake.calls[1][2], HumanMessage)
    repair_text = str(fake.calls[1][2].content)
    assert "missing required field: score" in repair_text
    assert "validation" in repair_text.lower()

    usage_lines = _read_usage_lines(tmp_path)
    assert [line["repair"] for line in usage_lines] == [False, True]


def test_repair_error_text_is_truncated_to_limit(tmp_path: Path) -> None:
    long_error = "E" * (MAX_REPAIR_ERROR_CHARS + 500)
    repaired = _SampleOutput(verdict="ok", score=1)
    fake = _make_fake(
        [
            {
                "raw": _ai_message(content="{}"),
                "parsed": None,
                "parsing_error": ValueError(long_error),
            },
            {"raw": _ai_message(), "parsed": repaired, "parsing_error": None},
        ]
    )
    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=lambda _spec: fake)
    result = factory.structured("agent", _SampleOutput).invoke(
        [HumanMessage(content="go")]
    )

    assert result == repaired
    repair_content = str(fake.calls[1][2].content)
    assert "E" * MAX_REPAIR_ERROR_CHARS in repair_content
    assert "E" * (MAX_REPAIR_ERROR_CHARS + 1) not in repair_content


def test_invalid_twice_raises_structured_output_error_without_raw_output_or_fallback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_doc_quote = "PATIENT_SECRET_POLICY_QUOTE_XYZ"
    try:
        _SampleOutput.model_validate({"verdict": secret_doc_quote, "score": "not-int"})
    except ValidationError as validation_exc:
        parser_exc = OutputParserException(
            f"Failed to parse _SampleOutput from completion {secret_doc_quote}. Got: {validation_exc}",
            llm_output=secret_doc_quote,
        )
        parser_exc.__cause__ = validation_exc
    else:
        pytest.fail("Expected ValidationError")

    primary_fake = _make_fake(
        [
            {
                "raw": _ai_message(content=secret_doc_quote),
                "parsed": None,
                "parsing_error": parser_exc,
            },
            {
                "raw": _ai_message(content=secret_doc_quote),
                "parsed": None,
                "parsing_error": parser_exc,
            },
        ]
    )
    fallback_called = False

    def build_model(spec: ModelSpec) -> BaseChatModel:
        nonlocal fallback_called
        if spec.model == "anthropic/claude-sonnet-5.5":
            return primary_fake
        fallback_called = True
        return _make_fake([])

    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=build_model)
    runnable = factory.structured("agent", _SampleOutput)

    with caplog.at_level(logging.INFO, logger=llm_module.__name__):
        with pytest.raises(StructuredOutputError) as exc_info:
            runnable.invoke([HumanMessage(content="inspect")])

    err = exc_info.value
    assert err.model == "anthropic/claude-sonnet-5.5"
    assert err.schema_name == "_SampleOutput"
    assert "score" in err.validation_error
    assert secret_doc_quote not in err.validation_error
    assert secret_doc_quote not in str(err)
    assert fallback_called is False
    assert all(secret_doc_quote not in rec.getMessage() for rec in caplog.records)

    usage_lines = _read_usage_lines(tmp_path)
    assert len(usage_lines) == 2
    assert [line["repair"] for line in usage_lines] == [False, True]
    assert secret_doc_quote not in (tmp_path / USAGE_LOG_FILENAME).read_text(
        encoding="utf-8"
    )


def test_agent_primary_503_falls_back_and_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    expected = _SampleOutput(verdict="from-fallback", score=5)
    primary_fake = _make_fake([_openrouter_error(503)])
    fallback_fake = _make_fake(
        [{"raw": _ai_message(), "parsed": expected, "parsing_error": None}]
    )
    seen_specs: list[ModelSpec] = []

    def build_model(spec: ModelSpec) -> BaseChatModel:
        seen_specs.append(spec)
        if spec.model == "anthropic/claude-sonnet-5.5":
            return primary_fake
        if spec.model == "openai/gpt-6.2-sol":
            return fallback_fake
        raise AssertionError(f"Unexpected model {spec.model}")

    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=build_model)
    runnable = factory.structured("agent", _SampleOutput)

    with caplog.at_level(logging.WARNING, logger=llm_module.__name__):
        result = asyncio.run(runnable.ainvoke([HumanMessage(content="secret text")]))

    assert result == expected
    assert [spec.model for spec in seen_specs] == [
        "anthropic/claude-sonnet-5.5",
        "openai/gpt-6.2-sol",
    ]
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)
    assert all("secret text" not in rec.getMessage() for rec in caplog.records)

    usage_lines = _read_usage_lines(tmp_path)
    assert len(usage_lines) == 1
    assert usage_lines[0]["model"] == "openai/gpt-6.2-sol"
    assert usage_lines[0]["role"] == "agent"


def test_agent_primary_timeout_falls_back(tmp_path: Path) -> None:
    expected = _SampleOutput(verdict="timeout-fallback", score=4)
    primary_fake = _make_fake([httpx.ReadTimeout("timed out")])
    fallback_fake = _make_fake(
        [{"raw": _ai_message(), "parsed": expected, "parsing_error": None}]
    )

    def build_model(spec: ModelSpec) -> BaseChatModel:
        if spec.model == "anthropic/claude-sonnet-5.5":
            return primary_fake
        return fallback_fake

    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=build_model)
    result = factory.structured("agent", _SampleOutput).invoke(
        [HumanMessage(content="extract")]
    )

    assert result == expected
    usage_lines = _read_usage_lines(tmp_path)
    assert len(usage_lines) == 1
    assert usage_lines[0]["model"] == "openai/gpt-6.2-sol"


def test_invalid_json_output_parser_error_never_leaks_raw_output(
    tmp_path: Path,
) -> None:
    secret_raw = "SENSITIVE_CLAIM_BODY_TEXT_4422"
    try:
        json.loads(secret_raw)
    except json.JSONDecodeError as decode_exc:
        parser_exc = OutputParserException(
            f"Invalid json output: {secret_raw}",
            llm_output=secret_raw,
        )
        parser_exc.__cause__ = decode_exc
    else:
        pytest.fail("Expected JSONDecodeError")

    fake = _make_fake(
        [
            {
                "raw": _ai_message(content=secret_raw),
                "parsed": None,
                "parsing_error": parser_exc,
            },
            {
                "raw": _ai_message(content=secret_raw),
                "parsed": None,
                "parsing_error": parser_exc,
            },
        ]
    )
    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=lambda _spec: fake)

    with pytest.raises(StructuredOutputError) as exc_info:
        factory.structured("agent", _SampleOutput).invoke([HumanMessage(content="go")])

    assert secret_raw not in exc_info.value.validation_error
    assert secret_raw not in str(exc_info.value)
    assert "Invalid JSON" in exc_info.value.validation_error


def test_grader_primary_503_raises_without_fallback(tmp_path: Path) -> None:
    grader_fake = _make_fake([_openrouter_error(503)])
    built_models: list[str] = []

    def build_model(spec: ModelSpec) -> BaseChatModel:
        built_models.append(spec.model)
        return grader_fake

    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=build_model)
    runnable = factory.structured("grader", _SampleOutput)

    with pytest.raises(OpenRouterDefaultError) as exc_info:
        runnable.invoke([HumanMessage(content="grade chunks")])

    assert exc_info.value.status_code == 503
    assert built_models == ["anthropic/claude-haiku-5.5"]


def test_agent_primary_429_raises_without_fallback(tmp_path: Path) -> None:
    primary_fake = _make_fake([_openrouter_error(429)])
    built_models: list[str] = []

    def build_model(spec: ModelSpec) -> BaseChatModel:
        built_models.append(spec.model)
        return primary_fake

    factory = OpenRouterModelFactory(_settings(tmp_path), chat_model=build_model)
    runnable = factory.structured("agent", _SampleOutput)

    with pytest.raises(OpenRouterDefaultError) as exc_info:
        asyncio.run(runnable.ainvoke([HumanMessage(content="plan issues")]))

    assert exc_info.value.status_code == 429
    assert built_models == ["anthropic/claude-sonnet-5.5"]


def test_missing_or_empty_api_key_raises_when_structured_called(tmp_path: Path) -> None:
    factory_missing = OpenRouterModelFactory(
        _settings(tmp_path, openrouter_api_key=None)
    )
    with pytest.raises(ValueError, match="PROVISO_OPENROUTER_API_KEY"):
        factory_missing.structured("agent", _SampleOutput)

    factory_blank = OpenRouterModelFactory(
        _settings(tmp_path, openrouter_api_key=SecretStr("   "))
    )
    with pytest.raises(ValueError, match="PROVISO_OPENROUTER_API_KEY"):
        factory_blank.structured("grader", _SampleOutput)


def test_chat_openrouter_construction_args_via_spy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: list[dict[str, Any]] = []

    def spy_chat_openrouter(**kwargs: Any) -> BaseChatModel:
        captured_kwargs.append(kwargs)
        if kwargs["model"] == "anthropic/claude-sonnet-5.5":
            return _make_fake([_openrouter_error(503)])
        return _make_fake(
            [
                {
                    "raw": _ai_message(),
                    "parsed": _SampleOutput(verdict="ok", score=1),
                    "parsing_error": None,
                }
            ]
        )

    monkeypatch.setattr(llm_module, "ChatOpenRouter", spy_chat_openrouter)
    # The spies have no SDK client; the retry guard itself is covered by its own tests.
    monkeypatch.setattr(llm_module, "_disable_sdk_retries", lambda chat: None)

    factory = OpenRouterModelFactory(_settings(tmp_path))
    agent_runnable = factory.structured("agent", _SampleOutput)
    agent_runnable.invoke([HumanMessage(content="trigger fallback")])
    factory.structured("grader", _SampleOutput)

    assert len(captured_kwargs) == 3

    primary_args, fallback_args, grader_args = captured_kwargs

    assert primary_args["model"] == "anthropic/claude-sonnet-5.5"
    assert primary_args["max_retries"] == 0
    assert primary_args["timeout"] == 120_000
    assert primary_args["max_tokens"] == 8_000
    assert primary_args["reasoning"] == {"effort": "low"}
    assert primary_args["openrouter_provider"] == {"require_parameters": True}
    assert "temperature" not in primary_args

    assert fallback_args["model"] == "openai/gpt-6.2-sol"
    assert fallback_args["max_retries"] == 0
    assert fallback_args["timeout"] == 120_000
    assert fallback_args["max_tokens"] == 8_000
    assert fallback_args["reasoning"] == {"effort": "low"}
    assert fallback_args["openrouter_provider"] == {
        "require_parameters": True,
        "only": ["openai", "azure"],
    }
    assert "temperature" not in fallback_args

    assert grader_args["model"] == "anthropic/claude-haiku-5.5"
    assert grader_args["max_retries"] == 0
    assert grader_args["timeout"] == 60_000
    assert grader_args["max_tokens"] == 4_000
    assert grader_args["reasoning"] == {"effort": "low"}
    assert grader_args["openrouter_provider"] == {"require_parameters": True}
    assert "temperature" not in grader_args


def test_real_chat_openrouter_has_sdk_retries_disabled(tmp_path: Path) -> None:
    factory = OpenRouterModelFactory(_settings(tmp_path))
    model = factory._get_chat_model(factory._specs["agent"])
    sdk_config = model.client.sdk_configuration  # type: ignore[attr-defined]
    assert sdk_config.retry_config is None


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_openrouter_error(500), True),
        (_openrouter_error(502), True),
        (_openrouter_error(503), True),
        (_openrouter_error(504), True),
        (_openrouter_error(524), True),
        (_openrouter_error(529), True),
        (httpx.ReadTimeout("timed out"), True),
        (httpx.ConnectError("connection refused"), True),
        (NoResponseError("no response"), True),
        (TimeoutError("timed out"), True),
        (ConnectionResetError("reset"), True),
        (_openrouter_error(429), False),
        (_openrouter_error(408), False),
        (_openrouter_error(400), False),
        (_openrouter_error(401), False),
        (_openrouter_error(403), False),
        (
            StructuredOutputError(
                model="anthropic/claude-sonnet-5.5",
                schema_name="S",
                validation_error="bad",
            ),
            False,
        ),
        (ValueError("mid-stream error"), False),
    ],
)
def test_is_outage(exc: BaseException, expected: bool) -> None:
    assert is_outage(exc) is expected


def test_disable_sdk_retries_raises_when_client_layout_changes() -> None:
    from proviso_core.agent import llm as llm_module

    class _NoClient:
        client = None

    with pytest.raises(RuntimeError, match="cannot disable OpenRouter SDK retries"):
        llm_module._disable_sdk_retries(_NoClient())  # pyright: ignore[reportArgumentType, reportPrivateUsage]
