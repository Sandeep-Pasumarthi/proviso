"""Tests for LangGraph node retry policy and ``should_retry`` classification."""

from __future__ import annotations

import httpx
import pytest
from langgraph.errors import NodeTimeoutError
from openrouter.errors import NoResponseError, OpenRouterDefaultError
from pydantic import BaseModel, ValidationError

from proviso_core.agent.llm import StructuredOutputError
from proviso_core.agent.retry import NODE_RETRY, RETRYABLE_STATUS, should_retry


class _DummyModel(BaseModel):
    count: int


def _openrouter_error(status_code: int) -> OpenRouterDefaultError:
    response = httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"),
        json={"error": {"code": status_code, "message": f"http {status_code}"}},
    )
    return OpenRouterDefaultError(f"http {status_code}", response)


def _validation_error() -> ValidationError:
    try:
        _DummyModel.model_validate({"count": "not-an-int"})
    except ValidationError as exc:
        return exc
    raise AssertionError("Expected ValidationError")


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_openrouter_error(400), False),
        (_openrouter_error(401), False),
        (_openrouter_error(402), False),
        (_openrouter_error(403), False),
        (_openrouter_error(404), False),
        (_openrouter_error(408), True),
        (_openrouter_error(413), False),
        (_openrouter_error(422), False),
        (_openrouter_error(429), True),
        (_openrouter_error(500), True),
        (_openrouter_error(502), True),
        (_openrouter_error(503), True),
        (_openrouter_error(504), True),
        (_openrouter_error(524), True),
        (_openrouter_error(529), True),
        (httpx.ReadTimeout("read timeout"), True),
        (httpx.ConnectTimeout("connect timeout"), True),
        (httpx.ConnectError("connection failed"), True),
        (httpx.ReadError("socket closed"), True),
        (NoResponseError("no response"), True),
        (NodeTimeoutError("extract_facts", 120.5, kind="run", run_timeout=120.0), True),
        (TimeoutError("timed out"), True),
        (ConnectionResetError("reset by peer"), True),
        (_validation_error(), False),
        (ValueError("mid-stream error"), False),
        (
            StructuredOutputError(
                model="anthropic/claude-sonnet-5.5",
                schema_name="_DummyModel",
                validation_error="count: Input should be a valid integer",
            ),
            False,
        ),
        (RuntimeError("unexpected bug"), False),
    ],
)
def test_should_retry_classification(exc: BaseException, expected: bool) -> None:
    assert should_retry(exc) is expected


def test_node_retry_policy_parameters() -> None:
    assert RETRYABLE_STATUS == frozenset({408, 429, 500, 502, 503, 504, 524, 529})
    assert NODE_RETRY.max_attempts == 3
    assert NODE_RETRY.initial_interval == 1.0
    assert NODE_RETRY.backoff_factor == 2.0
    assert NODE_RETRY.max_interval == 20.0
    assert NODE_RETRY.jitter is True
    assert NODE_RETRY.retry_on is should_retry
