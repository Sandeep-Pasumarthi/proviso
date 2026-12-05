"""Unit tests for proviso_core.tracing (no network calls)."""

import json
import logging
from collections.abc import Iterator
from typing import Any, cast

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langfuse import Langfuse
from langfuse._client.resource_manager import LangfuseResourceManager
from langfuse.langchain import CallbackHandler
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from proviso_core import tracing
from proviso_core.tracing import (
    LANGFUSE_PUBLIC_KEY_ENV,
    LANGFUSE_SECRET_KEY_ENV,
    MAX_METADATA_VALUE_CHARS,
    TRACE_RUN_NAME,
    RunTrace,
    init_tracing,
    run_config,
    shutdown_tracing,
    trace_run,
    tracing_configured,
)


@pytest.fixture(autouse=True)
def reset_tracing_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Ensure every test starts and ends with clean env and module tracing state."""
    monkeypatch.delenv(LANGFUSE_PUBLIC_KEY_ENV, raising=False)
    monkeypatch.delenv(LANGFUSE_SECRET_KEY_ENV, raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    monkeypatch.delenv("LANGFUSE_TRACING_ENVIRONMENT", raising=False)

    shutdown_tracing()
    tracing._disabled_logged = False
    LangfuseResourceManager.reset()
    try:
        yield
    finally:
        shutdown_tracing()
        tracing._disabled_logged = False
        LangfuseResourceManager.reset()


def _wire_in_memory_langfuse(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[InMemorySpanExporter, list[Langfuse]]:
    """Configure dummy keys and bind tracing.Langfuse to an in-memory span exporter."""
    monkeypatch.setenv(LANGFUSE_PUBLIC_KEY_ENV, "pk-lf-test-key")
    monkeypatch.setenv(LANGFUSE_SECRET_KEY_ENV, "sk-lf-test-secret")
    exporter = InMemorySpanExporter()
    created: list[Langfuse] = []

    def _build_client() -> Langfuse:
        client = Langfuse(
            tracer_provider=TracerProvider(),
            span_exporter=exporter,
        )
        created.append(client)
        return client

    monkeypatch.setattr(tracing, "Langfuse", _build_client)
    return exporter, created


@pytest.mark.parametrize(
    ("public_key", "secret_key", "expected"),
    [
        (None, None, False),
        ("pk-only", None, False),
        (None, "sk-only", False),
        ("", "sk-test", False),
        ("   ", "sk-test", False),
        ("pk-test", "   ", False),
        ("pk-test", "sk-test", True),
    ],
)
def test_tracing_configured_requires_both_non_empty_keys(
    monkeypatch: pytest.MonkeyPatch,
    public_key: str | None,
    secret_key: str | None,
    expected: bool,
) -> None:
    if public_key is not None:
        monkeypatch.setenv(LANGFUSE_PUBLIC_KEY_ENV, public_key)
    if secret_key is not None:
        monkeypatch.setenv(LANGFUSE_SECRET_KEY_ENV, secret_key)

    assert tracing_configured() is expected


def test_disabled_tracing_never_constructs_langfuse_and_logs_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Langfuse client must not be constructed when disabled")

    monkeypatch.setattr(tracing, "Langfuse", _fail_if_called)

    with caplog.at_level(logging.INFO, logger="proviso_core.tracing"):
        assert init_tracing() is False
        assert init_tracing() is False
        with trace_run(
            run_id="run-001",
            case_id="C018",
            models={"planner": "openai/gpt-5"},
            tags=("eval",),
        ) as run_trace:
            assert run_trace == RunTrace(callbacks=[], trace_id=None)

    info_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO
    ]
    assert len(info_messages) == 1
    assert "disabled" in info_messages[0].lower()


def test_init_tracing_is_idempotent_and_never_logs_keys(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, created = _wire_in_memory_langfuse(monkeypatch)

    with caplog.at_level(logging.DEBUG, logger="proviso_core.tracing"):
        assert init_tracing() is True
        assert init_tracing() is True

    assert len(created) == 1
    for record in caplog.records:
        msg = record.getMessage()
        assert "pk-lf-test-key" not in msg
        assert "sk-lf-test-secret" not in msg


def test_trace_run_creates_one_handler_per_run_and_propagates_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter, created = _wire_in_memory_langfuse(monkeypatch)

    def _increment(value: int) -> int:
        return value + 1

    chain = RunnableLambda(_increment)

    with trace_run(
        run_id="run-alpha",
        case_id="C018",
        models={"planner": "anthropic/claude-sonnet", "grader": "openai/gpt-5-mini"},
        tags=("health", "eval"),
    ) as first_trace:
        assert len(first_trace.callbacks) == 1
        assert isinstance(first_trace.callbacks[0], CallbackHandler)
        assert isinstance(first_trace.callbacks[0], BaseCallbackHandler)
        assert first_trace.trace_id == Langfuse.create_trace_id(seed="run-alpha")
        cfg = cast(RunnableConfig, run_config(first_trace, recursion_limit=20))
        assert chain.invoke(1, config=cfg) == 2

    with trace_run(
        run_id="run-beta",
        case_id="C018",
        models={"planner": "anthropic/claude-sonnet"},
    ) as second_trace:
        assert len(second_trace.callbacks) == 1
        assert second_trace.callbacks[0] is not first_trace.callbacks[0]
        assert second_trace.trace_id == Langfuse.create_trace_id(seed="run-beta")
        assert second_trace.trace_id != first_trace.trace_id

    # Same run_id produces the same deterministic trace_id.
    with trace_run(
        run_id="run-alpha",
        case_id="C018",
        models={"planner": "anthropic/claude-sonnet"},
    ) as repeated_trace:
        assert repeated_trace.trace_id == first_trace.trace_id

    assert len(created) == 1
    created[0].flush()

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    span = spans[0]
    assert span.context is not None
    assert format(span.context.trace_id, "032x") == first_trace.trace_id
    attrs = dict(span.attributes or {})
    assert attrs["langfuse.trace.name"] == TRACE_RUN_NAME
    assert attrs["session.id"] == "C018"
    assert attrs["langfuse.trace.tags"] == ("eval", "health")
    assert json.loads(str(attrs["langfuse.trace.metadata.run_id"])) == "run-alpha"
    assert json.loads(str(attrs["langfuse.trace.metadata.case_id"])) == "C018"
    assert (
        json.loads(str(attrs["langfuse.trace.metadata.model_planner"]))
        == "anthropic/claude-sonnet"
    )
    assert (
        json.loads(str(attrs["langfuse.trace.metadata.model_grader"]))
        == "openai/gpt-5-mini"
    )


def test_trace_run_truncates_metadata_values_to_sdk_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exporter, created = _wire_in_memory_langfuse(monkeypatch)
    long_model = "provider/" + ("x" * 250)
    quoted_model = 'provider/"' + ('\\"' * 120)
    chain = RunnableLambda(lambda x: x)

    with trace_run(
        run_id="r" * 250,
        case_id="C018",
        models={"long": long_model, "quoted": quoted_model},
    ) as run_trace:
        cfg = cast(RunnableConfig, run_config(run_trace, recursion_limit=10))
        chain.invoke("ok", config=cfg)

    created[0].flush()
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = dict(spans[0].attributes or {})

    for key in (
        "langfuse.trace.metadata.run_id",
        "langfuse.trace.metadata.model_long",
        "langfuse.trace.metadata.model_quoted",
    ):
        assert key in attrs, f"truncated metadata key {key!r} should not be dropped"
        encoded = str(attrs[key])
        assert len(encoded) <= MAX_METADATA_VALUE_CHARS
        decoded = json.loads(encoded)
        assert isinstance(decoded, str)
        assert len(decoded) <= MAX_METADATA_VALUE_CHARS

    assert json.loads(str(attrs["langfuse.trace.metadata.model_long"])).startswith(
        "provider/xxx"
    )


def test_trace_run_handles_missing_create_trace_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(LANGFUSE_PUBLIC_KEY_ENV, "pk-lf-test-key")
    monkeypatch.setenv(LANGFUSE_SECRET_KEY_ENV, "sk-lf-test-secret")

    class _FakeClient:
        def flush(self) -> None:
            pass

        def shutdown(self) -> None:
            pass

    class _FakeHandler(BaseCallbackHandler):
        pass

    monkeypatch.setattr(tracing, "Langfuse", _FakeClient)
    monkeypatch.setattr(tracing, "CallbackHandler", _FakeHandler)

    with trace_run(run_id="run-1", case_id="C018", models={}) as run_trace:
        assert run_trace.trace_id is None
        assert len(run_trace.callbacks) == 1
        assert isinstance(run_trace.callbacks[0], _FakeHandler)


def test_run_config_shape_and_validation() -> None:
    handler = BaseCallbackHandler()
    trace = RunTrace(callbacks=[handler], trace_id="abc")

    cfg = run_config(trace, recursion_limit=25)

    assert cfg == {
        "callbacks": [handler],
        "recursion_limit": 25,
        "run_name": "case-run",
    }

    with pytest.raises(ValueError, match="recursion_limit"):
        run_config(trace, recursion_limit=0)
    with pytest.raises(ValueError, match="recursion_limit"):
        run_config(trace, recursion_limit=-5)
    with pytest.raises(ValueError, match="recursion_limit"):
        run_config(trace, recursion_limit=True)


def test_shutdown_tracing_is_safe_when_off_and_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Safe when tracing was never enabled.
    shutdown_tracing()
    shutdown_tracing()

    monkeypatch.setenv(LANGFUSE_PUBLIC_KEY_ENV, "pk-lf-test-key")
    monkeypatch.setenv(LANGFUSE_SECRET_KEY_ENV, "sk-lf-test-secret")
    events: list[str] = []

    class _RecordingClient:
        def flush(self) -> None:
            events.append("flush")

        def shutdown(self) -> None:
            events.append("shutdown")

    monkeypatch.setattr(tracing, "Langfuse", _RecordingClient)
    assert init_tracing() is True

    shutdown_tracing()
    shutdown_tracing()

    assert events == ["flush", "shutdown"]
