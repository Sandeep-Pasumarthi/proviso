"""Chat-model factory for the claims-dispute agent via OpenRouter.

Every LLM call in the agent goes through ``OpenRouterModelFactory`` so model IDs, provider
routing, timeouts, SDK-retry disabling, structured-output repair, outage fallback and
usage tracking live in one place.

Message text, prompts, raw model outputs and API keys are never logged and never written to
``usage.jsonl``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, Final

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_openrouter import ChatOpenRouter
from openrouter.errors import NoResponseError, OpenRouterError
from pydantic import SecretStr, ValidationError

from proviso_core.agent.config import ModelSpec, fallback_spec, model_specs
from proviso_core.agent.deps import ModelRole, SchemaT
from proviso_core.config import Settings
from proviso_core.usage import current_run_id

logger = logging.getLogger(__name__)

MS_PER_SECOND: Final = 1_000
MAX_REPAIR_ERROR_CHARS: Final = 1_000
USAGE_LOG_FILENAME: Final = "usage.jsonl"

# 524: edge network timeout; 529: provider overloaded (both mapped by the OpenRouter SDK).
OUTAGE_STATUS: Final = frozenset({500, 502, 503, 504, 524, 529})
# Transport-level failures treated as provider/network outages.
_OUTAGE_TRANSPORT_ERRORS: Final[tuple[type[BaseException], ...]] = (
    httpx.TimeoutException,
    httpx.NetworkError,
    NoResponseError,
    TimeoutError,
    ConnectionError,
)
# Specific exception classes caught around primary calls so non-outage bugs propagate.
_OUTAGE_CANDIDATE_ERRORS: Final[tuple[type[BaseException], ...]] = (
    OpenRouterError,
    *_OUTAGE_TRANSPORT_ERRORS,
)

# Serialise appends to usage.jsonl across concurrent branches in the same process.
_USAGE_LOCK = threading.Lock()


class StructuredOutputError(RuntimeError):
    """Raised when structured-output validation still fails after the single repair retry.

    Attributes:
        model: OpenRouter model ID that produced the invalid output.
        schema_name: Name of the target Pydantic schema.
        validation_error: Sanitised validation error text (never raw model output).
    """

    model: str
    schema_name: str
    validation_error: str

    def __init__(
        self,
        *,
        model: str,
        schema_name: str,
        validation_error: str,
    ) -> None:
        """Initialise the error with model, schema and sanitised validation details.

        Args:
            model: OpenRouter model ID that failed validation.
            schema_name: Target Pydantic schema name.
            validation_error: Last validation error text, excluding raw model output.
        """
        self.model = model
        self.schema_name = schema_name
        self.validation_error = validation_error
        super().__init__(
            f"Structured output for {schema_name} failed on {model}: {validation_error}"
        )


def is_outage(exc: BaseException) -> bool:
    """Return whether ``exc`` represents a provider outage or network/timeout failure.

    Used to decide whether the ``agent`` role should fall back from the primary model to
    the configured fallback model. Rate limits (429), client errors (4xx) and structured
    output validation failures return ``False``.

    Args:
        exc: Exception raised during a model call.

    Returns:
        ``True`` for OpenRouter HTTP 500/502/503/504 errors and timeout/network errors;
        ``False`` for everything else.
    """
    if isinstance(exc, OpenRouterError):
        return exc.status_code in OUTAGE_STATUS
    return isinstance(exc, _OUTAGE_TRANSPORT_ERRORS)


def _truncate(text: str, limit: int = MAX_REPAIR_ERROR_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit]


def _format_pydantic_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors(include_input=False, include_url=False):
        segments = [str(segment) for segment in err["loc"]]
        if err["type"] == "extra_forbidden" and segments:
            # The unexpected key name comes from model output, which may quote documents.
            segments[-1] = "<unexpected key>"
        loc = ".".join(segments) or "<root>"
        parts.append(f"{loc}: {err['msg']} ({err['type']})")
    return "; ".join(parts) or "Validation failed"


def _format_validation_error(exc: BaseException | None) -> str:
    """Extract sanitised validation error text without echoing raw model output."""
    if exc is None:
        return "Model returned no parsed output"
    if isinstance(exc, ValidationError):
        return _truncate(_format_pydantic_error(exc))
    if isinstance(exc, json.JSONDecodeError):
        return _truncate(f"Invalid JSON: {exc}")
    if isinstance(exc, OutputParserException):
        cause = exc.__cause__
        if isinstance(cause, ValidationError):
            return _truncate(_format_pydantic_error(cause))
        if isinstance(cause, json.JSONDecodeError):
            return _truncate(f"Invalid JSON: {cause}")
        # Any other parser message may embed model output (and so document text): type only.
        if cause is not None:
            return f"Model output failed schema parsing ({type(cause).__name__})"
        return "Model output failed schema parsing"
    # Refusals and other errors can echo document content in their message: type only.
    return f"Model output failed schema parsing ({type(exc).__name__})"


def _repair_error_text(exc: BaseException | None) -> str:
    """Error text for the repair prompt only. It goes back to the model, never to logs or
    raised errors, so it may keep detail (such as a parser message) that helps the repair."""
    safe = _format_validation_error(exc)
    if exc is None or isinstance(exc, (ValidationError, json.JSONDecodeError)):
        return safe
    cause = exc.__cause__
    if isinstance(exc, OutputParserException) and isinstance(
        cause, (ValidationError, json.JSONDecodeError)
    ):
        return safe
    detail = str(cause) if cause is not None else str(exc)
    return f"{safe}: {_truncate(detail)}" if detail else safe


def _build_repair_messages(
    original_messages: Sequence[BaseMessage],
    raw: AIMessage | None,
    schema_name: str,
    error_text: str,
) -> list[BaseMessage]:
    repair_instruction = HumanMessage(
        content=(
            f"Your previous output failed schema validation for {schema_name}:\n"
            f"{error_text}\n\n"
            "Return only corrected output matching the required schema."
        )
    )
    if raw is not None:
        return [*original_messages, raw, repair_instruction]
    return [*original_messages, repair_instruction]


def _unpack_raw_result(
    result: dict[str, Any] | object,
    schema: type[SchemaT],
) -> tuple[AIMessage | None, SchemaT | None, BaseException | None]:
    if not isinstance(result, dict):
        if isinstance(result, schema):
            return None, result, None
        return (
            None,
            None,
            TypeError(
                f"Expected raw structured output dict, got {type(result).__name__}"
            ),
        )
    raw_obj = result.get("raw")
    raw = raw_obj if isinstance(raw_obj, AIMessage) else None
    parsing_error_obj = result.get("parsing_error")
    parsing_error = (
        parsing_error_obj if isinstance(parsing_error_obj, BaseException) else None
    )
    if parsing_error is not None:
        return raw, None, parsing_error
    parsed_obj = result.get("parsed")
    if isinstance(parsed_obj, schema):
        return raw, parsed_obj, None
    if parsed_obj is None:
        return raw, None, None
    return (
        raw,
        None,
        TypeError(f"Expected {schema.__name__}, got {type(parsed_obj).__name__}"),
    )


def _extract_usage(
    raw: AIMessage | None,
) -> tuple[
    int | None,
    int | None,
    int | None,
    int | None,
    int | None,
    float | None,
]:
    """Return ``(input, output, cache_read, cache_creation, reasoning, cost)``."""
    if raw is None:
        return None, None, None, None, None, None

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read: int | None = None
    cache_creation: int | None = None
    reasoning_tokens: int | None = None

    usage = raw.usage_metadata
    if usage is not None:
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        input_details = usage.get("input_token_details")
        if input_details is not None:
            cache_read = input_details.get("cache_read")
            cache_creation = input_details.get("cache_creation")
        output_details = usage.get("output_token_details")
        if output_details is not None:
            reasoning_tokens = output_details.get("reasoning")

    raw_cost = raw.response_metadata.get("cost")
    cost: float | None = (
        float(raw_cost)
        if isinstance(raw_cost, int | float) and not isinstance(raw_cost, bool)
        else None
    )
    return (
        input_tokens,
        output_tokens,
        cache_read,
        cache_creation,
        reasoning_tokens,
        cost,
    )


def _disable_sdk_retries(chat: BaseChatModel) -> None:
    """Ensure the underlying OpenRouter SDK client has retries disabled.

    In ``langchain-openrouter`` 0.3.0, ``max_retries=0`` omits ``retry_config`` when
    constructing ``openrouter.OpenRouter``, leaving ``sdk_configuration.retry_config``
    as ``UNSET``. ``openrouter.chat.Chat.send`` treats ``UNSET`` as a 1-hour backoff
    retry loop on 5XX and connection errors unless ``retry_config`` is explicitly ``None``.
    """
    client = getattr(chat, "client", None)
    sdk_config = getattr(client, "sdk_configuration", None)
    if sdk_config is None:
        # Fail loudly: silently keeping the SDK's hour-long retry loop would hide outages.
        raise RuntimeError(
            "cannot disable OpenRouter SDK retries: the client layout changed; "
            "re-check langchain-openrouter before upgrading"
        )
    sdk_config.retry_config = None


class _StructuredModelRunnable(Runnable[Sequence[BaseMessage], SchemaT]):
    """Async-capable runnable enforcing structured output, one repair retry and fallback."""

    def __init__(
        self,
        *,
        factory: OpenRouterModelFactory,
        role: ModelRole,
        primary_spec: ModelSpec,
        primary_chat: BaseChatModel,
        schema: type[SchemaT],
    ) -> None:
        self._factory = factory
        self._role: ModelRole = role
        self._primary_spec = primary_spec
        self._primary_chat = primary_chat
        self._schema = schema

    def invoke(
        self,
        input: Sequence[BaseMessage],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> SchemaT:
        messages = list(input)
        try:
            return self._invoke_spec(
                self._primary_spec,
                self._primary_chat,
                messages,
                config=config,
            )
        except _OUTAGE_CANDIDATE_ERRORS as exc:
            if self._role != "agent" or not is_outage(exc):
                raise
            fb_spec, fb_chat = self._factory._get_fallback_model()
            self._log_outage_fallback(exc, fb_spec)
            return self._invoke_spec(fb_spec, fb_chat, messages, config=config)

    async def ainvoke(
        self,
        input: Sequence[BaseMessage],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> SchemaT:
        messages = list(input)
        try:
            return await self._ainvoke_spec(
                self._primary_spec,
                self._primary_chat,
                messages,
                config=config,
            )
        except _OUTAGE_CANDIDATE_ERRORS as exc:
            if self._role != "agent" or not is_outage(exc):
                raise
            fb_spec, fb_chat = self._factory._get_fallback_model()
            self._log_outage_fallback(exc, fb_spec)
            return await self._ainvoke_spec(fb_spec, fb_chat, messages, config=config)

    def _log_outage_fallback(self, exc: BaseException, fb_spec: ModelSpec) -> None:
        logger.warning(
            "primary agent model outage; falling back",
            extra={
                "role": self._role,
                "primary_model": self._primary_spec.model,
                "fallback_model": fb_spec.model,
                "schema": self._schema.__name__,
                "error_type": type(exc).__name__,
                "status_code": exc.status_code
                if isinstance(exc, OpenRouterError)
                else None,
            },
        )

    def _invoke_spec(
        self,
        spec: ModelSpec,
        chat: BaseChatModel,
        messages: list[BaseMessage],
        *,
        config: RunnableConfig | None,
    ) -> SchemaT:
        structured_chat = chat.with_structured_output(
            self._schema,
            method="json_schema",
            strict=True,
            include_raw=True,
        )

        started = time.perf_counter()
        raw_result = structured_chat.invoke(messages, config=config)
        latency_ms = round((time.perf_counter() - started) * MS_PER_SECOND, 2)
        raw, parsed, parsing_error = _unpack_raw_result(raw_result, self._schema)
        self._factory._record_usage(
            role=self._role,
            model=spec.model,
            schema_name=self._schema.__name__,
            raw=raw,
            latency_ms=latency_ms,
            repair=False,
        )
        if parsed is not None:
            return parsed

        first_error = _repair_error_text(parsing_error)
        logger.warning(
            "structured output validation failed; retrying with repair",
            extra={
                "role": self._role,
                "model": spec.model,
                "schema": self._schema.__name__,
                "error_type": type(parsing_error).__name__
                if parsing_error is not None
                else "NoneParsed",
            },
        )
        repair_messages = _build_repair_messages(
            messages, raw, self._schema.__name__, first_error
        )

        started_repair = time.perf_counter()
        repair_result = structured_chat.invoke(repair_messages, config=config)
        repair_latency_ms = round(
            (time.perf_counter() - started_repair) * MS_PER_SECOND, 2
        )
        repair_raw, repair_parsed, repair_error = _unpack_raw_result(
            repair_result, self._schema
        )
        self._factory._record_usage(
            role=self._role,
            model=spec.model,
            schema_name=self._schema.__name__,
            raw=repair_raw,
            latency_ms=repair_latency_ms,
            repair=True,
        )
        if repair_parsed is not None:
            return repair_parsed

        final_error = _format_validation_error(repair_error)
        logger.error(
            "structured output failed after repair",
            extra={
                "role": self._role,
                "model": spec.model,
                "schema": self._schema.__name__,
                "error_type": type(repair_error).__name__
                if repair_error is not None
                else "NoneParsed",
            },
        )
        raise StructuredOutputError(
            model=spec.model,
            schema_name=self._schema.__name__,
            validation_error=final_error,
        )

    async def _ainvoke_spec(
        self,
        spec: ModelSpec,
        chat: BaseChatModel,
        messages: list[BaseMessage],
        *,
        config: RunnableConfig | None,
    ) -> SchemaT:
        structured_chat = chat.with_structured_output(
            self._schema,
            method="json_schema",
            strict=True,
            include_raw=True,
        )

        started = time.perf_counter()
        raw_result = await structured_chat.ainvoke(messages, config=config)
        latency_ms = round((time.perf_counter() - started) * MS_PER_SECOND, 2)
        raw, parsed, parsing_error = _unpack_raw_result(raw_result, self._schema)
        await asyncio.to_thread(
            self._factory._record_usage,
            role=self._role,
            model=spec.model,
            schema_name=self._schema.__name__,
            raw=raw,
            latency_ms=latency_ms,
            repair=False,
        )
        if parsed is not None:
            return parsed

        first_error = _repair_error_text(parsing_error)
        logger.warning(
            "structured output validation failed; retrying with repair",
            extra={
                "role": self._role,
                "model": spec.model,
                "schema": self._schema.__name__,
                "error_type": type(parsing_error).__name__
                if parsing_error is not None
                else "NoneParsed",
            },
        )
        repair_messages = _build_repair_messages(
            messages, raw, self._schema.__name__, first_error
        )

        started_repair = time.perf_counter()
        repair_result = await structured_chat.ainvoke(repair_messages, config=config)
        repair_latency_ms = round(
            (time.perf_counter() - started_repair) * MS_PER_SECOND, 2
        )
        repair_raw, repair_parsed, repair_error = _unpack_raw_result(
            repair_result, self._schema
        )
        await asyncio.to_thread(
            self._factory._record_usage,
            role=self._role,
            model=spec.model,
            schema_name=self._schema.__name__,
            raw=repair_raw,
            latency_ms=repair_latency_ms,
            repair=True,
        )
        if repair_parsed is not None:
            return repair_parsed

        final_error = _format_validation_error(repair_error)
        logger.error(
            "structured output failed after repair",
            extra={
                "role": self._role,
                "model": spec.model,
                "schema": self._schema.__name__,
                "error_type": type(repair_error).__name__
                if repair_error is not None
                else "NoneParsed",
            },
        )
        raise StructuredOutputError(
            model=spec.model,
            schema_name=self._schema.__name__,
            validation_error=final_error,
        )


class OpenRouterModelFactory:
    """Single factory for all agent chat-model calls through OpenRouter."""

    def __init__(
        self,
        settings: Settings,
        *,
        chat_model: Callable[[ModelSpec], BaseChatModel] | None = None,
    ) -> None:
        """Initialise the factory from application settings.

        Args:
            settings: Application settings providing model IDs, OpenRouter API key and
                ``cache_dir`` for ``usage.jsonl``.
            chat_model: Optional builder replacing ``ChatOpenRouter`` construction; tests
                inject a fake chat model here so no network is touched.
        """
        self._settings = settings
        self._chat_model = chat_model
        self._specs = model_specs(settings)
        self._fallback_spec = fallback_spec(settings)
        self._models: dict[ModelSpec, BaseChatModel] = {}

    def structured(
        self, role: ModelRole, schema: type[SchemaT]
    ) -> Runnable[Sequence[BaseMessage], SchemaT]:
        """Return an async-capable runnable producing a validated ``schema`` instance.

        Args:
            role: Logical model role (``"agent"`` or ``"grader"``).
            schema: Strict Pydantic v2 output schema.

        Returns:
            ``Runnable`` that accepts a sequence of ``BaseMessage`` instances and returns
            a validated ``schema`` object, handling one validation repair retry, usage
            logging and (for ``"agent"``) outage fallback.

        Raises:
            ValueError: If ``PROVISO_OPENROUTER_API_KEY`` is missing or empty when using
                the default ``ChatOpenRouter`` builder.
            KeyError: If ``role`` is not a configured ``ModelRole``.
        """
        primary_spec = self._specs[role]
        primary_chat = self._get_chat_model(primary_spec)
        return _StructuredModelRunnable(
            factory=self,
            role=role,
            primary_spec=primary_spec,
            primary_chat=primary_chat,
            schema=schema,
        )

    def _get_fallback_model(self) -> tuple[ModelSpec, BaseChatModel]:
        """Return the ``(ModelSpec, BaseChatModel)`` pair for the agent fallback model."""
        return self._fallback_spec, self._get_chat_model(self._fallback_spec)

    def _record_usage(
        self,
        *,
        role: ModelRole,
        model: str,
        schema_name: str,
        raw: AIMessage | None,
        latency_ms: float,
        repair: bool,
    ) -> None:
        """Append one JSON usage line to ``<cache_dir>/usage.jsonl`` and emit a log event."""
        (
            input_tokens,
            output_tokens,
            cache_read,
            cache_creation,
            reasoning_tokens,
            cost,
        ) = _extract_usage(raw)

        record = {
            "ts": datetime.now(UTC).isoformat(),
            "run_id": current_run_id.get(),
            "kind": "llm",
            "role": role,
            "model": model,
            "schema": schema_name,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read": cache_read,
            "cache_creation": cache_creation,
            "reasoning_tokens": reasoning_tokens,
            "cost": cost,
            "latency_ms": latency_ms,
            "repair": repair,
        }
        usage_path = self._settings.cache_dir / USAGE_LOG_FILENAME
        line = json.dumps(record, separators=(",", ":")) + "\n"
        with _USAGE_LOCK:
            usage_path.parent.mkdir(parents=True, exist_ok=True)
            with usage_path.open("a", encoding="utf-8") as handle:
                handle.write(line)

        logger.info(
            "llm structured call completed",
            extra={
                "role": role,
                "model": model,
                "schema": schema_name,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read": cache_read,
                "cache_creation": cache_creation,
                "reasoning_tokens": reasoning_tokens,
                "cost": cost,
                "latency_ms": latency_ms,
                "repair": repair,
            },
        )

    def _require_api_key(self) -> SecretStr:
        api_key = self._settings.openrouter_api_key
        if api_key is None or not api_key.get_secret_value().strip():
            raise ValueError(
                "PROVISO_OPENROUTER_API_KEY must be set to create an OpenRouter chat model"
            )
        return api_key

    def _get_chat_model(self, spec: ModelSpec) -> BaseChatModel:
        cached = self._models.get(spec)
        if cached is not None:
            return cached

        if self._chat_model is not None:
            built = self._chat_model(spec)
        else:
            api_key = self._require_api_key()
            provider: dict[str, Any] = {"require_parameters": True}
            if spec.providers:
                provider["only"] = list(spec.providers)
            # Never pass temperature: rejected for reasoning models with require_parameters.
            # timeout is in milliseconds; max_retries=0 keeps retries in one layer only.
            built = ChatOpenRouter(
                model=spec.model,
                api_key=api_key,
                max_retries=0,
                timeout=int(spec.timeout_s * MS_PER_SECOND),
                max_tokens=spec.max_tokens,
                reasoning={"effort": spec.reasoning_effort},
                openrouter_provider=provider,
            )
            _disable_sdk_retries(built)

        self._models[spec] = built
        return built
