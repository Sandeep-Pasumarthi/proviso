"""Tests for proviso_core.rerank using httpx2.MockTransport and no network."""

import json
import logging
from pathlib import Path
from typing import Any

import httpx2
import pytest
from pydantic import ValidationError

from proviso_core.config import Settings
from proviso_core.rerank import (
    MAX_CANDIDATES,
    RERANK_URL,
    RerankCandidate,
    Reranker,
    RerankError,
)
from proviso_core.usage import bind_run_id


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Build Settings without reading .env or PROVISO_* environment variables."""
    values: dict[str, Any] = {
        "openrouter_api_key": "or-test-key",
        "cache_dir": tmp_path,
    }
    values.update(overrides)
    return Settings.model_validate(values)


def _candidates() -> list[RerankCandidate]:
    return [
        RerankCandidate(id="c-1", text="Waiting period for pre-existing disease."),
        RerankCandidate(id="c-2", text="Sub-limit on room rent and ICU charges."),
        RerankCandidate(id="c-3", text="Exclusions for cosmetic surgery."),
    ]


def _ok_payload(
    results: list[dict[str, Any]] | None = None,
    *,
    provider: str = "azure",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "results": results
        if results is not None
        else [
            {"index": 1, "relevance_score": 0.92},
            {"index": 0, "relevance_score": 0.41},
        ],
        "provider": provider,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def test_request_shape_headers_and_index_mapping(tmp_path: Path) -> None:
    seen_requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen_requests.append(request)
        return httpx2.Response(
            200,
            json=_ok_payload(
                usage={"cost": 0.0022, "search_units": 1, "total_tokens": 120}
            ),
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(_settings(tmp_path), client=client)

    result = reranker.rerank("room rent sub-limit", _candidates(), top_n=2)

    assert len(seen_requests) == 1
    req = seen_requests[0]
    assert req.method == "POST"
    assert str(req.url) == RERANK_URL
    assert req.headers["authorization"] == "Bearer or-test-key"
    assert json.loads(req.content) == {
        "model": "cohere/rerank-4-fast",
        "query": "room rent sub-limit",
        "documents": [c.text for c in _candidates()],
        "top_n": 2,
        "provider": {
            "only": ["azure"],
            "zdr": True,
            "allow_fallbacks": False,
        },
    }
    assert result.ranked == [("c-2", 0.92), ("c-1", 0.41)]
    assert result.cached is False
    assert result.cost_usd == pytest.approx(0.0022)
    assert result.search_units == 1


def test_second_identical_call_is_cache_hit_with_zero_http_calls(
    tmp_path: Path,
) -> None:
    calls = 0

    def handler(_: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(
            200, json=_ok_payload(usage={"cost": 0.002, "search_units": 1})
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(_settings(tmp_path), client=client)

    first = reranker.rerank("room rent", _candidates(), top_n=2)
    second = reranker.rerank("room rent", _candidates(), top_n=2)

    assert calls == 1
    assert first.cached is False
    assert second.cached is True
    assert second.ranked == first.ranked
    cache_files = list((tmp_path / "rerank").glob("*.json"))
    assert len(cache_files) == 1


def test_changed_candidate_text_misses_cache(tmp_path: Path) -> None:
    calls = 0

    def handler(_: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(200, json=_ok_payload())

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(_settings(tmp_path), client=client)

    first_candidates = _candidates()
    second_candidates = [
        first_candidates[0],
        RerankCandidate(id="c-2", text="Updated room rent clause text."),
        first_candidates[2],
    ]

    first = reranker.rerank("room rent", first_candidates, top_n=2)
    second = reranker.rerank("room rent", second_candidates, top_n=2)

    assert calls == 2
    assert first.cached is False
    assert second.cached is False


def test_429_then_200_succeeds_with_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("proviso_core.rerank.time.sleep", sleeps.append)

    attempts = 0

    def handler(_: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx2.Response(429, headers={"Retry-After": "1.5"})
        return httpx2.Response(200, json=_ok_payload())

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(_settings(tmp_path), client=client)

    result = reranker.rerank("room rent", _candidates(), top_n=2)

    assert attempts == 2
    assert sleeps == [1.5]
    assert result.ranked == [("c-2", 0.92), ("c-1", 0.41)]
    assert result.cached is False


@pytest.mark.parametrize("status_code", [400, 401, 402, 413])
def test_non_retryable_4xx_raises_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status_code: int
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("proviso_core.rerank.time.sleep", sleeps.append)

    attempts = 0

    def handler(_: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        return httpx2.Response(status_code, json={"error": "failed"})

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(_settings(tmp_path), client=client)

    with pytest.raises(RerankError, match=str(status_code)) as exc_info:
        reranker.rerank("room rent", _candidates(), top_n=2)

    assert attempts == 1
    assert sleeps == []
    assert isinstance(exc_info.value.__cause__, httpx2.HTTPStatusError)


def test_three_503_responses_raise_rerank_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("proviso_core.rerank.time.sleep", sleeps.append)

    attempts = 0

    def handler(_: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        return httpx2.Response(503)

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(_settings(tmp_path), client=client)

    with pytest.raises(RerankError, match="503") as exc_info:
        reranker.rerank("room rent", _candidates(), top_n=2)

    assert attempts == 3
    assert len(sleeps) == 2
    assert isinstance(exc_info.value.__cause__, httpx2.HTTPStatusError)


def test_timeout_retries_then_raises_rerank_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("proviso_core.rerank.time.sleep", sleeps.append)

    attempts = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        raise httpx2.ReadTimeout("timed out", request=request)

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(_settings(tmp_path), client=client)

    with pytest.raises(RerankError, match="timed out") as exc_info:
        reranker.rerank("room rent", _candidates(), top_n=2)

    assert attempts == 3
    assert len(sleeps) == 2
    assert isinstance(exc_info.value.__cause__, httpx2.ReadTimeout)


def test_usage_line_written_only_for_real_calls_without_query_or_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_query = "UNIQUE_QUERY_TOKEN_98765"
    secret_doc = "UNIQUE_DOCUMENT_TEXT_54321"
    candidates = [RerankCandidate(id="c-1", text=secret_doc)]

    def handler(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json=_ok_payload(
                results=[{"index": 0, "relevance_score": 0.88}],
                provider="azure",
                usage={"cost": 0.0022, "search_units": 1},
            ),
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(_settings(tmp_path), client=client)

    with caplog.at_level(logging.DEBUG, logger="proviso_core.rerank"):
        reranker.rerank(secret_query, candidates, top_n=1)
        reranker.rerank(secret_query, candidates, top_n=1)

    usage_path = tmp_path / "usage.jsonl"
    raw_lines = usage_path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 1
    assert secret_query not in raw_lines[0]
    assert secret_doc not in raw_lines[0]

    record = json.loads(raw_lines[0])
    assert set(record) == {
        "ts",
        "run_id",
        "kind",
        "model",
        "provider",
        "candidates",
        "top_n",
        "cost",
        "search_units",
        "latency_ms",
    }
    assert record["run_id"] is None
    assert record["kind"] == "rerank"
    assert record["model"] == "cohere/rerank-4-fast"
    assert record["provider"] == "azure"
    assert record["candidates"] == 1
    assert record["top_n"] == 1
    assert record["cost"] == pytest.approx(0.0022)
    assert record["search_units"] == 1
    assert isinstance(record["latency_ms"], float)

    with bind_run_id("run-rerank-99"):
        reranker.rerank(f"{secret_query} second", candidates, top_n=1)
    updated_lines = usage_path.read_text(encoding="utf-8").splitlines()
    assert len(updated_lines) == 2
    assert json.loads(updated_lines[1])["run_id"] == "run-rerank-99"

    logged = " ".join(r.getMessage() for r in caplog.records)
    assert secret_query not in logged
    assert secret_doc not in logged


def test_out_of_range_indices_are_ignored_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def handler(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json=_ok_payload(
                results=[
                    {"index": 99, "relevance_score": 0.99},
                    {"index": -1, "relevance_score": 0.95},
                    {"index": 2, "relevance_score": 0.75},
                ]
            ),
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(_settings(tmp_path), client=client)

    with caplog.at_level(logging.WARNING, logger="proviso_core.rerank"):
        result = reranker.rerank("cosmetic", _candidates(), top_n=2)

    assert result.ranked == [("c-3", 0.75)]
    assert result.cost_usd is None
    assert result.search_units is None
    assert len(caplog.records) == 2


def test_missing_api_key_raises_before_any_http_call(tmp_path: Path) -> None:
    calls = 0

    def handler(_: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(200, json=_ok_payload())

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    reranker = Reranker(
        _settings(tmp_path, openrouter_api_key=None),
        client=client,
    )

    with pytest.raises(RerankError, match="PROVISO_OPENROUTER_API_KEY"):
        reranker.rerank("room rent", _candidates(), top_n=2)

    assert calls == 0


def test_validation_rejects_empty_query(tmp_path: Path) -> None:
    reranker = Reranker(
        _settings(tmp_path),
        client=httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200))
        ),
    )
    with pytest.raises(ValueError, match="query"):
        reranker.rerank("   ", _candidates(), top_n=1)


def test_validation_rejects_empty_and_oversized_candidates(tmp_path: Path) -> None:
    reranker = Reranker(
        _settings(tmp_path),
        client=httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200))
        ),
    )
    with pytest.raises(ValueError, match="candidates"):
        reranker.rerank("query", [], top_n=1)

    too_many = [
        RerankCandidate(id=f"c-{i}", text=f"text {i}")
        for i in range(MAX_CANDIDATES + 1)
    ]
    with pytest.raises(ValueError, match="MAX_CANDIDATES"):
        reranker.rerank("query", too_many, top_n=1)


def test_validation_rejects_duplicate_candidate_ids(tmp_path: Path) -> None:
    reranker = Reranker(
        _settings(tmp_path),
        client=httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200))
        ),
    )
    dupes = [
        RerankCandidate(id="dup", text="first"),
        RerankCandidate(id="dup", text="second"),
    ]
    with pytest.raises(ValueError, match="duplicate candidate id"):
        reranker.rerank("query", dupes, top_n=1)


@pytest.mark.parametrize("top_n", [0, -1, 4])
def test_validation_rejects_out_of_bounds_top_n(tmp_path: Path, top_n: int) -> None:
    reranker = Reranker(
        _settings(tmp_path),
        client=httpx2.Client(
            transport=httpx2.MockTransport(lambda _: httpx2.Response(200))
        ),
    )
    with pytest.raises(ValueError, match="top_n"):
        reranker.rerank("query", _candidates(), top_n=top_n)


def test_settings_rerank_defaults_and_timeout_validation() -> None:
    settings = Settings.model_validate({})
    assert settings.rerank_model == "cohere/rerank-4-fast"
    assert settings.rerank_providers == ["azure"]
    assert settings.rerank_timeout_s == 10
    assert settings.cache_dir == Path(".cache")

    with pytest.raises(ValidationError):
        Settings.model_validate({"rerank_timeout_s": 0})
