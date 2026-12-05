"""OpenRouter cross-encoder rerank client with disk caching and usage tracking.

Calls OpenRouter's ``POST /api/v1/rerank`` endpoint to re-score retrieval
candidates. Each real call is billed (roughly $0.0022) and deterministic for a
given model, provider list, query, ``top_n`` and candidate set, so responses
are cached on disk under ``<cache_dir>/rerank/<sha256>.json`` using atomic
writes. Every non-cached call appends one JSON line to
``<cache_dir>/usage.jsonl`` so spend and quota stay visible.

Query text, candidate document text, API keys and raw HTTP response bodies are
never logged and never written to the usage log. Logs record only counts,
latency, cache hit/miss, status codes, model, provider and usage figures.
"""

import hashlib
import json
import logging
import os
import random
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Self

import httpx2
from pydantic import BaseModel, ConfigDict, ValidationError

from proviso_core.config import Settings
from proviso_core.usage import current_run_id

logger = logging.getLogger(__name__)

RERANK_URL: Final = "https://openrouter.ai/api/v1/rerank"
MAX_CANDIDATES: Final = 100
MAX_RETRIES: Final = 2
BACKOFF_BASE_S: Final = 0.5
BACKOFF_MAX_S: Final = 10.0
RERANK_CACHE_SUBDIR: Final = "rerank"
USAGE_LOG_FILENAME: Final = "usage.jsonl"
HTTP_TOO_MANY_REQUESTS: Final = 429
HTTP_SERVER_ERROR_MIN: Final = 500
HTTP_SERVER_ERROR_MAX: Final = 600


@dataclass(frozen=True, slots=True)
class RerankCandidate:
    """One candidate document to score against a query."""

    id: str
    text: str


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Reranked candidate IDs paired with relevance scores, best first."""

    ranked: list[tuple[str, float]]
    cached: bool
    cost_usd: float | None
    search_units: int | None


class RerankError(RuntimeError):
    """Raised when a rerank request cannot run or fails."""


class _RerankItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: int
    relevance_score: float


class _RerankUsage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    cost: float | None = None
    search_units: int | None = None


class _RerankResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    results: list[_RerankItem]
    provider: str | None = None
    usage: _RerankUsage | None = None


class _CachedRerank(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ranked: list[tuple[str, float]]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_key(
    model: str,
    providers: Sequence[str],
    query: str,
    top_n: int,
    candidates: Sequence[RerankCandidate],
) -> str:
    """Build a deterministic SHA-256 key over all inputs that affect ranking."""
    payload = {
        "model": model,
        "providers": list(providers),
        "query": query,
        "top_n": top_n,
        "candidates": [[c.id, _sha256_text(c.text)] for c in candidates],
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_inputs(
    query: str, candidates: Sequence[RerankCandidate], top_n: int
) -> None:
    if not query.strip():
        raise ValueError("query must not be empty")
    if not candidates:
        raise ValueError("candidates must not be empty")
    if len(candidates) > MAX_CANDIDATES:
        raise ValueError(
            f"candidates length {len(candidates)} exceeds MAX_CANDIDATES ({MAX_CANDIDATES})"
        )
    seen_ids: set[str] = set()
    for candidate in candidates:
        if candidate.id in seen_ids:
            raise ValueError(f"duplicate candidate id: {candidate.id!r}")
        seen_ids.add(candidate.id)
    if top_n < 1 or top_n > len(candidates):
        raise ValueError(f"top_n must be between 1 and {len(candidates)}, got {top_n}")


def _is_retryable_status(status_code: int) -> bool:
    return (
        status_code == HTTP_TOO_MANY_REQUESTS
        or HTTP_SERVER_ERROR_MIN <= status_code < HTTP_SERVER_ERROR_MAX
    )


def _backoff_seconds(attempt: int, retry_after: str | None = None) -> float:
    """Compute jittered exponential backoff, honouring numeric Retry-After."""
    if retry_after is not None:
        try:
            parsed = float(retry_after)
        except ValueError:
            parsed = None
        if parsed is not None and parsed >= 0:
            return min(parsed, BACKOFF_MAX_S)
    base = BACKOFF_BASE_S * (2**attempt)
    return min(random.uniform(base * 0.5, base), BACKOFF_MAX_S)


def _map_results(
    items: Sequence[_RerankItem],
    candidates: Sequence[RerankCandidate],
    model: str,
) -> list[tuple[str, float]]:
    ranked: list[tuple[str, float]] = []
    for item in items:
        if item.index < 0 or item.index >= len(candidates):
            logger.warning(
                "rerank ignored out-of-range candidate index",
                extra={
                    "model": model,
                    "index": item.index,
                    "candidates": len(candidates),
                },
            )
            continue
        ranked.append((candidates[item.index].id, item.relevance_score))
    ranked.sort(key=lambda pair: pair[1], reverse=True)
    return ranked


class Reranker:
    """Client for OpenRouter's ``/api/v1/rerank`` endpoint with local caching."""

    def __init__(
        self,
        settings: Settings,
        client: httpx2.Client | None = None,
    ) -> None:
        """Initialise the reranker from settings and an optional HTTP client.

        Args:
            settings: App settings supplying model, providers, timeout, cache
                directory and OpenRouter API key.
            client: Optional ``httpx2.Client`` (tests inject one backed by
                ``httpx2.MockTransport``). When omitted, a client is created
                and owned by this instance.
        """
        self._settings = settings
        self._timeout = httpx2.Timeout(settings.rerank_timeout_s)
        self._owns_client = client is None
        self._client = (
            client if client is not None else httpx2.Client(timeout=self._timeout)
        )

    def close(self) -> None:
        """Close the HTTP client if this reranker created it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_n: int,
    ) -> RerankResult:
        """Score and rank candidates against ``query`` using OpenRouter.

        Args:
            query: Non-empty search query.
            candidates: Between 1 and ``MAX_CANDIDATES`` candidates with unique
                IDs.
            top_n: Number of top results requested (``1 <= top_n <= len(candidates)``).

        Returns:
            ``RerankResult`` with ``(candidate_id, relevance_score)`` pairs
            ordered best first, cache status, and optional usage figures.

        Raises:
            ValueError: If ``query``, ``candidates`` or ``top_n`` fail
                validation.
            RerankError: If ``PROVISO_OPENROUTER_API_KEY`` is missing, or the
                HTTP call fails or returns an invalid payload.
        """
        _validate_inputs(query, candidates, top_n)

        key = _cache_key(
            model=self._settings.rerank_model,
            providers=self._settings.rerank_providers,
            query=query,
            top_n=top_n,
            candidates=candidates,
        )
        cached = self._read_cache(key)
        if cached is not None:
            logger.info(
                "rerank cache hit",
                extra={
                    "model": self._settings.rerank_model,
                    "candidates": len(candidates),
                    "top_n": top_n,
                    "results": len(cached.ranked),
                    "cached": True,
                },
            )
            return RerankResult(
                ranked=list(cached.ranked),
                cached=True,
                cost_usd=None,
                search_units=None,
            )

        api_key = self._api_key()
        body = {
            "model": self._settings.rerank_model,
            "query": query,
            "documents": [candidate.text for candidate in candidates],
            "top_n": top_n,
            "provider": {
                "only": list(self._settings.rerank_providers),
                "zdr": True,
                "allow_fallbacks": False,
            },
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        started = time.perf_counter()
        response = self._post_with_retries(headers=headers, body=body)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        try:
            parsed = _RerankResponse.model_validate(response.json())
        except (ValueError, ValidationError) as exc:
            raise RerankError(
                "OpenRouter rerank returned an invalid response body"
            ) from exc

        ranked = _map_results(parsed.results, candidates, self._settings.rerank_model)
        cost_usd = parsed.usage.cost if parsed.usage is not None else None
        search_units = parsed.usage.search_units if parsed.usage is not None else None

        self._write_cache(key, ranked)
        self._append_usage(
            provider=parsed.provider,
            candidate_count=len(candidates),
            top_n=top_n,
            cost_usd=cost_usd,
            search_units=search_units,
            latency_ms=latency_ms,
        )

        logger.info(
            "rerank completed",
            extra={
                "model": self._settings.rerank_model,
                "provider": parsed.provider,
                "status_code": response.status_code,
                "candidates": len(candidates),
                "top_n": top_n,
                "results": len(ranked),
                "cached": False,
                "latency_ms": latency_ms,
                "cost_usd": cost_usd,
                "search_units": search_units,
            },
        )
        return RerankResult(
            ranked=ranked,
            cached=False,
            cost_usd=cost_usd,
            search_units=search_units,
        )

    def _api_key(self) -> str:
        if self._settings.openrouter_api_key is None:
            raise RerankError("PROVISO_OPENROUTER_API_KEY is not set")
        key = self._settings.openrouter_api_key.get_secret_value().strip()
        if not key:
            raise RerankError("PROVISO_OPENROUTER_API_KEY is empty")
        return key

    def _post_with_retries(
        self,
        *,
        headers: dict[str, str],
        body: dict[str, object],
    ) -> httpx2.Response:
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = self._client.post(
                    RERANK_URL,
                    headers=headers,
                    json=body,
                    timeout=self._timeout,
                )
                response.raise_for_status()
                return response
            except httpx2.TimeoutException as exc:
                if attempt < MAX_RETRIES:
                    delay = _backoff_seconds(attempt)
                    logger.warning(
                        "rerank request timed out; retrying",
                        extra={
                            "model": self._settings.rerank_model,
                            "attempt": attempt + 1,
                            "max_attempts": MAX_RETRIES + 1,
                            "delay_s": round(delay, 3),
                        },
                    )
                    time.sleep(delay)
                    continue
                logger.error(
                    "rerank request timed out after retries",
                    extra={
                        "model": self._settings.rerank_model,
                        "attempt": attempt + 1,
                    },
                )
                raise RerankError("OpenRouter rerank request timed out") from exc
            except httpx2.HTTPStatusError as exc:
                status = exc.response.status_code
                if _is_retryable_status(status) and attempt < MAX_RETRIES:
                    delay = _backoff_seconds(
                        attempt, exc.response.headers.get("Retry-After")
                    )
                    logger.warning(
                        "rerank request failed with retryable status; retrying",
                        extra={
                            "model": self._settings.rerank_model,
                            "status_code": status,
                            "attempt": attempt + 1,
                            "max_attempts": MAX_RETRIES + 1,
                            "delay_s": round(delay, 3),
                        },
                    )
                    time.sleep(delay)
                    continue
                logger.error(
                    "rerank request failed",
                    extra={
                        "model": self._settings.rerank_model,
                        "status_code": status,
                        "attempt": attempt + 1,
                    },
                )
                raise RerankError(
                    f"OpenRouter rerank failed with HTTP {status}"
                ) from exc
            except httpx2.HTTPError as exc:
                logger.error(
                    "rerank transport error",
                    extra={
                        "model": self._settings.rerank_model,
                        "attempt": attempt + 1,
                        "error_type": type(exc).__name__,
                    },
                )
                raise RerankError("OpenRouter rerank transport error") from exc

        raise RerankError("OpenRouter rerank exhausted retries")

    def _cache_path(self, key: str) -> Path:
        return self._settings.cache_dir / RERANK_CACHE_SUBDIR / f"{key}.json"

    def _read_cache(self, key: str) -> _CachedRerank | None:
        path = self._cache_path(key)
        if not path.is_file():
            return None
        try:
            raw = path.read_text(encoding="utf-8")
            return _CachedRerank.model_validate(json.loads(raw))
        except (OSError, ValueError, ValidationError):
            logger.warning(
                "rerank cache entry unreadable; treating as miss",
                extra={"cache_key": key},
            )
            return None

    def _write_cache(self, key: str, ranked: list[tuple[str, float]]) -> None:
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"ranked": [[cid, score] for cid, score in ranked]},
            separators=(",", ":"),
        )
        # Write to a temp file in the same directory and close before os.replace
        # so the replacement is atomic on both POSIX and Windows.
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(payload)
            os.replace(tmp_path, path)
        except OSError:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise

    def _append_usage(
        self,
        *,
        provider: str | None,
        candidate_count: int,
        top_n: int,
        cost_usd: float | None,
        search_units: int | None,
        latency_ms: float,
    ) -> None:
        usage_path = self._settings.cache_dir / USAGE_LOG_FILENAME
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "run_id": current_run_id.get(),
            "kind": "rerank",
            "model": self._settings.rerank_model,
            "provider": provider,
            "candidates": candidate_count,
            "top_n": top_n,
            "cost": cost_usd,
            "search_units": search_units,
            "latency_ms": latency_ms,
        }
        with usage_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
