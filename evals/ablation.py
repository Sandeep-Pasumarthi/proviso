"""Retrieval ablation runner and offline report generator.

Runs frozen evaluation queries through ``proviso_core.retrieval`` once, stores
the raw per-query rankings without query or chunk text, and scores multiple
retrieval configurations (single signals, hybrid RRF, cross-encoder reranking,
identifier boost, and complaint-only queries) offline from those stored files.

Usage:
    uv run python -m evals.ablation retrieve --queries evals/queries/dev.jsonl
    uv run python -m evals.ablation retrieve --queries evals/queries/dev.jsonl --dry-run --out /tmp/ablation
    uv run python -m evals.ablation report [--out evals/reports]
"""

import argparse
import contextlib
import json
import logging
import os
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from evals.compare_runs import PAIRED_BOOTSTRAP_RESAMPLES, RunComparison, compare_values
from evals.content import CaseContent, load_content
from evals.design import CaseTuple, load_cases
from evals.pooling import ChunkRef, clause_list, page_list, round_robin
from evals.queries.generate import sha256_file, verify_lock
from evals.run import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CONFIDENCE,
    bootstrap_interval,
    evidence_recall_at_k,
    oracle_ceiling,
    random_evidence_baseline,
    recall_at_k,
    reciprocal_rank,
)
from evals.split import differences, fingerprint, load_frozen
from proviso_core.config import Settings, get_settings
from proviso_core.fusion import RRF_K
from proviso_core.rerank import RerankCandidate, Reranker, RerankResult
from proviso_core.retrieval import (
    ALL_SIGNALS,
    DEFAULT_TOP_K,
    HYBRID_CANDIDATES,
    IDENTIFIER_BM25_WEIGHT,
    Hit,
    HybridResult,
    NoWordingInForce,
    Reranking,
    SearchIndex,
    Signal,
    hybrid_search_case,
    hybrid_search_policy,
    identifier_terms,
)
from proviso_core.vectorstore import (
    POLICY_NAMESPACE,
    SPARSE_MODEL,
    TEXT_FIELD,
    get_client,
)

logger = logging.getLogger(__name__)

DEFAULT_ABLATION_DIR: Final = Path("evals/reports/ablation")
DEFAULT_REPORTS_DIR: Final = Path("evals/reports")
VETOES_FILE: Final = Path("evals/queries/vetoes.json")
RANKINGS_FILENAME: Final = "rankings.jsonl"
CONFIG_FILENAME: Final = "config.json"
REPORT_JSON_FILENAME: Final = "retrieval-ablation.json"
REPORT_MD_FILENAME: Final = "retrieval-ablation.md"

FUSED_LIST_CAP: Final = 50
RECALL_K_VALUES: Final[tuple[int, ...]] = (5, 10, 50)
RERANKED_RECALL_K_VALUES: Final[tuple[int, ...]] = (5, 10)
EVIDENCE_K_VALUES: Final[tuple[int, ...]] = (3, 5)
ORACLE_K_VALUES: Final[tuple[int, ...]] = (5, 10)
LATENCY_QUANTILES: Final = 100
LATENCY_DECIMALS: Final = 1
COST_DECIMALS: Final = 6
HEADLINE_STEM: Final = "dev"
REFERENCE_ROW: Final = "rrf"
LATENCY_MEASURED_NOTE: Final = (
    "laptop to Pinecone us-east-1; rerank latency only from non-cached calls"
)
CACHED_LATENCY_LABEL: Final = "n/a (cached)"

QueryKind = Literal["issue", "complaint"]
TargetKind = Literal["policy", "case"]
ListName = Literal["dense", "sparse", "bm25", "fused", "reranked"]
QueryFilter = Literal["all", "complaint"]

# Key uniquely identifying one stored search call in rankings.jsonl.
RecordKey = tuple[str, str, TargetKind, bool]


class AblationError(RuntimeError):
    """Raised when an ablation precondition fails or stored artefacts are invalid."""


class QueryEntry(BaseModel):
    """Minimal query row read from a frozen query JSONL file."""

    model_config = ConfigDict(extra="ignore")

    case_id: str = Field(min_length=1)
    query_id: str = Field(min_length=1)
    kind: QueryKind
    text: str = Field(min_length=1)
    generator: str = ""


class VetoEntry(BaseModel):
    """One vetoed query record from ``evals/queries/vetoes.json``."""

    model_config = ConfigDict(extra="ignore")

    query_id: str = Field(min_length=1)
    file: str = Field(min_length=1)
    rule: int | str


class VetoesFile(BaseModel):
    """Schema of ``evals/queries/vetoes.json``."""

    model_config = ConfigDict(extra="ignore")

    vetoed: list[VetoEntry] = Field(default_factory=list)


class PolicyRankingLists(BaseModel):
    """Ranked clause ID lists stored for one policy search call."""

    model_config = ConfigDict(extra="forbid")

    dense: list[str | None]
    sparse: list[str | None]
    bm25: list[str | None]
    fused: list[str | None]
    reranked: list[str | None]


CaseListItem = tuple[str | None, int | None, int | None]


class CaseRankingLists(BaseModel):
    """Ranked ``[doc_id, page_start, page_end]`` lists stored for one case call."""

    model_config = ConfigDict(extra="forbid")

    dense: list[CaseListItem]
    sparse: list[CaseListItem]
    bm25: list[CaseListItem]
    fused: list[CaseListItem]
    reranked: list[CaseListItem]


class _BaseRankingRecord(BaseModel):
    """Fields shared by policy and case records in ``rankings.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    query_id: str
    kind: QueryKind
    boost: bool
    identifiers: list[str]
    reranked: bool
    rerank_cached: bool | None
    rerank_cost_usd: float | None
    latency_ms: dict[str, float]


class PolicyRankingRecord(_BaseRankingRecord):
    """One policy search-call line written to ``rankings.jsonl``."""

    target: Literal["policy"]
    lists: PolicyRankingLists


class CaseRankingRecord(_BaseRankingRecord):
    """One case search-call line written to ``rankings.jsonl``."""

    target: Literal["case"]
    lists: CaseRankingLists


RankingRecord = Annotated[
    PolicyRankingRecord | CaseRankingRecord,
    Field(discriminator="target"),
]
_RANKING_RECORD_ADAPTER: Final[TypeAdapter[RankingRecord]] = TypeAdapter(RankingRecord)


class AblationConfig(BaseModel):
    """Metadata written to ``config.json`` alongside ``rankings.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    query_file: str
    query_file_sha256: str
    vetoed_ids_dropped: list[str]
    n_queries: int
    n_cases: int
    index_name: str
    dense_model: str
    sparse_model: str | None = None
    rerank_model: str
    rerank_providers: list[str]
    rrf_k: int
    candidates: int
    top_k: int
    boost_weight: float
    split_digests: dict[str, str]
    run_date_utc: str
    rerank_real_calls: int
    rerank_cost_usd: float
    latency_measured: str


@dataclass(frozen=True, slots=True)
class RowSpec:
    """Offline scoring specification for one ablation table row."""

    name: str
    queries: QueryFilter
    policy_list: ListName
    case_list: ListName
    use_boost: bool = False
    is_reranked: bool = False


ROW_SPECS: Final[tuple[RowSpec, ...]] = (
    RowSpec(name="dense", queries="all", policy_list="dense", case_list="dense"),
    RowSpec(name="sparse", queries="all", policy_list="sparse", case_list="sparse"),
    RowSpec(name="bm25", queries="all", policy_list="bm25", case_list="bm25"),
    RowSpec(name="rrf", queries="all", policy_list="fused", case_list="fused"),
    RowSpec(
        name="rrf-rerank",
        queries="all",
        policy_list="reranked",
        case_list="reranked",
        is_reranked=True,
    ),
    RowSpec(
        name="rrf-boost",
        queries="all",
        policy_list="fused",
        case_list="fused",
        use_boost=True,
    ),
    RowSpec(
        name="rrf-boost-rerank",
        queries="all",
        policy_list="reranked",
        case_list="reranked",
        use_boost=True,
        is_reranked=True,
    ),
    RowSpec(
        name="complaint-rrf",
        queries="complaint",
        policy_list="fused",
        case_list="fused",
    ),
    RowSpec(
        name="complaint-rrf-rerank",
        queries="complaint",
        policy_list="reranked",
        case_list="reranked",
        is_reranked=True,
    ),
)


class RecordingReranker:
    """Wrapper around a ``Reranking`` client that captures per-call cache and cost."""

    def __init__(self, inner: Reranking) -> None:
        """Wrap an existing reranker implementation.

        Args:
            inner: Underlying ``Reranking`` object (real ``Reranker`` or test fake).
        """
        self._inner = inner
        self.last_result: RerankResult | None = None
        self.real_calls: int = 0
        self.total_cost_usd: float = 0.0

    def reset_last(self) -> None:
        """Clear the last-call result before issuing a new hybrid search."""
        self.last_result = None

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_n: int,
    ) -> RerankResult:
        """Forward to the wrapped reranker and record cache and cost metadata.

        Args:
            query: Search query string.
            candidates: Candidate chunks to score.
            top_n: Maximum number of top results to return.

        Returns:
            The underlying :class:`RerankResult`.
        """
        result = self._inner.rerank(query, candidates, top_n=top_n)
        self.last_result = result
        if not result.cached:
            self.real_calls += 1
            if result.cost_usd is not None:
                self.total_cost_usd += result.cost_usd
        return result


# ---------------------------------------------------------------------------
# Offline dry-run fakes (no network, no API keys)
# ---------------------------------------------------------------------------

_DRY_RUN_SIGNAL_TYPE: Final[dict[str, Signal]] = {
    "embed": "dense",
    "sparse_embed": "sparse",
    "text": "bm25",
}


class _DryRunMatch:
    """Minimal match object satisfying ``proviso_core.retrieval._SearchMatch``."""

    def __init__(self, record_id: str, score: float, fields: dict[str, Any]) -> None:
        self._id = record_id
        self._score = score
        self._fields = fields

    @property
    def id(self) -> str:
        return self._id

    @property
    def score(self) -> float | None:
        return self._score

    def to_dict(self) -> dict[str, Any]:
        return {"_id": self._id, "_score": self._score, **self._fields}


class _DryRunSearchResponse:
    """Minimal response satisfying ``proviso_core.retrieval._SearchResponse``."""

    def __init__(self, matches: Sequence[_DryRunMatch]) -> None:
        self._matches = list(matches)

    @property
    def matches(self) -> Sequence[_DryRunMatch]:
        return self._matches


class _DryRunFetchResponse:
    """Minimal empty response satisfying ``proviso_core.retrieval._FetchResponse``."""

    @property
    def documents(self) -> Mapping[str, _DryRunMatch]:
        return {}

    @property
    def pagination(self) -> None:
        return None


def _extract_filter_product(filter_: Mapping[str, Any] | None) -> str:
    """Read the product key from an in-force filter dict, defaulting to health."""
    if not filter_:
        return "health"
    clauses = filter_.get("$and")
    if isinstance(clauses, list):
        for clause in clauses:
            if isinstance(clause, Mapping) and "product" in clause:
                eq = clause["product"]
                if isinstance(eq, Mapping) and isinstance(eq.get("$eq"), str):
                    return str(eq["$eq"])
    return "health"


class _DryRunDocuments:
    """Deterministic in-memory search surface for ``retrieve --dry-run``."""

    def search(
        self,
        *,
        namespace: str,
        score_by: Sequence[Mapping[str, Any]],
        top_k: int,
        include_fields: Sequence[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> _DryRunSearchResponse:
        del include_fields, timeout
        signal = _DRY_RUN_SIGNAL_TYPE[str(score_by[0]["type"])]
        if namespace == POLICY_NAMESPACE:
            product = _extract_filter_product(filter)
            return _DryRunSearchResponse(self._policy_matches(product, signal)[:top_k])
        case_id = namespace.removeprefix("case-")
        return _DryRunSearchResponse(self._case_matches(case_id, signal)[:top_k])

    def fetch(
        self,
        *,
        namespace: str,
        filter: Mapping[str, Any] | None = None,
        include_fields: Sequence[str] | None = None,
        pagination_token: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> _DryRunFetchResponse:
        del namespace, filter, include_fields, pagination_token, limit, timeout
        return _DryRunFetchResponse()

    def _policy_matches(self, product: str, signal: Signal) -> list[_DryRunMatch]:
        # Distinct orders per signal exercise RRF and include one front-matter slot.
        if product == "motor":
            clauses: list[str | None] = [
                "motor:v2:s1.1",
                "motor:v2:cond.1",
                None,
                "motor:v2:ge.1",
                "motor:v2:s1.dep",
                "motor:v2:imt.22",
            ]
        else:
            clauses = [
                "health:v2:4.1",
                "health:v2:4.1.note1",
                None,
                "health:v2:6.1",
                "health:v2:9.3",
                "health:v2:7.1",
            ]
        offset = {"dense": 0, "sparse": 1, "bm25": 2}[signal]
        rotated = clauses[offset:] + clauses[:offset]
        return [
            _DryRunMatch(
                record_id=f"dry-policy-{product}-{cid or 'front'}-{idx}",
                score=round(1.0 - idx * 0.1, 3),
                fields={
                    TEXT_FIELD: f"dry-run synthetic policy chunk {idx}",
                    "clause_id": cid,
                    "product": product,
                    "version": "v2",
                },
            )
            for idx, cid in enumerate(rotated)
        ]

    def _case_matches(self, case_id: str, signal: Signal) -> list[_DryRunMatch]:
        items = [
            (f"{case_id}-D01", 1, 1),
            (f"{case_id}-D02", 1, 2),
            (f"{case_id}-D03", 1, 1),
            (f"{case_id}-D04", 1, 1),
        ]
        offset = {"dense": 0, "sparse": 1, "bm25": 2}[signal]
        rotated = items[offset:] + items[:offset]
        return [
            _DryRunMatch(
                record_id=f"dry-case-{doc_id}-p{p_start}-{p_end}",
                score=round(1.0 - idx * 0.1, 3),
                fields={
                    TEXT_FIELD: f"dry-run synthetic case chunk {idx}",
                    "case_id": case_id,
                    "doc_id": doc_id,
                    "page_start": p_start,
                    "page_end": p_end,
                },
            )
            for idx, (doc_id, p_start, p_end) in enumerate(rotated)
        ]


class DryRunIndex:
    """Offline fake implementing ``SearchIndex`` for ``retrieve --dry-run``."""

    def __init__(self) -> None:
        self._documents = _DryRunDocuments()

    @property
    def documents(self) -> _DryRunDocuments:
        return self._documents


class DryRunReranker:
    """Offline fake implementing ``Reranking`` for ``retrieve --dry-run``."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RerankCandidate],
        *,
        top_n: int,
    ) -> RerankResult:
        """Return a deterministic re-ordering of candidates without network calls.

        Args:
            query: Search query string.
            candidates: Candidate chunks to score.
            top_n: Maximum number of top results to return.

        Returns:
            A non-cached ``RerankResult`` with zero cost.
        """
        del query
        ordered = list(reversed(candidates))[:top_n]
        ranked = [
            (candidate.id, round(1.0 - idx * 0.05, 4))
            for idx, candidate in enumerate(ordered)
        ]
        return RerankResult(
            ranked=ranked,
            cached=False,
            cost_usd=0.0,
            search_units=1,
        )


# ---------------------------------------------------------------------------
# Guardrails, loading and pure helpers
# ---------------------------------------------------------------------------


def _check_frozen_dev() -> dict[str, str]:
    """Refuse to run if the dev split, reference files or schema changed.

    Returns:
        Frozen split digests (``dev_digest``, ``test_digest``,
        ``references_digest``).

    Raises:
        AblationError: If ``evals/split.json`` is missing or out of date.
    """
    try:
        frozen = load_frozen()
        current = fingerprint()
    except (FileNotFoundError, ValueError) as exc:
        raise AblationError(f"cannot verify frozen split: {exc}") from exc

    blocking = [
        change
        for change in differences(frozen, current)
        if change.scope in {"dev", "references", "schema"}
    ]
    if blocking:
        lines = "\n".join(f"  {c}" for c in blocking)
        raise AblationError(
            f"the golden set changed since it was frozen:\n{lines}\n"
            "run: uv run python -m evals.split verify"
        )
    return {
        key: str(frozen[key])
        for key in ("dev_digest", "test_digest", "references_digest")
    }


def _check_query_lock(
    lock_checker: Callable[[], list[str]] | None = None,
) -> None:
    """Refuse to run if ``evals/queries/lock.json`` reports any problem.

    Args:
        lock_checker: Optional callable returning a list of lock mismatch strings;
            defaults to :func:`evals.queries.generate.verify_lock`.

    Raises:
        AblationError: If the lock file is missing or reports problems.
    """
    checker = lock_checker if lock_checker is not None else verify_lock
    try:
        problems = checker()
    except (FileNotFoundError, ValueError) as exc:
        raise AblationError(f"cannot verify query lock: {exc}") from exc
    if problems:
        lines = "\n".join(f"  {problem}" for problem in problems)
        raise AblationError(
            f"query lock verification failed ({len(problems)} problem(s)):\n{lines}"
        )


def load_queries(path: Path) -> list[QueryEntry]:
    """Load query entries from a JSONL file, preserving file order.

    Args:
        path: Path to a query JSONL file.

    Returns:
        Validated :class:`QueryEntry` items in the exact order they appear in ``path``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If any non-blank line is invalid JSON or fails schema validation.
    """
    if not path.exists():
        raise FileNotFoundError(f"query file not found: {path}")
    entries: list[QueryEntry] = []
    for line_no, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            entries.append(QueryEntry.model_validate_json(stripped))
        except ValidationError as exc:
            raise ValueError(f"{path}:{line_no}: invalid query row: {exc}") from exc
    return entries


def load_vetoes(path: Path = VETOES_FILE) -> dict[str, set[str]]:
    """Load per-file vetoed query IDs from ``vetoes.json``.

    Args:
        path: Path to ``vetoes.json``.

    Returns:
        Mapping from query filename (e.g. ``"dev.jsonl"``) to its set of vetoed
        ``query_id`` values.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If ``path`` is not valid JSON or violates the schema.
    """
    if not path.exists():
        raise FileNotFoundError(f"vetoes file not found: {path}")
    try:
        parsed = VetoesFile.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(f"{path}: invalid vetoes schema: {exc}") from exc

    by_file: dict[str, set[str]] = defaultdict(set)
    for item in parsed.vetoed:
        by_file[item.file].add(item.query_id)
    return dict(by_file)


def filter_queries(
    queries: Sequence[QueryEntry],
    *,
    query_filename: str,
    vetoes_by_file: Mapping[str, set[str]],
    dev_case_ids: set[str],
    selected_cases: Sequence[str] | None = None,
) -> tuple[list[QueryEntry], list[str]]:
    """Filter queries to dev cases (plus optional subset) and drop file-specific vetoes.

    Preserves the original file order of ``queries``. Vetoed IDs from other
    files in ``vetoes_by_file`` are ignored.

    Args:
        queries: Raw query rows loaded in file order.
        query_filename: Basename of the query file (e.g. ``"dev.jsonl"``).
        vetoes_by_file: Mapping from filename to set of vetoed ``query_id`` values.
        dev_case_ids: Allowed case IDs belonging to the dev split.
        selected_cases: Optional explicit subset of dev case IDs (from ``--cases``).

    Returns:
        Tuple ``(kept_queries, vetoed_ids_dropped)`` where ``kept_queries`` is
        in file order and ``vetoed_ids_dropped`` is sorted.

    Raises:
        ValueError: If ``selected_cases`` is empty or names a non-dev case.
    """
    if selected_cases is not None:
        cleaned = [cid.strip() for cid in selected_cases if cid.strip()]
        if not cleaned:
            raise ValueError("--cases must name at least one case ID")
        non_dev = sorted(set(cleaned) - dev_case_ids)
        if non_dev:
            raise ValueError(
                f"refusing to run on non-dev or unknown case(s): {', '.join(non_dev)}"
            )
        allowed_cases = set(cleaned)
    else:
        allowed_cases = dev_case_ids

    file_vetoes = vetoes_by_file.get(query_filename, set())
    kept: list[QueryEntry] = []
    dropped: set[str] = set()
    for entry in queries:
        if entry.case_id not in allowed_cases:
            continue
        if entry.query_id in file_vetoes:
            dropped.add(entry.query_id)
            continue
        kept.append(entry)
    return kept, sorted(dropped)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically using a same-directory temp file and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(text.encode("utf-8"))
        os.replace(tmp_path, path)
    except OSError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _relative_posix(path: Path) -> str:
    """Return a POSIX path relative to cwd when possible, else ``path.as_posix()``."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _policy_items(hits: Sequence[Hit]) -> list[str | None]:
    return [hit.clause_id for hit in hits]


def _case_items(hits: Sequence[Hit]) -> list[list[str | int | None]]:
    return [[hit.doc_id, hit.page_start, hit.page_end] for hit in hits]


def _build_ranking_record(
    *,
    query: QueryEntry,
    target: TargetKind,
    boost: bool,
    identifiers: list[str],
    result: HybridResult,
    rerank_result: RerankResult | None,
) -> dict[str, Any]:
    """Serialize one ``HybridResult`` into the compact ``rankings.jsonl`` shape."""
    if target == "policy":
        lists: dict[str, Any] = {
            "dense": _policy_items(result.signal_hits.get("dense", ())),
            "sparse": _policy_items(result.signal_hits.get("sparse", ())),
            "bm25": _policy_items(result.signal_hits.get("bm25", ())),
            "fused": _policy_items(result.fused[:FUSED_LIST_CAP]),
            "reranked": _policy_items(result.hits),
        }
    else:
        lists = {
            "dense": _case_items(result.signal_hits.get("dense", ())),
            "sparse": _case_items(result.signal_hits.get("sparse", ())),
            "bm25": _case_items(result.signal_hits.get("bm25", ())),
            "fused": _case_items(result.fused[:FUSED_LIST_CAP]),
            "reranked": _case_items(result.hits),
        }

    rerank_cached = rerank_result.cached if rerank_result is not None else None
    rounded_latency = {
        stage: round(ms, LATENCY_DECIMALS)
        for stage, ms in sorted(result.latency_ms.items())
    }
    return {
        "case_id": query.case_id,
        "query_id": query.query_id,
        "kind": query.kind,
        "target": target,
        "boost": boost,
        "identifiers": identifiers,
        "lists": lists,
        "reranked": result.reranked,
        "rerank_cached": rerank_cached,
        "rerank_cost_usd": result.rerank_cost_usd,
        "latency_ms": rounded_latency,
    }


# ---------------------------------------------------------------------------
# Retrieve command
# ---------------------------------------------------------------------------


def retrieve(
    *,
    queries_path: Path,
    index_name: str | None = None,
    cases_filter: Sequence[str] | None = None,
    dry_run: bool = False,
    out_dir: Path | None = None,
    vetoes_path: Path = VETOES_FILE,
    settings: Settings | None = None,
    index: SearchIndex | None = None,
    reranker: Reranking | None = None,
    cases_loader: Callable[[], list[CaseTuple]] | None = None,
    lock_checker: Callable[[], list[str]] | None = None,
    split_checker: Callable[[], dict[str, str]] | None = None,
    run_date: date | None = None,
) -> Path:
    """Run retrieval sequentially for every active dev query and write raw rankings.

    Args:
        queries_path: Path to a frozen query JSONL file (e.g. ``evals/queries/dev.jsonl``).
        index_name: Optional Pinecone index override; defaults to ``settings.pinecone_index``.
        cases_filter: Optional subset of dev case IDs (for smoke runs).
        dry_run: When ``True``, use offline fake index and reranker with no network.
        out_dir: Base output directory; files are written under ``<out_dir>/<stem>/``.
            Required when ``dry_run=True``; defaults to ``evals/reports/ablation``.
        vetoes_path: Path to ``vetoes.json``.
        settings: Optional ``Settings`` instance; defaults to validated defaults
            (without reading ``.env``) in dry-run mode or ``get_settings()`` in live mode.
        index: Optional injected ``SearchIndex`` (for tests).
        reranker: Optional injected ``Reranking`` client (for tests).
        cases_loader: Optional loader returning all ``CaseTuple`` objects.
        lock_checker: Optional callable verifying ``evals/queries/lock.json``.
        split_checker: Optional callable verifying ``evals/split.json`` and returning digests.
        run_date: Optional UTC date override (defaults to today UTC).

    Returns:
        Directory containing the written ``rankings.jsonl`` and ``config.json``.

    Raises:
        AblationError: If lock/split checks fail, ``--out`` is missing with
            ``--dry-run``, no active queries remain, or ``NoWordingInForce`` occurs.
        FileNotFoundError: If ``queries_path`` or ``vetoes_path`` is missing.
        ValueError: If query/veto schemas or ``cases_filter`` are invalid.
    """
    if dry_run and out_dir is None:
        raise AblationError("--out is required when using --dry-run")

    _check_query_lock(lock_checker)
    active_split_checker = (
        split_checker if split_checker is not None else _check_frozen_dev
    )
    split_digests = active_split_checker()

    active_cases_loader = cases_loader if cases_loader is not None else load_cases
    all_cases = active_cases_loader()
    dev_cases = {case.case_id: case for case in all_cases if case.split == "dev"}

    raw_queries = load_queries(queries_path)
    vetoes_by_file = load_vetoes(vetoes_path)
    active_queries, vetoed_dropped = filter_queries(
        raw_queries,
        query_filename=queries_path.name,
        vetoes_by_file=vetoes_by_file,
        dev_case_ids=set(dev_cases),
        selected_cases=cases_filter,
    )
    if not active_queries:
        raise AblationError(f"no active dev queries found in {queries_path}")

    resolved_settings = (
        settings
        if settings is not None
        else (Settings.model_validate({}) if dry_run else get_settings())
    )
    resolved_index_name = (
        index_name
        if index_name is not None
        else ("dry-run" if dry_run else resolved_settings.pinecone_index)
    )
    policies_dir = resolved_settings.policies_dir

    with contextlib.ExitStack() as stack:
        if index is not None:
            active_index: SearchIndex = index
        elif dry_run:
            active_index = DryRunIndex()
        else:
            active_index = get_client(resolved_settings).index(name=resolved_index_name)

        if reranker is not None:
            inner_reranker: Reranking = reranker
        elif dry_run:
            inner_reranker = DryRunReranker()
        else:
            inner_reranker = stack.enter_context(Reranker(resolved_settings))

        recorder = RecordingReranker(inner_reranker)
        records: list[dict[str, Any]] = []

        # Group queries by case_id (sorted) for clean per-case progress logging,
        # preserving each case's file order internally.
        by_case: dict[str, list[QueryEntry]] = defaultdict(list)
        for query in active_queries:
            by_case[query.case_id].append(query)

        for case_id in sorted(by_case):
            case = dev_cases[case_id]
            case_queries = by_case[case_id]
            case_started = time.perf_counter()
            case_calls = 0
            case_boost_calls = 0

            for query in case_queries:
                identifiers = identifier_terms(query.text)

                # 1. Plain policy search (gold-conditioned on product and start date).
                recorder.reset_last()
                policy_result = hybrid_search_policy(
                    active_index,
                    query.text,
                    case.product,
                    case.key_facts.policy_period_start,
                    policies_dir=policies_dir,
                    reranker=recorder,
                    signals=ALL_SIGNALS,
                    candidates=HYBRID_CANDIDATES,
                    top_k=DEFAULT_TOP_K,
                    identifier_boost=False,
                    expand_parents=False,
                )
                if isinstance(policy_result, NoWordingInForce):
                    raise AblationError(
                        f"{case_id}: NoWordingInForce for product={policy_result.product!r} "
                        f"on {policy_result.on.isoformat()}"
                    )
                records.append(
                    _build_ranking_record(
                        query=query,
                        target="policy",
                        boost=False,
                        identifiers=identifiers,
                        result=policy_result,
                        rerank_result=recorder.last_result,
                    )
                )
                case_calls += 1

                # 2. Case document search.
                recorder.reset_last()
                case_result = hybrid_search_case(
                    active_index,
                    query.text,
                    case_id=case_id,
                    reranker=recorder,
                    signals=ALL_SIGNALS,
                    candidates=HYBRID_CANDIDATES,
                    top_k=DEFAULT_TOP_K,
                    identifier_boost=False,
                )
                records.append(
                    _build_ranking_record(
                        query=query,
                        target="case",
                        boost=False,
                        identifiers=identifiers,
                        result=case_result,
                        rerank_result=recorder.last_result,
                    )
                )
                case_calls += 1

                # 3. Identifier-boosted policy search, only when identifiers exist.
                if identifiers:
                    recorder.reset_last()
                    boost_result = hybrid_search_policy(
                        active_index,
                        query.text,
                        case.product,
                        case.key_facts.policy_period_start,
                        policies_dir=policies_dir,
                        reranker=recorder,
                        signals=ALL_SIGNALS,
                        candidates=HYBRID_CANDIDATES,
                        top_k=DEFAULT_TOP_K,
                        identifier_boost=True,
                        expand_parents=False,
                    )
                    if isinstance(boost_result, NoWordingInForce):
                        raise AblationError(
                            f"{case_id}: NoWordingInForce for product={boost_result.product!r} "
                            f"on {boost_result.on.isoformat()}"
                        )
                    records.append(
                        _build_ranking_record(
                            query=query,
                            target="policy",
                            boost=True,
                            identifiers=identifiers,
                            result=boost_result,
                            rerank_result=recorder.last_result,
                        )
                    )
                    case_calls += 1
                    case_boost_calls += 1

            case_elapsed_ms = (time.perf_counter() - case_started) * 1000.0
            logger.info(
                "ablation case retrieved case_id=%s queries=%d search_calls=%d "
                "boost_calls=%d elapsed_ms=%.1f",
                case_id,
                len(case_queries),
                case_calls,
                case_boost_calls,
                case_elapsed_ms,
                extra={
                    "case_id": case_id,
                    "queries": len(case_queries),
                    "search_calls": case_calls,
                    "boost_calls": case_boost_calls,
                    "elapsed_ms": round(case_elapsed_ms, LATENCY_DECIMALS),
                },
            )

    records.sort(
        key=lambda r: (r["case_id"], r["query_id"], r["target"], bool(r["boost"]))
    )

    stem = queries_path.stem
    base_dir = out_dir if out_dir is not None else DEFAULT_ABLATION_DIR
    target_dir = base_dir / stem

    rankings_text = "".join(
        json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
        for record in records
    )
    utc_day = (run_date or datetime.now(UTC).date()).isoformat()
    config_payload: dict[str, Any] = {
        "query_file": _relative_posix(queries_path),
        "query_file_sha256": sha256_file(queries_path),
        "vetoed_ids_dropped": vetoed_dropped,
        "n_queries": len(active_queries),
        "n_cases": len(by_case),
        "index_name": resolved_index_name,
        "dense_model": resolved_settings.pinecone_dense_model,
        "sparse_model": SPARSE_MODEL,
        "rerank_model": resolved_settings.rerank_model,
        "rerank_providers": list(resolved_settings.rerank_providers),
        "rrf_k": RRF_K,
        "candidates": HYBRID_CANDIDATES,
        "top_k": DEFAULT_TOP_K,
        "boost_weight": IDENTIFIER_BM25_WEIGHT,
        "split_digests": split_digests,
        "run_date_utc": utc_day,
        "rerank_real_calls": recorder.real_calls,
        "rerank_cost_usd": round(recorder.total_cost_usd, COST_DECIMALS),
        "latency_measured": LATENCY_MEASURED_NOTE,
    }
    config_text = (
        json.dumps(config_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )

    _atomic_write_text(target_dir / RANKINGS_FILENAME, rankings_text)
    _atomic_write_text(target_dir / CONFIG_FILENAME, config_text)
    return target_dir


# ---------------------------------------------------------------------------
# Offline scoring & report generation
# ---------------------------------------------------------------------------


def load_rankings(path: Path) -> list[RankingRecord]:
    """Load and validate all rows from a ``rankings.jsonl`` file.

    Args:
        path: Path to ``rankings.jsonl``.

    Returns:
        Validated :class:`RankingRecord` objects in file order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If any line fails JSON or Pydantic validation.
    """
    if not path.exists():
        raise FileNotFoundError(f"rankings file not found: {path}")
    records: list[RankingRecord] = []
    for line_no, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            records.append(_RANKING_RECORD_ADAPTER.validate_json(stripped))
        except ValidationError as exc:
            raise ValueError(
                f"{path}:{line_no}: invalid ranking record: {exc}"
            ) from exc
    return records


def load_config(path: Path) -> AblationConfig:
    """Load and validate an ablation ``config.json`` file.

    Args:
        path: Path to ``config.json``.

    Returns:
        Validated :class:`AblationConfig`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file fails JSON or Pydantic validation.
    """
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    try:
        return AblationConfig.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        raise ValueError(f"{path}: invalid config schema: {exc}") from exc


def index_rankings(records: Sequence[RankingRecord]) -> dict[RecordKey, RankingRecord]:
    """Build a lookup table keyed by ``(case_id, query_id, target, boost)``.

    Args:
        records: Stored ranking records.

    Returns:
        Dictionary mapping each record key to its :class:`RankingRecord`.

    Raises:
        ValueError: If two records share the same key.
    """
    indexed: dict[RecordKey, RankingRecord] = {}
    for record in records:
        key: RecordKey = (record.case_id, record.query_id, record.target, record.boost)
        if key in indexed:
            raise ValueError(f"duplicate ranking record for key {key!r}")
        indexed[key] = record
    return indexed


def select_policy_record(
    row: RowSpec,
    query: QueryEntry,
    records: Mapping[RecordKey, RankingRecord],
) -> RankingRecord:
    """Select the policy ranking record used by ``row`` for ``query``.

    For boosted rows, returns the ``boost=True`` policy call when present and
    falls back to the plain ``boost=False`` policy call otherwise.

    Args:
        row: Ablation row specification.
        query: Query being scored.
        records: Lookup table from :func:`index_rankings`.

    Returns:
        The selected policy :class:`RankingRecord`.

    Raises:
        AblationError: If the plain policy record is missing.
    """
    if row.use_boost:
        boosted = records.get((query.case_id, query.query_id, "policy", True))
        if boosted is not None:
            return boosted
    plain = records.get((query.case_id, query.query_id, "policy", False))
    if plain is None:
        raise AblationError(
            f"missing policy ranking for case={query.case_id} query={query.query_id}"
        )
    return plain


def select_case_record(
    row: RowSpec,
    query: QueryEntry,
    records: Mapping[RecordKey, RankingRecord],
) -> RankingRecord:
    """Select the case ranking record used by ``row`` for ``query``.

    Args:
        row: Ablation row specification.
        query: Query being scored.
        records: Lookup table from :func:`index_rankings`.

    Returns:
        The selected case :class:`RankingRecord`.

    Raises:
        AblationError: If the case record is missing.
    """
    del row
    case_rec = records.get((query.case_id, query.query_id, "case", False))
    if case_rec is None:
        raise AblationError(
            f"missing case ranking for case={query.case_id} query={query.query_id}"
        )
    return case_rec


def row_policy_list(
    row: RowSpec,
    query: QueryEntry,
    records: Mapping[RecordKey, RankingRecord],
) -> list[str | None]:
    """Return the ranked clause-ID list for ``row`` and ``query``.

    Args:
        row: Ablation row specification.
        query: Query being scored.
        records: Lookup table from :func:`index_rankings`.

    Returns:
        List of clause IDs (or ``None`` for front matter) in rank order.

    Raises:
        AblationError: If the selected record is missing or not a policy record.
    """
    record = select_policy_record(row, query, records)
    if not isinstance(record.lists, PolicyRankingLists):
        raise AblationError(
            f"expected policy lists for case={query.case_id} query={query.query_id}"
        )
    return list(getattr(record.lists, row.policy_list))


def row_case_list(
    row: RowSpec,
    query: QueryEntry,
    records: Mapping[RecordKey, RankingRecord],
) -> list[CaseListItem]:
    """Return the ranked ``(doc_id, page_start, page_end)`` list for ``row`` and ``query``.

    Args:
        row: Ablation row specification.
        query: Query being scored.
        records: Lookup table from :func:`index_rankings`.

    Returns:
        List of ``(doc_id, page_start, page_end)`` tuples in rank order.

    Raises:
        AblationError: If the selected record is missing or not a case record.
    """
    record = select_case_record(row, query, records)
    if not isinstance(record.lists, CaseRankingLists):
        raise AblationError(
            f"expected case lists for case={query.case_id} query={query.query_id}"
        )
    return list(getattr(record.lists, row.case_list))


def policy_query_latency_ms(row: RowSpec, record: RankingRecord) -> float | None:
    """Compute the simulated per-policy-query latency in milliseconds for ``row``.

    - Single-signal rows (``dense``, ``sparse``, ``bm25``): that signal's latency.
    - Non-rerank RRF rows: ``max(dense, sparse, bm25) + fusion``.
    - Rerank rows: ``max(dense, sparse, bm25) + fusion + rerank``, returning
      ``None`` unless ``record.rerank_cached is False``.

    Args:
        row: Ablation row specification.
        record: Policy ranking record for one query.

    Returns:
        Stage latency in milliseconds, or ``None`` if excluded (e.g. cached rerank)
        or missing required stage timings.
    """
    lat = record.latency_ms
    if row.policy_list in ("dense", "sparse", "bm25"):
        return lat.get(row.policy_list)

    if not all(stage in lat for stage in ("dense", "sparse", "bm25", "fusion")):
        return None
    rrf_ms = max(lat["dense"], lat["sparse"], lat["bm25"]) + lat["fusion"]
    if not row.is_reranked:
        return rrf_ms

    # Exclude cache hits and un-reranked fallbacks so rerank latency reflects real calls.
    if not record.reranked or record.rerank_cached is not False or "rerank" not in lat:
        return None
    return rrf_ms + lat["rerank"]


def summarize_latency(
    row: RowSpec,
    policy_records: Sequence[RankingRecord],
) -> dict[str, Any]:
    """Compute p50 and p95 latency across a row's policy queries.

    Args:
        row: Ablation row specification.
        policy_records: Selected policy records across all active queries for ``row``.

    Returns:
        Dict with ``p50_ms``, ``p95_ms``, ``n``, and optional ``note`` (set to
        ``"n/a (cached)"`` when a rerank row had zero non-cached calls).
    """
    values = [
        ms
        for record in policy_records
        if (ms := policy_query_latency_ms(row, record)) is not None
    ]
    if not values:
        note = CACHED_LATENCY_LABEL if row.is_reranked and policy_records else "n/a"
        return {"p50_ms": None, "p95_ms": None, "n": 0, "note": note}

    p50 = statistics.median(values)
    if len(values) == 1:
        p95 = values[0]
    else:
        cuts = statistics.quantiles(values, n=LATENCY_QUANTILES, method="inclusive")
        p95 = cuts[94]
    return {"p50_ms": p50, "p95_ms": p95, "n": len(values), "note": None}


def _mean_with_ci(values: Sequence[float]) -> dict[str, Any]:
    low, high = bootstrap_interval(values)
    return {
        "value": statistics.fmean(values) if values else 0.0,
        "n": len(values),
        "low": low,
        "high": high,
    }


def _comparison_verdict_label(comp: RunComparison) -> str:
    if comp.verdict == "B better":
        return "better"
    if comp.verdict == "A better":
        return "worse"
    return "no detectable difference"


def _comparison_to_dict(comp: RunComparison) -> dict[str, Any]:
    return {
        "metric": comp.metric,
        "n": comp.n,
        "mean_reference": comp.mean_a,
        "mean_row": comp.mean_b,
        "mean_diff": comp.mean_diff,
        "low": comp.low,
        "high": comp.high,
        "wins": comp.wins,
        "ties": comp.ties,
        "losses": comp.losses,
        "verdict": _comparison_verdict_label(comp),
        "raw_verdict": comp.verdict,
    }


def score_ablation_run(
    *,
    stem: str,
    config: AblationConfig,
    rankings: Sequence[RankingRecord],
    queries: Sequence[QueryEntry],
    cases_by_id: Mapping[str, CaseTuple],
    contents_by_id: Mapping[str, CaseContent],
) -> dict[str, Any]:
    """Score every ablation row offline for one query file.

    Args:
        stem: Query-file stem (e.g. ``"dev"`` or ``"dev.sol"``).
        config: Validated ``config.json`` metadata.
        rankings: Validated records from ``rankings.jsonl``.
        queries: Active (non-vetoed, dev-filtered) queries in **file order**.
        cases_by_id: Gold ``CaseTuple`` objects keyed by ``case_id``.
        contents_by_id: Gold ``CaseContent`` objects keyed by ``case_id``.

    Returns:
        Structured dictionary holding config, oracle/baseline figures, per-row
        aggregates, paired comparisons against ``rrf``, and per-case values.

    Raises:
        AblationError: If stored rankings do not match cases or queries.
    """
    indexed = index_rankings(rankings)
    queries_by_case: dict[str, list[QueryEntry]] = defaultdict(list)
    for query in queries:
        queries_by_case[query.case_id].append(query)

    case_ids = sorted({record.case_id for record in rankings})
    if len(case_ids) != config.n_cases:
        raise AblationError(
            f"{stem}: config n_cases={config.n_cases} does not match "
            f"{len(case_ids)} distinct case(s) in rankings"
        )
    if not case_ids:
        raise AblationError(f"{stem}: rankings contain no cases")

    unknown_cases = [
        cid
        for cid in case_ids
        if cid not in cases_by_id or cases_by_id[cid].split != "dev"
    ]
    if unknown_cases:
        raise AblationError(
            f"{stem}: unknown or non-dev case ID(s) in rankings: {', '.join(unknown_cases)}"
        )

    scored_cases = [cases_by_id[cid] for cid in case_ids]
    evidence_by_case: dict[str, set[tuple[str, int]]] = {}
    total_pages_by_case: dict[str, int] = {}
    for cid in case_ids:
        content = contents_by_id[cid]
        evidence_by_case[cid] = {(ref.doc_id, ref.page) for ref in content.evidence}
        total_pages_by_case[cid] = sum(len(doc.pages) for doc in content.documents)

    rows_data: dict[str, dict[str, Any]] = {}
    per_case_recall10: dict[str, dict[str, float]] = {}
    per_case_mrr: dict[str, dict[str, float]] = {}

    for row in ROW_SPECS:
        recall_ks = RERANKED_RECALL_K_VALUES if row.is_reranked else RECALL_K_VALUES
        row_cases: list[dict[str, Any]] = []
        row_policy_records: list[RankingRecord] = []

        for cid in case_ids:
            case = cases_by_id[cid]
            case_queries = queries_by_case.get(cid, [])
            if row.queries == "complaint":
                active = [q for q in case_queries if q.kind == "complaint"]
            else:
                active = list(case_queries)

            policy_lists: list[list[str]] = []
            case_lists: list[list[Any]] = []
            for query in active:
                row_policy_records.append(select_policy_record(row, query, indexed))
                p_items = row_policy_list(row, query, indexed)
                c_items = row_case_list(row, query, indexed)
                policy_lists.append(
                    clause_list([ChunkRef(clause_id=cid_val) for cid_val in p_items])
                )
                case_lists.append(
                    page_list(
                        [
                            ChunkRef(
                                doc_id=doc_id,
                                page_start=page_start,
                                page_end=page_end,
                            )
                            for doc_id, page_start, page_end in c_items
                        ]
                    )
                )

            pooled_clauses = round_robin(policy_lists)
            pooled_pages = round_robin(case_lists)

            recalls = {
                f"recall@{k}": recall_at_k(case.deciding_clauses, pooled_clauses, k)
                for k in recall_ks
            }
            mrr = reciprocal_rank(case.deciding_clauses, pooled_clauses)
            ev_recalls = {
                f"evidence_recall@{k}": evidence_recall_at_k(
                    evidence_by_case[cid], pooled_pages, k
                )
                for k in EVIDENCE_K_VALUES
            }
            row_cases.append(
                {
                    "case_id": cid,
                    "recall@5": recalls["recall@5"],
                    "recall@10": recalls["recall@10"],
                    "recall@50": recalls.get("recall@50"),
                    "mrr": mrr,
                    "evidence_recall@3": ev_recalls["evidence_recall@3"],
                    "evidence_recall@5": ev_recalls["evidence_recall@5"],
                }
            )

        per_case_recall10[row.name] = {
            entry["case_id"]: float(entry["recall@10"]) for entry in row_cases
        }
        per_case_mrr[row.name] = {
            entry["case_id"]: float(entry["mrr"]) for entry in row_cases
        }

        metrics: dict[str, Any] = {
            "recall@5": _mean_with_ci([float(c["recall@5"]) for c in row_cases]),
            "recall@10": _mean_with_ci([float(c["recall@10"]) for c in row_cases]),
            "recall@50": (
                None
                if row.is_reranked
                else _mean_with_ci([float(c["recall@50"]) for c in row_cases])
            ),
            "mrr": _mean_with_ci([float(c["mrr"]) for c in row_cases]),
            "evidence_recall@3": _mean_with_ci(
                [float(c["evidence_recall@3"]) for c in row_cases]
            ),
            "evidence_recall@5": _mean_with_ci(
                [float(c["evidence_recall@5"]) for c in row_cases]
            ),
        }

        rows_data[row.name] = {
            "row": row.name,
            "queries": row.queries,
            "policy_list": row.policy_list,
            "case_list": row.case_list,
            "use_boost": row.use_boost,
            "is_reranked": row.is_reranked,
            "metrics": metrics,
            "latency_ms": summarize_latency(row, row_policy_records),
            "vs_rrf": None,
            "cases": row_cases,
        }

    ref_r10 = per_case_recall10[REFERENCE_ROW]
    ref_mrr = per_case_mrr[REFERENCE_ROW]
    for row in ROW_SPECS:
        if row.name == REFERENCE_ROW:
            continue
        comp_r10 = compare_values(
            ref_r10,
            per_case_recall10[row.name],
            metric="recall@10",
        )
        comp_mrr = compare_values(
            ref_mrr,
            per_case_mrr[row.name],
            metric="mrr",
        )
        rows_data[row.name]["vs_rrf"] = {
            "recall@10": _comparison_to_dict(comp_r10),
            "mrr": _comparison_to_dict(comp_mrr),
        }

    page_counts = [total_pages_by_case[cid] for cid in case_ids]
    oracle = {f"recall@{k}": oracle_ceiling(scored_cases, k) for k in ORACLE_K_VALUES}
    random_evidence = {
        f"evidence_recall@{k}": random_evidence_baseline(page_counts, k)
        for k in EVIDENCE_K_VALUES
    }

    return {
        "stem": stem,
        "is_headline": stem == HEADLINE_STEM,
        "config": config.model_dump(mode="json"),
        "case_ids": case_ids,
        "oracle_ceiling": oracle,
        "random_evidence_baseline": random_evidence,
        "rows": [rows_data[row.name] for row in ROW_SPECS],
    }


def _fmt_score(metric: Mapping[str, Any] | None) -> str:
    if metric is None:
        return "—"
    return f"{float(metric['value']):.3f}"


def _fmt_score_with_ci(metric: Mapping[str, Any] | None) -> str:
    if metric is None:
        return "—"
    return (
        f"{float(metric['value']):.3f} "
        f"[{float(metric['low']):.3f}, {float(metric['high']):.3f}]"
    )


def _fmt_latency_pair(latency: Mapping[str, Any]) -> tuple[str, str]:
    p50 = latency.get("p50_ms")
    p95 = latency.get("p95_ms")
    if p50 is None or p95 is None:
        label = str(latency.get("note") or "n/a")
        return label, label
    return f"{float(p50):.1f}", f"{float(p95):.1f}"


def _fmt_delta(comp: Mapping[str, Any] | None) -> tuple[str, str, str]:
    if comp is None:
        return "reference", "—", "reference"
    delta = (
        f"{float(comp['mean_diff']):+.3f} "
        f"[{float(comp['low']):+.3f}, {float(comp['high']):+.3f}]"
    )
    wtl = f"{comp['wins']}/{comp['ties']}/{comp['losses']}"
    verdict = str(comp["verdict"])
    return delta, wtl, verdict


def render_markdown_report(report_data: Mapping[str, Any]) -> str:
    """Render the complete offline ablation report as deterministic Markdown.

    Args:
        report_data: Full report dictionary matching ``retrieval-ablation.json``.

    Returns:
        Markdown text with LF line endings and trailing newline.
    """
    runs: Sequence[Mapping[str, Any]] = report_data["runs"]
    total_rerank_calls = sum(int(run["config"]["rerank_real_calls"]) for run in runs)
    total_rerank_cost = sum(float(run["config"]["rerank_cost_usd"]) for run in runs)

    latency_notes = sorted({str(run["config"]["latency_measured"]) for run in runs})

    lines: list[str] = [
        "# Retrieval Ablation Report",
        "",
        "## Setup & Methodology",
        "",
        (
            "- **Pooling rule:** Per-query rankings are deduplicated to each clause's or "
            "page's best rank (front-matter chunks retain their rank slot as sentinels) "
            "and merged across a case's queries in file order via round-robin."
        ),
        (
            "- **Gold conditioning:** Policy retrieval is gold-conditioned on each case's "
            "`product` and `policy_period_start` from its gold tuple."
        ),
        (
            f"- **Primary metric & CI method:** Clause `recall@10` (secondary: `MRR`). "
            f"Single-row {int(round(CONFIDENCE * 100))}% CIs use "
            f"{BOOTSTRAP_RESAMPLES:,}-resample percentile bootstrap (`seed={BOOTSTRAP_SEED}`); "
            f"paired comparisons against `{REFERENCE_ROW}` use "
            f"{PAIRED_BOOTSTRAP_RESAMPLES:,}-resample paired percentile bootstrap "
            f"(`seed={BOOTSTRAP_SEED}`). A row is called `better` only when its "
            f"`recall@10` {int(round(CONFIDENCE * 100))}% CI strictly excludes 0."
        ),
        f"- **Latency:** {'; '.join(latency_notes)}.",
        (
            f"- **Rerank calls & cost:** {total_rerank_calls} real rerank call(s), "
            f"${total_rerank_cost:.4f} USD total across all query files."
        ),
        (
            "- **Evidence-recall caveat:** Evidence recall@3/5 is a sanity check shown "
            "beside its random-order baseline, not a selection criterion."
        ),
        "",
        "### Query files",
        "",
    ]

    for run in runs:
        cfg = run["config"]
        role = "headline" if run["is_headline"] else "sensitivity"
        vetoes: Sequence[str] = cfg["vetoed_ids_dropped"]
        veto_text = (
            f"{len(vetoes)} dropped ({', '.join(vetoes)})" if vetoes else "0 dropped"
        )
        sparse_part = (
            f", sparse `{cfg['sparse_model']}`" if cfg.get("sparse_model") else ""
        )
        lines.append(
            f"- **`{run['stem']}` ({role})**: `{cfg['query_file']}` "
            f"(sha256 `{cfg['query_file_sha256'][:12]}`, run date `{cfg['run_date_utc']}`): "
            f"{cfg['n_cases']} cases, {cfg['n_queries']} queries, vetoes {veto_text}; "
            f"index `{cfg['index_name']}`, dense `{cfg['dense_model']}`{sparse_part}, "
            f"rerank `{cfg['rerank_model']}` ({', '.join(cfg['rerank_providers'])}); "
            f"`RRF_K={cfg['rrf_k']}`, `candidates={cfg['candidates']}`, `top_k={cfg['top_k']}`, "
            f"`boost_weight={cfg['boost_weight']}`; "
            f"rerank {cfg['rerank_real_calls']} real call(s), ${float(cfg['rerank_cost_usd']):.4f}."
        )

    for run in runs:
        role = "Headline" if run["is_headline"] else "Sensitivity"
        lines += [
            "",
            f"## {role}: `{run['stem']}`",
            "",
            "| row | R@5 | R@10 | R@50 | MRR | EvR@3 | EvR@5 | p50 ms | p95 ms | Δ R@10 vs rrf [CI] | W/T/L | verdict |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row_entry in run["rows"]:
            m = row_entry["metrics"]
            p50_str, p95_str = _fmt_latency_pair(row_entry["latency_ms"])
            vs_rrf = row_entry["vs_rrf"]
            delta_str, wtl_str, verdict_str = _fmt_delta(
                vs_rrf["recall@10"] if vs_rrf is not None else None
            )
            lines.append(
                f"| `{row_entry['row']}` "
                f"| {_fmt_score(m['recall@5'])} "
                f"| {_fmt_score(m['recall@10'])} "
                f"| {_fmt_score(m['recall@50'])} "
                f"| {_fmt_score(m['mrr'])} "
                f"| {_fmt_score(m['evidence_recall@3'])} "
                f"| {_fmt_score(m['evidence_recall@5'])} "
                f"| {p50_str} "
                f"| {p95_str} "
                f"| {delta_str} "
                f"| {wtl_str} "
                f"| {verdict_str} |"
            )

        oracle = run["oracle_ceiling"]
        rand_ev = run["random_evidence_baseline"]
        lines.append(
            f"| `oracle` "
            f"| {float(oracle['recall@5']):.3f} "
            f"| {float(oracle['recall@10']):.3f} "
            f"| — | — | — | — | — | — | — | — | — |"
        )
        lines.append(
            f"| `random-evidence` "
            f"| — | — | — | — "
            f"| {float(rand_ev['evidence_recall@3']):.3f} "
            f"| {float(rand_ev['evidence_recall@5']):.3f} "
            f"| — | — | — | — | — |"
        )

        lines += [
            "",
            f"### Secondary comparison & 95% intervals (`{run['stem']}`)",
            "",
            "| row | R@10 [95% CI] | MRR [95% CI] | Δ MRR vs rrf [CI] | W/T/L | MRR verdict |",
            "|---|---|---|---|---|---|",
        ]
        for row_entry in run["rows"]:
            m = row_entry["metrics"]
            vs_rrf = row_entry["vs_rrf"]
            delta_str, wtl_str, verdict_str = _fmt_delta(
                vs_rrf["mrr"] if vs_rrf is not None else None
            )
            lines.append(
                f"| `{row_entry['row']}` "
                f"| {_fmt_score_with_ci(m['recall@10'])} "
                f"| {_fmt_score_with_ci(m['mrr'])} "
                f"| {delta_str} "
                f"| {wtl_str} "
                f"| {verdict_str} |"
            )

    return "\n".join(lines) + "\n"


def _discover_ablation_dirs(ablation_dir: Path) -> list[Path]:
    """Find subdirectories containing both ``rankings.jsonl`` and ``config.json``."""
    if not ablation_dir.exists():
        raise FileNotFoundError(f"ablation directory not found: {ablation_dir}")
    found = [
        child
        for child in ablation_dir.iterdir()
        if child.is_dir()
        and (child / RANKINGS_FILENAME).is_file()
        and (child / CONFIG_FILENAME).is_file()
    ]
    if not found:
        raise AblationError(
            f"no ablation runs (rankings.jsonl + config.json) found under {ablation_dir}"
        )
    # Headline query file ("dev") always comes first, then remaining stems alphabetically.
    found.sort(key=lambda p: (p.name != HEADLINE_STEM, p.name))
    return found


def generate_report(
    *,
    out_dir: Path = DEFAULT_REPORTS_DIR,
    ablation_dir: Path = DEFAULT_ABLATION_DIR,
    cases_loader: Callable[[], list[CaseTuple]] | None = None,
    content_loader: Callable[[str], CaseContent] | None = None,
) -> tuple[Path, Path]:
    """Score all stored ablation runs offline and write JSON + Markdown reports.

    Produces byte-identical output on re-run: never emits current timestamps and
    serialises JSON with sorted keys and LF line endings.

    Args:
        out_dir: Directory where ``retrieval-ablation.json`` and
            ``retrieval-ablation.md`` are written.
        ablation_dir: Directory containing per-query-file ablation subdirectories.
        cases_loader: Optional loader returning all ``CaseTuple`` objects.
        content_loader: Optional loader returning ``CaseContent`` for a case ID.

    Returns:
        Tuple ``(json_path, md_path)`` of the written report files.

    Raises:
        AblationError: If stored runs are missing, corrupt, or inconsistent with
            their query files.
        FileNotFoundError: If required input files are missing.
        ValueError: If JSON or Pydantic validation fails.
    """
    run_dirs = _discover_ablation_dirs(ablation_dir)
    active_cases_loader = cases_loader if cases_loader is not None else load_cases
    active_content_loader = (
        content_loader if content_loader is not None else load_content
    )
    cases_by_id = {case.case_id: case for case in active_cases_loader()}
    dev_case_ids = {cid for cid, case in cases_by_id.items() if case.split == "dev"}
    contents_cache: dict[str, CaseContent] = {}

    runs_payload: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        stem = run_dir.name
        config = load_config(run_dir / CONFIG_FILENAME)
        rankings = load_rankings(run_dir / RANKINGS_FILENAME)

        query_path = Path(config.query_file)
        if not query_path.exists():
            raise FileNotFoundError(
                f"{stem}: query file recorded in config.json not found: {query_path}"
            )
        actual_sha = sha256_file(query_path)
        if actual_sha != config.query_file_sha256:
            raise AblationError(
                f"{stem}: query file {query_path} changed since retrieval "
                f"({actual_sha[:12]} != {config.query_file_sha256[:12]})"
            )

        raw_queries = load_queries(query_path)
        veto_set = set(config.vetoed_ids_dropped)
        ranking_case_ids = {record.case_id for record in rankings}
        active_queries = [
            query
            for query in raw_queries
            if query.case_id in dev_case_ids
            and query.case_id in ranking_case_ids
            and query.query_id not in veto_set
        ]
        if len(active_queries) != config.n_queries:
            raise AblationError(
                f"{stem}: config n_queries={config.n_queries} does not match "
                f"{len(active_queries)} active queries from {query_path}"
            )

        for cid in sorted(ranking_case_ids):
            if cid not in contents_cache:
                contents_cache[cid] = active_content_loader(cid)

        runs_payload.append(
            score_ablation_run(
                stem=stem,
                config=config,
                rankings=rankings,
                queries=active_queries,
                cases_by_id=cases_by_id,
                contents_by_id=contents_cache,
            )
        )

    report_data: dict[str, Any] = {
        "methodology": {
            "pooling_rule": (
                "Per-query rankings are deduplicated to each clause's or page's best "
                "rank (front-matter chunks retain their rank slot as sentinels) and "
                "merged across a case's queries in file order via round-robin."
            ),
            "gold_conditioned": True,
            "primary_metric": "recall@10",
            "secondary_metric": "mrr",
            "reference_row": REFERENCE_ROW,
            "confidence": CONFIDENCE,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "paired_bootstrap_resamples": PAIRED_BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "evidence_recall_caveat": (
                "Evidence recall@3/5 is a sanity check shown beside its random-order "
                "baseline, not a selection criterion."
            ),
        },
        "runs": runs_payload,
    }

    json_text = (
        json.dumps(report_data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
    md_text = render_markdown_report(report_data)

    json_path = out_dir / REPORT_JSON_FILENAME
    md_path = out_dir / REPORT_MD_FILENAME
    _atomic_write_text(json_path, json_text)
    _atomic_write_text(md_path, md_text)
    return json_path, md_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.ablation",
        description="Run retrieval ablations and generate offline comparison reports.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    retrieve_parser = subparsers.add_parser(
        "retrieve",
        help="Run retrieval queries once and store raw per-query rankings.",
    )
    retrieve_parser.add_argument(
        "--queries",
        required=True,
        type=Path,
        help="Frozen query JSONL file (e.g. evals/queries/dev.jsonl).",
    )
    retrieve_parser.add_argument(
        "--index",
        default=None,
        help="Pinecone index name override (default: PROVISO_PINECONE_INDEX).",
    )
    retrieve_parser.add_argument(
        "--cases",
        default=None,
        help="Comma-separated dev case IDs for smoke runs (e.g. C001,C002).",
    )
    retrieve_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline against a fake index and fake reranker (requires --out).",
    )
    retrieve_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output base directory (required with --dry-run; "
            f"default: {DEFAULT_ABLATION_DIR.as_posix()})."
        ),
    )

    report_parser = subparsers.add_parser(
        "report",
        help="Score stored rankings offline and write JSON + Markdown reports.",
    )
    report_parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help=f"Output directory for report files (default: {DEFAULT_REPORTS_DIR.as_posix()}).",
    )
    report_parser.add_argument(
        "--ablation-dir",
        type=Path,
        default=DEFAULT_ABLATION_DIR,
        help=(
            "Directory containing per-query-file ablation subdirectories "
            f"(default: {DEFAULT_ABLATION_DIR.as_posix()})."
        ),
    )

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and execute the selected subcommand."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "retrieve":
            cases_filter = (
                [c.strip() for c in args.cases.split(",") if c.strip()]
                if args.cases is not None
                else None
            )
            target_dir = retrieve(
                queries_path=args.queries,
                index_name=args.index,
                cases_filter=cases_filter,
                dry_run=args.dry_run,
                out_dir=args.out,
            )
            print(f"wrote rankings and config to {target_dir.as_posix()}")
        elif args.command == "report":
            json_path, md_path = generate_report(
                out_dir=args.out,
                ablation_dir=args.ablation_dir,
            )
            print(f"wrote {json_path.as_posix()} and {md_path.as_posix()}")
    except (AblationError, FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
