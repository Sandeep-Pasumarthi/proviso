"""Independent property tests for evals.ablation (offline, no network).

Verifies hand-computed scoring, row-to-list wiring, input guards, paired
comparisons, latency aggregation, reproducibility, and privacy guarantees
using minimal self-contained fixtures in ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import json
import re
import socket
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest

import evals.ablation as ablation
import proviso_core.config as config_mod
import proviso_core.rerank as rerank_mod
import proviso_core.vectorstore as vectorstore_mod
from evals.content import Block, CaseContent, Document, EvidenceRef, Page
from evals.design import CaseTuple, Documents, KeyFacts
from proviso_core.config import Settings
from proviso_core.rerank import RerankCandidate, RerankResult

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = REPO_ROOT / "data" / "policies"

_ROWS_BY_NAME = {spec.name: spec for spec in ablation.ROW_SPECS}
_DEFAULT_LATENCY: dict[str, float] = {
    "dense": 20.0,
    "sparse": 35.0,
    "bm25": 15.0,
    "fusion": 1.0,
    "rerank": 60.0,
    "total": 96.0,
}


# ---------------------------------------------------------------------------
# Self-contained minimal fixture builders
# ---------------------------------------------------------------------------


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump_jsonl(path: Path, items: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(item, separators=(",", ":")) + "\n" for item in items)
    path.write_bytes(body.encode("utf-8"))


def _build_case(
    case_id: str,
    *,
    deciding_clauses: list[str],
    split: str = "dev",
    product: str = "health",
) -> CaseTuple:
    return CaseTuple(
        case_id=case_id,
        split=split,  # type: ignore[arg-type]
        product=product,  # type: ignore[arg-type]
        version="v2",
        complaint_type="denial",
        difficulty="easy",
        expected_decision="Uphold",
        tags=[],
        deciding_clauses=deciding_clauses,
        sop_rules=["sop-complaints:v1:1.1"],
        pattern_source="designed",
        additional_payment=5_000,
        key_facts=KeyFacts(
            first_policy_inception=date(2023, 1, 1),
            policy_period_start=date(2025, 1, 15),
            event_date=date(2025, 4, 10),
            earlier_decision_date=date(2025, 4, 25),
            complaint_date=date(2025, 5, 5),
            sum_insured=300_000,
            claimed=25_000,
            paid=0,
        ),
        documents=Documents(present=["complaint_letter", "policy_schedule"]),
        scenario="Synthetic scenario text padded to meet minimum length requirement.",
        rationale=(
            "Synthetic rationale referencing deciding clauses to meet minimum length."
        ),
        trap="Synthetic test trap",
    )


def _build_content(
    case_id: str,
    *,
    evidence_pages: Sequence[tuple[str, int]] | None = None,
    doc_pages: Sequence[tuple[str, int]] | None = None,
) -> CaseContent:
    page_obj = Page(blocks=[Block(kind="paragraph", text="Fixture page.")])
    specs = (
        list(doc_pages)
        if doc_pages is not None
        else [(f"{case_id}-D01", 2), (f"{case_id}-D02", 2)]
    )
    docs = [
        Document(
            doc_id=doc_id,
            type="complaint_letter" if idx == 0 else "policy_schedule",
            role="evidence",
            title=f"Doc {idx + 1}",
            issued_on=date(2025, 5, 1),
            issuer="Fixture",
            pages=[page_obj] * count,
        )
        for idx, (doc_id, count) in enumerate(specs)
    ]
    ev_pairs = (
        list(evidence_pages) if evidence_pages is not None else [(f"{case_id}-D01", 1)]
    )
    evidence = [
        EvidenceRef(doc_id=doc_id, page=page, fact=f"Fact on {doc_id} p{page}")
        for doc_id, page in ev_pairs
    ]
    return CaseContent(
        case_id=case_id,
        identifiers={"policy_no": f"PGI/HLT/2025/{case_id}"},
        documents=docs,
        evidence=evidence,
    )


def _policy_row(
    case_id: str,
    query_id: str,
    *,
    kind: str = "issue",
    boost: bool = False,
    identifiers: Sequence[str] | None = None,
    dense: Sequence[str | None] | None = None,
    sparse: Sequence[str | None] | None = None,
    bm25: Sequence[str | None] | None = None,
    fused: Sequence[str | None] | None = None,
    reranked: Sequence[str | None] | None = None,
    is_reranked: bool = True,
    rerank_cached: bool | None = False,
    latency_ms: dict[str, float] | None = None,
) -> dict[str, Any]:
    default_list: list[str | None] = ["health:v2:9.9"]
    return {
        "case_id": case_id,
        "query_id": query_id,
        "kind": kind,
        "target": "policy",
        "boost": boost,
        "identifiers": list(identifiers) if identifiers is not None else [],
        "lists": {
            "dense": list(default_list if dense is None else dense),
            "sparse": list(default_list if sparse is None else sparse),
            "bm25": list(default_list if bm25 is None else bm25),
            "fused": list(default_list if fused is None else fused),
            "reranked": list(default_list if reranked is None else reranked),
        },
        "reranked": is_reranked,
        "rerank_cached": rerank_cached,
        "rerank_cost_usd": 0.0 if rerank_cached is False else None,
        "latency_ms": dict(_DEFAULT_LATENCY if latency_ms is None else latency_ms),
    }


def _case_row(
    case_id: str,
    query_id: str,
    *,
    kind: str = "issue",
    boost: bool = False,
    dense: list[list[Any]] | None = None,
    sparse: list[list[Any]] | None = None,
    bm25: list[list[Any]] | None = None,
    fused: list[list[Any]] | None = None,
    reranked: list[list[Any]] | None = None,
) -> dict[str, Any]:
    default_list: list[list[Any]] = [[f"{case_id}-D01", 1, 1]]
    return {
        "case_id": case_id,
        "query_id": query_id,
        "kind": kind,
        "target": "case",
        "boost": boost,
        "identifiers": [],
        "lists": {
            "dense": list(default_list if dense is None else dense),
            "sparse": list(default_list if sparse is None else sparse),
            "bm25": list(default_list if bm25 is None else bm25),
            "fused": list(default_list if fused is None else fused),
            "reranked": list(default_list if reranked is None else reranked),
        },
        "reranked": True,
        "rerank_cached": False,
        "rerank_cost_usd": 0.0,
        "latency_ms": dict(_DEFAULT_LATENCY),
    }


def _write_ablation_fixture(
    tmp_path: Path,
    *,
    stem: str = "dev",
    queries: Sequence[dict[str, Any]],
    rankings: Sequence[dict[str, Any]],
    vetoed_ids_dropped: Sequence[str] = (),
    n_cases: int | None = None,
    n_queries: int | None = None,
    run_date_utc: str = "2026-12-04",
) -> tuple[Path, Path]:
    """Write query JSONL, rankings.jsonl and config.json under ``tmp_path``."""
    query_path = tmp_path / f"{stem}.jsonl"
    _dump_jsonl(query_path, queries)

    ablation_dir = tmp_path / "ablation"
    run_dir = ablation_dir / stem
    _dump_jsonl(run_dir / ablation.RANKINGS_FILENAME, rankings)

    distinct_cases = {r["case_id"] for r in rankings}
    active_query_count = (
        n_queries
        if n_queries is not None
        else sum(1 for q in queries if q["query_id"] not in set(vetoed_ids_dropped))
    )
    cfg: dict[str, Any] = {
        "query_file": query_path.as_posix(),
        "query_file_sha256": _sha256_bytes(query_path),
        "vetoed_ids_dropped": list(vetoed_ids_dropped),
        "n_queries": active_query_count,
        "n_cases": len(distinct_cases) if n_cases is None else n_cases,
        "index_name": "fixture-index",
        "dense_model": "llama-text-embed-v2",
        "sparse_model": "pinecone-sparse-english-v0",
        "rerank_model": "cohere/rerank-4-fast",
        "rerank_providers": ["azure"],
        "rrf_k": 60,
        "candidates": 40,
        "top_k": 8,
        "boost_weight": 2.0,
        "split_digests": {
            "dev_digest": "d" * 64,
            "test_digest": "t" * 64,
            "references_digest": "r" * 64,
        },
        "run_date_utc": run_date_utc,
        "rerank_real_calls": len(rankings),
        "rerank_cost_usd": 0.0,
        "latency_measured": ablation.LATENCY_MEASURED_NOTE,
    }
    (run_dir / ablation.CONFIG_FILENAME).write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return ablation_dir, query_path


def _run_report(
    ablation_dir: Path,
    out_dir: Path,
    cases: Sequence[CaseTuple],
    contents: dict[str, CaseContent],
) -> tuple[dict[str, Any], str]:
    json_path, md_path = ablation.generate_report(
        out_dir=out_dir,
        ablation_dir=ablation_dir,
        cases_loader=lambda: list(cases),
        content_loader=lambda cid: contents[cid],
    )
    return json.loads(json_path.read_text(encoding="utf-8")), md_path.read_text(
        encoding="utf-8"
    )


def _row_map(
    report_json: dict[str, Any], run_idx: int = 0
) -> dict[str, dict[str, Any]]:
    return {r["row"]: r for r in report_json["runs"][run_idx]["rows"]}


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("unexpected network or external client call")

    monkeypatch.setattr(ablation, "get_client", _deny)
    monkeypatch.setattr(ablation, "Reranker", _deny)
    monkeypatch.setattr(vectorstore_mod, "get_client", _deny)
    monkeypatch.setattr(rerank_mod, "Reranker", _deny)
    monkeypatch.setattr(httpx2, "Client", _deny)
    monkeypatch.setattr(socket, "create_connection", _deny)


# ---------------------------------------------------------------------------
# A. Scoring correctness (bullets 1-4)
# ---------------------------------------------------------------------------


def test_hand_computed_rrf_pooling_with_front_matter(tmp_path: Path) -> None:
    """Bullet 1: round-robin preserves front-matter slot; recall@5=1.0, MRR=0.5."""
    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")
    queries = [
        {"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "first"},
        {"case_id": "C001", "query_id": "C001-q2", "kind": "issue", "text": "second"},
    ]
    rankings = [
        _policy_row(
            "C001",
            "C001-q1",
            fused=[None, "health:v2:9.1", "health:v2:4.1.ii"],
        ),
        _case_row("C001", "C001-q1"),
        _policy_row("C001", "C001-q2", fused=["health:v2:4.1"]),
        _case_row("C001", "C001-q2"),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, _ = _run_report(
        ablation_dir, tmp_path / "rep", [case], {"C001": content}
    )

    rrf_case = _row_map(report_json)["rrf"]["cases"][0]
    assert rrf_case["case_id"] == "C001"
    assert rrf_case["recall@5"] == pytest.approx(1.0)
    assert rrf_case["mrr"] == pytest.approx(0.5)


def test_child_clause_id_covers_parent_rule(tmp_path: Path) -> None:
    """Bullet 2: retrieved child health:v2:4.1.ii covers gold health:v2:4.1."""
    case_hit = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    case_miss = _build_case("C002", deciding_clauses=["health:v2:4.1"])
    contents = {"C001": _build_content("C001"), "C002": _build_content("C002")}
    queries = [
        {"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "q1"},
        {"case_id": "C002", "query_id": "C002-q1", "kind": "issue", "text": "q2"},
    ]
    rankings = [
        _policy_row("C001", "C001-q1", fused=["health:v2:9.1", "health:v2:4.1.ii"]),
        _case_row("C001", "C001-q1"),
        # Prefix without dot boundary ("4.10") must NOT match "4.1".
        _policy_row("C002", "C002-q1", fused=["health:v2:4.10"]),
        _case_row("C002", "C002-q1"),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, _ = _run_report(
        ablation_dir, tmp_path / "rep", [case_hit, case_miss], contents
    )

    by_case = {c["case_id"]: c for c in _row_map(report_json)["rrf"]["cases"]}
    assert by_case["C001"]["recall@5"] == pytest.approx(1.0)
    assert by_case["C001"]["mrr"] == pytest.approx(0.5)
    assert by_case["C002"]["recall@5"] == pytest.approx(0.0)
    assert by_case["C002"]["mrr"] == pytest.approx(0.0)


def test_swapping_query_file_order_changes_pooled_mrr(tmp_path: Path) -> None:
    """Bullet 3: swapping q1 and q2 in the query file updates pooled rank and MRR."""
    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")
    q1 = {"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "first"}
    q2 = {"case_id": "C001", "query_id": "C001-q2", "kind": "issue", "text": "second"}
    rankings = [
        _policy_row(
            "C001",
            "C001-q1",
            fused=[None, "health:v2:9.1", "health:v2:4.1.ii"],
        ),
        _case_row("C001", "C001-q1"),
        _policy_row("C001", "C001-q2", fused=["health:v2:4.1"]),
        _case_row("C001", "C001-q2"),
    ]

    dir_a, _ = _write_ablation_fixture(
        tmp_path / "order_12", queries=[q1, q2], rankings=rankings
    )
    dir_b, _ = _write_ablation_fixture(
        tmp_path / "order_21", queries=[q2, q1], rankings=rankings
    )
    rep_a, _ = _run_report(dir_a, tmp_path / "rep_a", [case], {"C001": content})
    rep_b, _ = _run_report(dir_b, tmp_path / "rep_b", [case], {"C001": content})

    # [q1, q2] -> [FM, 4.1, ...] -> MRR = 0.5; [q2, q1] -> [4.1, FM, ...] -> MRR = 1.0.
    assert _row_map(rep_a)["rrf"]["cases"][0]["mrr"] == pytest.approx(0.5)
    assert _row_map(rep_b)["rrf"]["cases"][0]["mrr"] == pytest.approx(1.0)


def test_evidence_page_range_expansion(tmp_path: Path) -> None:
    """Bullet 4: [["C001-D01", 1, 2]] expands to pages 1 and 2 -> EvR@3 = 1.0."""
    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content_hit = _build_content(
        "C001",
        evidence_pages=[("C001-D01", 2)],
        doc_pages=[("C001-D01", 3), ("C001-D02", 1)],
    )
    content_miss = _build_content(
        "C001",
        evidence_pages=[("C001-D01", 3)],
        doc_pages=[("C001-D01", 3), ("C001-D02", 1)],
    )
    queries = [{"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "q"}]
    rankings = [
        _policy_row("C001", "C001-q1", fused=["health:v2:4.1"]),
        _case_row("C001", "C001-q1", fused=[["C001-D01", 1, 2]]),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )

    rep_hit, _ = _run_report(
        ablation_dir, tmp_path / "rep_hit", [case], {"C001": content_hit}
    )
    rep_miss, _ = _run_report(
        ablation_dir, tmp_path / "rep_miss", [case], {"C001": content_miss}
    )

    assert _row_map(rep_hit)["rrf"]["cases"][0]["evidence_recall@3"] == pytest.approx(
        1.0
    )
    assert _row_map(rep_miss)["rrf"]["cases"][0]["evidence_recall@3"] == pytest.approx(
        0.0
    )


# ---------------------------------------------------------------------------
# B. Rows (bullets 5-8)
# ---------------------------------------------------------------------------


def test_every_row_reads_expected_policy_and_case_lists(tmp_path: Path) -> None:
    """Bullet 5: every row reads the exact list (dense/sparse/bm25/fused/reranked)."""
    gold = "health:v2:4.1"
    case = _build_case("C001", deciding_clauses=[gold])
    # Each case list hits a different page, only D01 p1 is gold -> distinct evidence scores
    # or check policy MRR = 1/rank across all 5 lists + boosted variants.
    content = _build_content(
        "C001",
        evidence_pages=[("C001-D01", 1)],
        doc_pages=[("C001-D01", 5), ("C001-D02", 1)],
    )
    queries = [
        {
            "case_id": "C001",
            "query_id": "C001-c",
            "kind": "complaint",
            "text": "Clause 4.1 complaint",
        },
        {
            "case_id": "C001",
            "query_id": "C001-q1",
            "kind": "issue",
            "text": "Clause 4.1 issue",
        },
    ]

    def _at_rank(rank: int) -> list[str | None]:
        items: list[str | None] = [f"health:v2:miss.{i}" for i in range(1, rank)]
        items.append(gold)
        return items

    # Case lists put gold page ("C001-D01", 1) either inside top-3 or outside top-3
    # (at rank 4) to verify case_list selection per row independently of policy_list.
    hit_ev = [["C001-D01", 1, 1]]
    miss_ev = [["C001-D01", 2, 2], ["C001-D01", 3, 3], ["C001-D01", 4, 4]]

    rankings = [
        # Complaint query: distinct rank in fused (rank 3) and reranked (rank 4).
        _policy_row(
            "C001",
            "C001-c",
            kind="complaint",
            boost=False,
            dense=_at_rank(1),
            sparse=_at_rank(2),
            bm25=_at_rank(3),
            fused=_at_rank(4),
            reranked=_at_rank(5),
        ),
        _policy_row(
            "C001",
            "C001-c",
            kind="complaint",
            boost=True,
            fused=_at_rank(6),
            reranked=_at_rank(7),
        ),
        _case_row(
            "C001",
            "C001-c",
            kind="complaint",
            dense=hit_ev,
            sparse=miss_ev,
            bm25=hit_ev,
            fused=miss_ev,
            reranked=hit_ev,
        ),
        # Issue query: always misses so complaint query's rank dominates with round-robin
        # (complaint is first in file order -> rank r of complaint lands at 2*r - 1).
        _policy_row(
            "C001",
            "C001-q1",
            kind="issue",
            boost=False,
            dense=["health:v2:x1"] * 8,
            sparse=["health:v2:x2"] * 8,
            bm25=["health:v2:x3"] * 8,
            fused=["health:v2:x4"] * 8,
            reranked=["health:v2:x5"] * 8,
        ),
        _policy_row(
            "C001",
            "C001-q1",
            kind="issue",
            boost=True,
            fused=["health:v2:xb1"] * 8,
            reranked=["health:v2:xb2"] * 8,
        ),
        _case_row(
            "C001",
            "C001-q1",
            kind="issue",
            dense=miss_ev,
            sparse=miss_ev,
            bm25=miss_ev,
            fused=miss_ev,
            reranked=miss_ev,
        ),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, _ = _run_report(
        ablation_dir, tmp_path / "rep", [case], {"C001": content}
    )
    rows = _row_map(report_json)

    # With 2 queries (complaint first, issue second of length >= 7):
    # complaint rank r -> pooled rank 2*r - 1 -> MRR = 1 / (2*r - 1).
    # Note: issue lists repeat the same ID, which dedupes to length 1! So rank 1 of
    # issue takes slot 2, then complaint's rank 2..r occupy slots 3..r+1!
    # Therefore: rank 1 -> slot 1 (MRR 1.0); rank r >= 2 -> slot r + 1 (MRR 1/(r+1)).
    expected_mrr = {
        "dense": 1.0,  # complaint rank 1 -> pooled slot 1
        "sparse": 1.0 / 3.0,  # complaint rank 2 -> pooled slot 3
        "bm25": 1.0 / 4.0,  # complaint rank 3 -> pooled slot 4
        "rrf": 1.0 / 5.0,  # complaint rank 4 -> pooled slot 5
        "rrf-rerank": 1.0 / 6.0,  # complaint rank 5 -> pooled slot 6
        "rrf-boost": 1.0 / 7.0,  # complaint boosted rank 6 -> pooled slot 7
        "rrf-boost-rerank": 1.0 / 8.0,  # complaint boosted rank 7 -> pooled slot 8
        "complaint-rrf": 1.0 / 4.0,  # complaint-only: rank 4 -> slot 4
        "complaint-rrf-rerank": 1.0 / 5.0,  # complaint-only: rank 5 -> slot 5
    }
    expected_ev3 = {
        "dense": 1.0,
        "sparse": 0.0,
        "bm25": 1.0,
        "rrf": 0.0,
        "rrf-rerank": 1.0,
        "rrf-boost": 0.0,
        "rrf-boost-rerank": 1.0,
        "complaint-rrf": 0.0,
        "complaint-rrf-rerank": 1.0,
    }
    assert set(rows) == set(expected_mrr)
    for name, want_mrr in expected_mrr.items():
        case_metrics = rows[name]["cases"][0]
        assert case_metrics["mrr"] == pytest.approx(want_mrr), name
        assert case_metrics["evidence_recall@3"] == pytest.approx(expected_ev3[name]), (
            name
        )


def test_rrf_boost_policy_fallback_and_plain_case_list(tmp_path: Path) -> None:
    """Bullet 6: rrf-boost uses boost=True policy when present, plain otherwise; case is always plain."""
    c1 = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    c2 = _build_case("C002", deciding_clauses=["health:v2:6.1"])
    contents = {
        "C001": _build_content(
            "C001",
            evidence_pages=[("C001-D01", 1)],
            doc_pages=[("C001-D01", 2), ("C001-D02", 1)],
        ),
        "C002": _build_content(
            "C002",
            evidence_pages=[("C002-D01", 1)],
            doc_pages=[("C002-D01", 2), ("C002-D02", 1)],
        ),
    }
    queries = [
        {
            "case_id": "C001",
            "query_id": "C001-q1",
            "kind": "issue",
            "text": "Clause 4.1",
        },
        {
            "case_id": "C002",
            "query_id": "C002-q1",
            "kind": "issue",
            "text": "plain query",
        },
    ]
    rankings = [
        # C001 has a boost=True policy record that finds gold, while plain misses.
        _policy_row("C001", "C001-q1", boost=False, fused=["health:v2:9.1"]),
        _policy_row(
            "C001",
            "C001-q1",
            boost=True,
            identifiers=["Clause 4.1"],
            fused=["health:v2:4.1"],
        ),
        # Plain case record finds gold page 1; a bogus boost=True case record misses.
        _case_row("C001", "C001-q1", boost=False, fused=[["C001-D01", 1, 1]]),
        _case_row("C001", "C001-q1", boost=True, fused=[["C001-D01", 2, 2]]),
        # C002 has NO boost=True record -> rrf-boost must fall back to plain policy record.
        _policy_row("C002", "C002-q1", boost=False, fused=["health:v2:6.1"]),
        _case_row("C002", "C002-q1", boost=False, fused=[["C002-D01", 1, 1]]),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, _ = _run_report(ablation_dir, tmp_path / "rep", [c1, c2], contents)
    rows = _row_map(report_json)

    rrf_cases = {c["case_id"]: c for c in rows["rrf"]["cases"]}
    boost_cases = {c["case_id"]: c for c in rows["rrf-boost"]["cases"]}

    # C001: boost=True policy used (1.0 vs plain 0.0); plain case list still used (1.0).
    assert rrf_cases["C001"]["recall@10"] == pytest.approx(0.0)
    assert boost_cases["C001"]["recall@10"] == pytest.approx(1.0)
    assert boost_cases["C001"]["evidence_recall@3"] == pytest.approx(1.0)
    # C002: falls back to plain policy record (1.0).
    assert boost_cases["C002"]["recall@10"] == pytest.approx(1.0)


def test_complaint_rows_filter_kind_and_score_zero_without_complaint_query(
    tmp_path: Path,
) -> None:
    """Bullet 7: complaint-* uses only kind=='complaint'; case without one scores 0, no crash."""
    c1 = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    c2 = _build_case("C002", deciding_clauses=["health:v2:6.1"])
    contents = {"C001": _build_content("C001"), "C002": _build_content("C002")}
    queries = [
        # C001 has both issue (hits) and complaint (misses).
        {"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "issue"},
        {"case_id": "C001", "query_id": "C001-c", "kind": "complaint", "text": "comp"},
        # C002 has NO complaint query at all.
        {"case_id": "C002", "query_id": "C002-q1", "kind": "issue", "text": "issue2"},
    ]
    rankings = [
        _policy_row(
            "C001",
            "C001-q1",
            kind="issue",
            fused=["health:v2:4.1"],
            reranked=["health:v2:4.1"],
        ),
        _case_row("C001", "C001-q1", kind="issue"),
        _policy_row(
            "C001",
            "C001-c",
            kind="complaint",
            fused=["health:v2:miss"],
            reranked=["health:v2:miss"],
        ),
        _case_row(
            "C001",
            "C001-c",
            kind="complaint",
            fused=[["C001-D02", 2, 2]],
            reranked=[["C001-D02", 2, 2]],
        ),
        _policy_row(
            "C002",
            "C002-q1",
            kind="issue",
            fused=["health:v2:6.1"],
            reranked=["health:v2:6.1"],
        ),
        _case_row("C002", "C002-q1", kind="issue"),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, _ = _run_report(ablation_dir, tmp_path / "rep", [c1, c2], contents)
    rows = _row_map(report_json)

    assert rows["rrf"]["metrics"]["recall@10"]["value"] == pytest.approx(1.0)
    for comp_row in ("complaint-rrf", "complaint-rrf-rerank"):
        per_case = {c["case_id"]: c for c in rows[comp_row]["cases"]}
        assert per_case["C001"]["recall@10"] == pytest.approx(0.0)
        assert per_case["C001"]["mrr"] == pytest.approx(0.0)
        assert per_case["C002"]["recall@10"] == pytest.approx(0.0)
        assert per_case["C002"]["mrr"] == pytest.approx(0.0)
        assert per_case["C002"]["evidence_recall@3"] == pytest.approx(0.0)


def test_rerank_rows_omit_recall50_and_non_rerank_rows_include_it(
    tmp_path: Path,
) -> None:
    """Bullet 8: rerank rows have no recall@50; non-rerank rows report it."""
    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")
    queries = [
        {"case_id": "C001", "query_id": "C001-c", "kind": "complaint", "text": "comp"}
    ]
    rankings = [
        _policy_row(
            "C001",
            "C001-c",
            kind="complaint",
            fused=["health:v2:4.1"],
            reranked=["health:v2:4.1"],
        ),
        _case_row("C001", "C001-c", kind="complaint"),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, md_text = _run_report(
        ablation_dir, tmp_path / "rep", [case], {"C001": content}
    )

    rerank_names = {"rrf-rerank", "rrf-boost-rerank", "complaint-rrf-rerank"}
    for row in report_json["runs"][0]["rows"]:
        name = row["row"]
        if name in rerank_names:
            assert row["metrics"]["recall@50"] is None
            assert row["cases"][0]["recall@50"] is None
            assert re.search(rf"\| `{re.escape(name)}` \|[^|]+\|[^|]+\| — \|", md_text)
        else:
            assert row["metrics"]["recall@50"] is not None
            assert isinstance(row["cases"][0]["recall@50"], float)
            assert re.search(
                rf"\| `{re.escape(name)}` \|[^|]+\|[^|]+\| \d+\.\d{{3}} \|", md_text
            )


# ---------------------------------------------------------------------------
# C. Inputs and guards (bullets 9-12)
# ---------------------------------------------------------------------------


def test_vetoed_ids_dropped_only_for_their_own_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bullet 9: C013-q2 vetoed in dev.jsonl stays in dev.sol.jsonl unless vetoed there too."""
    _forbid_network(monkeypatch)
    case = _build_case("C013", deciding_clauses=["health:v2:4.1"])
    rows = [
        {"case_id": "C013", "query_id": "C013-q1", "kind": "issue", "text": "alpha"},
        {"case_id": "C013", "query_id": "C013-q2", "kind": "issue", "text": "beta"},
    ]
    dev_q = tmp_path / "dev.jsonl"
    sol_q = tmp_path / "dev.sol.jsonl"
    _dump_jsonl(dev_q, rows)
    _dump_jsonl(sol_q, rows)

    vetoes_dev_only = tmp_path / "vetoes_dev_only.json"
    vetoes_dev_only.write_text(
        json.dumps(
            {"vetoed": [{"query_id": "C013-q2", "file": "dev.jsonl", "rule": 3}]}
        ),
        encoding="utf-8",
    )
    vetoes_both = tmp_path / "vetoes_both.json"
    vetoes_both.write_text(
        json.dumps(
            {
                "vetoed": [
                    {"query_id": "C013-q2", "file": "dev.jsonl", "rule": 3},
                    {"query_id": "C013-q2", "file": "dev.sol.jsonl", "rule": 3},
                ]
            }
        ),
        encoding="utf-8",
    )

    fake_settings = Settings.model_validate({"policies_dir": POLICIES_DIR})
    common: dict[str, Any] = {
        "dry_run": True,
        "settings": fake_settings,
        "cases_loader": lambda: [case],
        "lock_checker": lambda: [],
        "split_checker": lambda: {
            "dev_digest": "d",
            "test_digest": "t",
            "references_digest": "r",
        },
        "run_date": date(2026, 12, 4),
    }

    dev_dir = ablation.retrieve(
        queries_path=dev_q,
        out_dir=tmp_path / "out1",
        vetoes_path=vetoes_dev_only,
        **common,
    )
    sol_dir = ablation.retrieve(
        queries_path=sol_q,
        out_dir=tmp_path / "out1",
        vetoes_path=vetoes_dev_only,
        **common,
    )
    sol_both_dir = ablation.retrieve(
        queries_path=sol_q,
        out_dir=tmp_path / "out2",
        vetoes_path=vetoes_both,
        **common,
    )

    def _query_ids(run_dir: Path) -> set[str]:
        return {
            json.loads(line)["query_id"]
            for line in (run_dir / ablation.RANKINGS_FILENAME)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        }

    assert _query_ids(dev_dir) == {"C013-q1"}
    assert _query_ids(sol_dir) == {"C013-q1", "C013-q2"}
    assert _query_ids(sol_both_dir) == {"C013-q1"}


def test_non_dev_cases_in_query_file_are_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bullet 10: queries for non-dev cases are dropped during retrieve and report."""
    _forbid_network(monkeypatch)
    dev_case = _build_case("C001", split="dev", deciding_clauses=["health:v2:4.1"])
    test_case = _build_case("C003", split="test", deciding_clauses=["health:v2:4.1"])

    queries_path = tmp_path / "dev.jsonl"
    _dump_jsonl(
        queries_path,
        [
            {
                "case_id": "C001",
                "query_id": "C001-q1",
                "kind": "issue",
                "text": "dev q",
            },
            {
                "case_id": "C003",
                "query_id": "C003-q1",
                "kind": "issue",
                "text": "test q",
            },
        ],
    )
    vetoes_path = tmp_path / "vetoes.json"
    vetoes_path.write_text('{"vetoed": []}', encoding="utf-8")

    out_dir = tmp_path / "ablation"
    target = ablation.retrieve(
        queries_path=queries_path,
        dry_run=True,
        out_dir=out_dir,
        vetoes_path=vetoes_path,
        settings=Settings.model_validate({"policies_dir": POLICIES_DIR}),
        cases_loader=lambda: [dev_case, test_case],
        lock_checker=lambda: [],
        split_checker=lambda: {
            "dev_digest": "d",
            "test_digest": "t",
            "references_digest": "r",
        },
        run_date=date(2026, 12, 4),
    )

    lines = [
        json.loads(line)
        for line in (target / ablation.RANKINGS_FILENAME)
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert {r["case_id"] for r in lines} == {"C001"}
    cfg = json.loads((target / ablation.CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert cfg["n_cases"] == 1
    assert cfg["n_queries"] == 1

    report_json, _ = _run_report(
        out_dir,
        tmp_path / "rep",
        [dev_case, test_case],
        {"C001": _build_content("C001"), "C003": _build_content("C003")},
    )
    assert report_json["runs"][0]["case_ids"] == ["C001"]


def test_report_fails_clearly_on_missing_ranking_line(tmp_path: Path) -> None:
    """Bullet 11a: report raises AblationError when a policy or case ranking line is missing."""
    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")
    queries = [
        {"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "q1"},
        {"case_id": "C001", "query_id": "C001-q2", "kind": "issue", "text": "q2"},
    ]

    # Missing policy line for C001-q2.
    missing_policy = [
        _policy_row("C001", "C001-q1"),
        _case_row("C001", "C001-q1"),
        _case_row("C001", "C001-q2"),
    ]
    dir_p, _ = _write_ablation_fixture(
        tmp_path / "miss_p", queries=queries, rankings=missing_policy
    )
    with pytest.raises(ablation.AblationError, match="missing policy ranking"):
        _run_report(dir_p, tmp_path / "rep_p", [case], {"C001": content})

    # Missing case line for C001-q2.
    missing_case = [
        _policy_row("C001", "C001-q1"),
        _case_row("C001", "C001-q1"),
        _policy_row("C001", "C001-q2"),
    ]
    dir_c, _ = _write_ablation_fixture(
        tmp_path / "miss_c", queries=queries, rankings=missing_case
    )
    with pytest.raises(ablation.AblationError, match="missing case ranking"):
        _run_report(dir_c, tmp_path / "rep_c", [case], {"C001": content})


def test_report_fails_clearly_on_config_n_cases_mismatch(tmp_path: Path) -> None:
    """Bullet 11b: report raises AblationError when config.n_cases mismatches rankings."""
    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")
    queries = [
        {"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "q1"}
    ]
    rankings = [_policy_row("C001", "C001-q1"), _case_row("C001", "C001-q1")]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings, n_cases=2
    )
    with pytest.raises(ablation.AblationError, match="n_cases=2"):
        _run_report(ablation_dir, tmp_path / "rep", [case], {"C001": content})


def test_retrieve_refuses_to_run_when_query_lock_is_broken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bullet 12: monkeypatching verify_lock to report a problem blocks retrieve."""
    _forbid_network(monkeypatch)
    monkeypatch.setattr(ablation, "verify_lock", lambda: ["dev.jsonl: sha256 mismatch"])
    queries_path = tmp_path / "dev.jsonl"
    _dump_jsonl(
        queries_path,
        [{"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "q"}],
    )
    out_dir = tmp_path / "out"

    with pytest.raises(ablation.AblationError, match="query lock verification failed"):
        ablation.retrieve(
            queries_path=queries_path,
            dry_run=True,
            out_dir=out_dir,
            settings=Settings.model_validate({"policies_dir": POLICIES_DIR}),
        )
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# D. Paired comparison and verdict (bullets 13-15)
# ---------------------------------------------------------------------------


def test_identical_rows_give_zero_delta_all_ties_no_detectable_difference(
    tmp_path: Path,
) -> None:
    """Bullet 13: identical per-case values -> delta=0, all ties, no detectable difference."""
    cases = [
        _build_case(f"C00{i}", deciding_clauses=["health:v2:4.1", "health:v2:9.3"])
        for i in range(1, 6)
    ]
    contents = {c.case_id: _build_content(c.case_id) for c in cases}
    queries = [
        {
            "case_id": c.case_id,
            "query_id": f"{c.case_id}-q1",
            "kind": "issue",
            "text": "q",
        }
        for c in cases
    ]
    rankings: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        # Mix of 0.5 and 1.0 across cases, identical between dense and fused.
        same_list: list[str | None] = (
            ["health:v2:4.1", "health:v2:9.3"] if idx % 2 == 0 else ["health:v2:4.1"]
        )
        rankings.append(
            _policy_row(
                c.case_id,
                f"{c.case_id}-q1",
                dense=same_list,
                fused=same_list,
            )
        )
        rankings.append(_case_row(c.case_id, f"{c.case_id}-q1"))

    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, _ = _run_report(ablation_dir, tmp_path / "rep", cases, contents)
    comp = _row_map(report_json)["dense"]["vs_rrf"]["recall@10"]

    assert comp["mean_diff"] == pytest.approx(0.0)
    assert comp["low"] == pytest.approx(0.0)
    assert comp["high"] == pytest.approx(0.0)
    assert comp["wins"] == 0
    assert comp["ties"] == 5
    assert comp["losses"] == 0
    assert comp["verdict"] == "no detectable difference"


def test_row_better_by_half_on_every_case_excludes_zero_and_is_better(
    tmp_path: Path,
) -> None:
    """Bullet 14: +0.5 on every case -> CI excludes 0, verdict is better than rrf."""
    cases = [
        _build_case(f"C00{i}", deciding_clauses=["health:v2:4.1", "health:v2:9.3"])
        for i in range(1, 6)
    ]
    contents = {c.case_id: _build_content(c.case_id) for c in cases}
    queries = [
        {
            "case_id": c.case_id,
            "query_id": f"{c.case_id}-q1",
            "kind": "issue",
            "text": "q",
        }
        for c in cases
    ]
    rankings: list[dict[str, Any]] = []
    for c in cases:
        rankings.append(
            _policy_row(
                c.case_id,
                f"{c.case_id}-q1",
                fused=["health:v2:4.1"],  # recall@10 = 0.5
                reranked=["health:v2:4.1", "health:v2:9.3"],  # recall@10 = 1.0
            )
        )
        rankings.append(_case_row(c.case_id, f"{c.case_id}-q1"))

    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, md_text = _run_report(ablation_dir, tmp_path / "rep", cases, contents)
    comp = _row_map(report_json)["rrf-rerank"]["vs_rrf"]["recall@10"]

    assert comp["mean_diff"] == pytest.approx(0.5)
    assert comp["low"] > 0.0
    assert comp["high"] >= comp["low"]
    assert comp["wins"] == 5
    assert comp["ties"] == 0
    assert comp["losses"] == 0
    assert comp["verdict"] == "better"
    assert comp["raw_verdict"] == "B better"
    assert re.search(r"\| `rrf-rerank` \|.*\| better \|", md_text)


def test_paired_comparison_is_per_case_b_minus_a_on_same_case_set(
    tmp_path: Path,
) -> None:
    """Bullet 15: comparison is paired per case on the same case set (B - A, A = rrf)."""
    cases = [
        _build_case(f"C00{i}", deciding_clauses=["health:v2:4.1", "health:v2:9.3"])
        for i in range(1, 5)
    ]
    contents = {c.case_id: _build_content(c.case_id) for c in cases}
    queries = [
        {
            "case_id": c.case_id,
            "query_id": f"{c.case_id}-q1",
            "kind": "issue",
            "text": "q",
        }
        for c in cases
    ]
    # A (rrf) alternates 0.0 and 0.5; B (rrf-rerank) is ALWAYS A + 0.5 (0.5 and 1.0).
    # Because diffs are paired per case, every B - A == +0.5 -> zero bootstrap spread
    # (low == high == 0.5). Unpaired or mis-paired diffs would have non-zero spread.
    # Meanwhile dense is 0.0 everywhere -> B - A is negative (-0.25) with 2 losses.
    rankings: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        if idx % 2 == 0:
            fused: list[str | None] = ["health:v2:miss"]  # 0.0
            reranked: list[str | None] = ["health:v2:4.1"]  # 0.5
        else:
            fused = ["health:v2:4.1"]  # 0.5
            reranked = ["health:v2:4.1", "health:v2:9.3"]  # 1.0
        rankings.append(
            _policy_row(
                c.case_id,
                f"{c.case_id}-q1",
                dense=["health:v2:miss"],
                fused=fused,
                reranked=reranked,
            )
        )
        rankings.append(_case_row(c.case_id, f"{c.case_id}-q1"))

    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, _ = _run_report(ablation_dir, tmp_path / "rep", cases, contents)
    rows = _row_map(report_json)

    assert rows["rrf"]["vs_rrf"] is None

    rr = rows["rrf-rerank"]["vs_rrf"]["recall@10"]
    assert rr["n"] == 4
    assert rr["mean_reference"] == pytest.approx(0.25)
    assert rr["mean_row"] == pytest.approx(0.75)
    assert rr["mean_diff"] == pytest.approx(0.5)
    assert rr["low"] == pytest.approx(0.5)
    assert rr["high"] == pytest.approx(0.5)
    assert (rr["wins"], rr["ties"], rr["losses"]) == (4, 0, 0)
    assert rr["verdict"] == "better"

    # Negative sign check (B < A -> negative mean_diff, losses > 0).
    dense = rows["dense"]["vs_rrf"]["recall@10"]
    assert dense["n"] == 4
    assert dense["mean_diff"] == pytest.approx(-0.25)
    assert (dense["wins"], dense["ties"], dense["losses"]) == (0, 2, 2)

    # Complaint row still compared on the exact same 4 cases (even with 0 complaint queries).
    comp_rrf = rows["complaint-rrf"]["vs_rrf"]["recall@10"]
    assert comp_rrf["n"] == 4


# ---------------------------------------------------------------------------
# E. Latency (bullets 16-18)
# ---------------------------------------------------------------------------


def test_stage_latency_formulas_per_row(tmp_path: Path) -> None:
    """Bullet 16: single-signal=that signal; rrf=max(3)+fusion; rerank adds rerank ms."""
    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")
    queries = [
        {"case_id": "C001", "query_id": "C001-c", "kind": "complaint", "text": "comp"}
    ]
    lat = {
        "dense": 12.0,
        "sparse": 37.5,
        "bm25": 24.0,
        "fusion": 1.5,
        "rerank": 45.0,
        "total": 84.0,
    }
    rankings = [
        _policy_row("C001", "C001-c", kind="complaint", latency_ms=lat),
        _case_row("C001", "C001-c", kind="complaint"),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, _ = _run_report(
        ablation_dir, tmp_path / "rep", [case], {"C001": content}
    )
    rows = _row_map(report_json)

    assert rows["dense"]["latency_ms"]["p50_ms"] == pytest.approx(12.0)
    assert rows["sparse"]["latency_ms"]["p50_ms"] == pytest.approx(37.5)
    assert rows["bm25"]["latency_ms"]["p50_ms"] == pytest.approx(24.0)
    # max(12.0, 37.5, 24.0) + 1.5 = 39.0
    assert rows["rrf"]["latency_ms"]["p50_ms"] == pytest.approx(39.0)
    assert rows["rrf-boost"]["latency_ms"]["p50_ms"] == pytest.approx(39.0)
    assert rows["complaint-rrf"]["latency_ms"]["p50_ms"] == pytest.approx(39.0)
    # 39.0 + 45.0 = 84.0
    assert rows["rrf-rerank"]["latency_ms"]["p50_ms"] == pytest.approx(84.0)
    assert rows["rrf-boost-rerank"]["latency_ms"]["p50_ms"] == pytest.approx(84.0)
    assert rows["complaint-rrf-rerank"]["latency_ms"]["p50_ms"] == pytest.approx(84.0)


def test_cached_and_error_fallback_reranks_excluded_and_all_excluded_note(
    tmp_path: Path,
) -> None:
    """Bullet 17a: cached and error-fallback reranks are excluded; all -> 'n/a (cached)'."""
    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")

    # Part 1: partial exclusion (1 real call, 1 cached, 1 RerankError fallback).
    queries_mix = [
        {"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "q1"},
        {"case_id": "C001", "query_id": "C001-q2", "kind": "issue", "text": "q2"},
        {"case_id": "C001", "query_id": "C001-q3", "kind": "issue", "text": "q3"},
    ]
    mix_rankings = [
        _policy_row(
            "C001",
            "C001-q1",
            is_reranked=True,
            rerank_cached=False,
            latency_ms={
                "dense": 10.0,
                "sparse": 20.0,
                "bm25": 15.0,
                "fusion": 1.0,
                "rerank": 50.0,
            },
        ),
        _case_row("C001", "C001-q1"),
        _policy_row(
            "C001",
            "C001-q2",
            is_reranked=True,
            rerank_cached=True,
            latency_ms={
                "dense": 10.0,
                "sparse": 20.0,
                "bm25": 15.0,
                "fusion": 1.0,
                "rerank": 0.2,
            },
        ),
        _case_row("C001", "C001-q2"),
        _policy_row(
            "C001",
            "C001-q3",
            is_reranked=False,
            rerank_cached=None,
            latency_ms={
                "dense": 10.0,
                "sparse": 20.0,
                "bm25": 15.0,
                "fusion": 1.0,
                "rerank": 999.0,
            },
        ),
        _case_row("C001", "C001-q3"),
    ]
    dir_mix, _ = _write_ablation_fixture(
        tmp_path / "mix", queries=queries_mix, rankings=mix_rankings
    )
    rep_mix, _ = _run_report(dir_mix, tmp_path / "rep_mix", [case], {"C001": content})
    mix_lat = _row_map(rep_mix)["rrf-rerank"]["latency_ms"]
    assert mix_lat["n"] == 1
    assert mix_lat["p50_ms"] == pytest.approx(71.0)
    assert mix_lat["p95_ms"] == pytest.approx(71.0)
    assert mix_lat["note"] is None

    # Part 2: all excluded -> "n/a (cached)".
    queries_all = [
        {"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "q1"},
        {"case_id": "C001", "query_id": "C001-q2", "kind": "issue", "text": "q2"},
    ]
    all_excluded_rankings = [
        _policy_row(
            "C001",
            "C001-q1",
            is_reranked=True,
            rerank_cached=True,
            latency_ms={
                "dense": 10.0,
                "sparse": 20.0,
                "bm25": 15.0,
                "fusion": 1.0,
                "rerank": 0.5,
            },
        ),
        _case_row("C001", "C001-q1"),
        _policy_row(
            "C001",
            "C001-q2",
            is_reranked=False,
            rerank_cached=None,
            latency_ms={
                "dense": 10.0,
                "sparse": 20.0,
                "bm25": 15.0,
                "fusion": 1.0,
                "rerank": 99.0,
            },
        ),
        _case_row("C001", "C001-q2"),
    ]
    dir_all, _ = _write_ablation_fixture(
        tmp_path / "all_excluded", queries=queries_all, rankings=all_excluded_rankings
    )
    report_json, md_text = _run_report(
        dir_all, tmp_path / "rep_all", [case], {"C001": content}
    )

    rerank_lat = _row_map(report_json)["rrf-rerank"]["latency_ms"]
    assert rerank_lat == {
        "p50_ms": None,
        "p95_ms": None,
        "n": 0,
        "note": "n/a (cached)",
    }
    assert re.search(
        r"\| `rrf-rerank` \|.*\| n/a \(cached\) \| n/a \(cached\) \|", md_text
    )


def test_fallback_with_reranked_false_and_non_cached_flag_is_excluded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bullet 17b: fallback (reranked=False) must be excluded even when rerank_cached=False.

    Reproduces the real path in proviso_core.retrieval._run_hybrid where a
    non-cached reranker returns empty/unusable results: retrieve writes
    reranked=False, rerank_cached=False, and latency_ms['rerank'], and
    policy_query_latency_ms fails to exclude it.
    """
    _forbid_network(monkeypatch)

    class _EmptyReranker:
        def rerank(
            self,
            query: str,
            candidates: Sequence[RerankCandidate],
            *,
            top_n: int,
        ) -> RerankResult:
            del query, candidates, top_n
            return RerankResult(ranked=[], cached=False, cost_usd=0.0, search_units=1)

    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    queries_path = tmp_path / "dev.jsonl"
    _dump_jsonl(
        queries_path,
        [{"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "q1"}],
    )
    vetoes_path = tmp_path / "vetoes.json"
    vetoes_path.write_text('{"vetoed": []}', encoding="utf-8")

    ablation_dir = tmp_path / "ablation"
    target = ablation.retrieve(
        queries_path=queries_path,
        dry_run=True,
        out_dir=ablation_dir,
        vetoes_path=vetoes_path,
        reranker=_EmptyReranker(),
        settings=Settings.model_validate({"policies_dir": POLICIES_DIR}),
        cases_loader=lambda: [case],
        lock_checker=lambda: [],
        split_checker=lambda: {
            "dev_digest": "d",
            "test_digest": "t",
            "references_digest": "r",
        },
        run_date=date(2026, 12, 4),
    )

    records = ablation.load_rankings(target / ablation.RANKINGS_FILENAME)
    policy_recs = [r for r in records if r.target == "policy"]
    assert len(policy_recs) == 1
    assert policy_recs[0].reranked is False
    assert policy_recs[0].rerank_cached is False
    assert "rerank" in policy_recs[0].latency_ms

    # Expected per Bullet 17: fallbacks (reranked: false) are excluded -> None & n/a (cached).
    assert (
        ablation.policy_query_latency_ms(_ROWS_BY_NAME["rrf-rerank"], policy_recs[0])
        is None
    )
    summary = ablation.summarize_latency(_ROWS_BY_NAME["rrf-rerank"], policy_recs)
    assert summary == {
        "p50_ms": None,
        "p95_ms": None,
        "n": 0,
        "note": "n/a (cached)",
    }


def test_p50_and_p95_hand_checked_on_five_values(tmp_path: Path) -> None:
    """Bullet 18: p50=30.0, p95=88.0 on [40, 10, 100, 20, 30] (inclusive quantiles)."""
    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")
    # Unsorted dense latencies: sorted = [10, 20, 30, 40, 100].
    # p50 = 30.0; inclusive p95 index = 0.95 * (5 - 1) = 3.8 -> 40 + 0.8 * (100 - 40) = 88.0.
    dense_values = [40.0, 10.0, 100.0, 20.0, 30.0]
    queries = [
        {"case_id": "C001", "query_id": f"C001-q{i}", "kind": "issue", "text": f"q{i}"}
        for i in range(1, 6)
    ]
    rankings: list[dict[str, Any]] = []
    for idx, val in enumerate(dense_values, start=1):
        rankings.append(
            _policy_row(
                "C001",
                f"C001-q{idx}",
                latency_ms={
                    "dense": val,
                    "sparse": 5.0,
                    "bm25": 5.0,
                    "fusion": 1.0,
                    "rerank": 10.0,
                },
            )
        )
        rankings.append(_case_row("C001", f"C001-q{idx}"))

    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )
    report_json, _ = _run_report(
        ablation_dir, tmp_path / "rep", [case], {"C001": content}
    )
    dense_lat = _row_map(report_json)["dense"]["latency_ms"]

    assert dense_lat["n"] == 5
    assert dense_lat["p50_ms"] == pytest.approx(30.0)
    assert dense_lat["p95_ms"] == pytest.approx(88.0)


# ---------------------------------------------------------------------------
# F. Reproducibility and privacy (bullets 19-21)
# ---------------------------------------------------------------------------


def test_report_twice_is_byte_identical_with_no_wall_clock_timestamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bullet 19: running report twice writes byte-identical .md and .json with no timestamps."""

    class _ForbiddenDatetime:
        @classmethod
        def now(cls, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("report must not read wall-clock time")

    monkeypatch.setattr(ablation, "datetime", _ForbiddenDatetime)

    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")
    queries = [
        {"case_id": "C001", "query_id": "C001-c", "kind": "complaint", "text": "comp"}
    ]
    rankings = [
        _policy_row("C001", "C001-c", kind="complaint", fused=["health:v2:4.1"]),
        _case_row("C001", "C001-c", kind="complaint"),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )

    json_1, md_1 = ablation.generate_report(
        out_dir=tmp_path / "out_1",
        ablation_dir=ablation_dir,
        cases_loader=lambda: [case],
        content_loader=lambda _cid: content,
    )
    json_2, md_2 = ablation.generate_report(
        out_dir=tmp_path / "out_2",
        ablation_dir=ablation_dir,
        cases_loader=lambda: [case],
        content_loader=lambda _cid: content,
    )

    json_bytes = json_1.read_bytes()
    md_bytes = md_1.read_bytes()
    assert json_bytes == json_2.read_bytes()
    assert md_bytes == md_2.read_bytes()

    for text in (json_bytes.decode("utf-8"), md_bytes.decode("utf-8")):
        assert "scored_at" not in text
        assert not re.search(r"\b\d{2}:\d{2}:\d{2}\b", text)


def test_report_makes_no_network_calls_and_reads_no_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bullet 20: report succeeds when get_settings, Settings, and all network clients raise."""
    _forbid_network(monkeypatch)

    def _deny_settings(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("report must not read settings or .env")

    monkeypatch.setattr(ablation, "get_settings", _deny_settings)
    monkeypatch.setattr(config_mod, "get_settings", _deny_settings)
    monkeypatch.setattr(ablation, "Settings", _deny_settings)
    monkeypatch.setattr(config_mod, "Settings", _deny_settings)

    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    content = _build_content("C001")
    queries = [
        {"case_id": "C001", "query_id": "C001-q1", "kind": "issue", "text": "q1"}
    ]
    rankings = [
        _policy_row("C001", "C001-q1", fused=["health:v2:4.1"]),
        _case_row("C001", "C001-q1"),
    ]
    ablation_dir, _ = _write_ablation_fixture(
        tmp_path, queries=queries, rankings=rankings
    )

    report_json, md_text = _run_report(
        ablation_dir, tmp_path / "rep", [case], {"C001": content}
    )
    assert len(report_json["runs"]) == 1
    assert "# Retrieval Ablation Report" in md_text


def test_retrieve_dry_run_writes_no_query_text_and_no_chunk_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bullet 21: retrieve --dry-run output files contain neither query text nor chunk text."""
    _forbid_network(monkeypatch)

    def _deny_get_settings(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("dry-run retrieve must not call get_settings")

    monkeypatch.setattr(ablation, "get_settings", _deny_get_settings)

    plain_query_text = "Confidential claimant surgery narrative CANARY_QUERY_7741"
    id_query_text = "Clause 4.1 waiting period dispute CANARY_ID_QUERY_8852"
    queries_path = tmp_path / "dev.jsonl"
    _dump_jsonl(
        queries_path,
        [
            {
                "case_id": "C001",
                "query_id": "C001-q1",
                "kind": "issue",
                "text": plain_query_text,
            },
            {
                "case_id": "C001",
                "query_id": "C001-q2",
                "kind": "issue",
                "text": id_query_text,
            },
        ],
    )
    vetoes_path = tmp_path / "vetoes.json"
    vetoes_path.write_text('{"vetoed": []}', encoding="utf-8")

    case = _build_case("C001", deciding_clauses=["health:v2:4.1"])
    target_dir = ablation.retrieve(
        queries_path=queries_path,
        dry_run=True,
        out_dir=tmp_path / "ablation",
        vetoes_path=vetoes_path,
        cases_loader=lambda: [case],
        lock_checker=lambda: [],
        split_checker=lambda: {
            "dev_digest": "d",
            "test_digest": "t",
            "references_digest": "r",
        },
        run_date=date(2026, 12, 4),
    )

    written_files = sorted(p for p in target_dir.rglob("*") if p.is_file())
    assert {p.name for p in written_files} == {
        ablation.RANKINGS_FILENAME,
        ablation.CONFIG_FILENAME,
    }
    forbidden_strings = (
        plain_query_text,
        "CANARY_QUERY_7741",
        id_query_text,
        "CANARY_ID_QUERY_8852",
        "dry-run synthetic policy chunk",
        "dry-run synthetic case chunk",
    )
    for file_path in written_files:
        text = file_path.read_text(encoding="utf-8")
        for needle in forbidden_strings:
            assert needle not in text, f"found {needle!r} in {file_path.name}"
