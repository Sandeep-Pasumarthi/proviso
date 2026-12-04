"""Offline tests for evals.ablation (no network, no API keys)."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest

import evals.ablation as ablation
import proviso_core.rerank as rerank_mod
import proviso_core.vectorstore as vectorstore_mod
from evals.ablation import (
    CACHED_LATENCY_LABEL,
    CONFIG_FILENAME,
    LATENCY_MEASURED_NOTE,
    RANKINGS_FILENAME,
    ROW_SPECS,
    AblationConfig,
    AblationError,
    CaseRankingLists,
    CaseRankingRecord,
    PolicyRankingLists,
    PolicyRankingRecord,
    QueryEntry,
    RankingRecord,
    filter_queries,
    generate_report,
    index_rankings,
    main,
    policy_query_latency_ms,
    render_markdown_report,
    retrieve,
    row_case_list,
    row_policy_list,
    score_ablation_run,
    summarize_latency,
)
from evals.content import Block, CaseContent, Document, EvidenceRef, Page
from evals.design import CaseTuple, Documents, KeyFacts
from evals.queries.generate import sha256_file
from proviso_core.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = REPO_ROOT / "data" / "policies"

_ROWS_BY_NAME = {row.name: row for row in ROW_SPECS}


def _make_case(
    case_id: str,
    *,
    split: str = "dev",
    product: str = "health",
    policy_period_start: date = date(2025, 2, 1),
    deciding_clauses: list[str] | None = None,
) -> CaseTuple:
    """Build a minimal valid CaseTuple for unit tests."""
    return CaseTuple(
        case_id=case_id,
        split=split,  # type: ignore[arg-type]
        product=product,  # type: ignore[arg-type]
        version="v2",
        complaint_type="denial",
        difficulty="easy",
        expected_decision="Uphold",
        tags=[],
        deciding_clauses=deciding_clauses or ["health:v2:4.1", "health:v2:9.3"],
        sop_rules=["sop-complaints:v1:1.1"],
        pattern_source="designed",
        additional_payment=10_000,
        key_facts=KeyFacts(
            first_policy_inception=date(2023, 2, 1),
            policy_period_start=policy_period_start,
            event_date=date(2025, 6, 1),
            earlier_decision_date=date(2025, 6, 15),
            complaint_date=date(2025, 7, 1),
            sum_insured=500_000,
            claimed=50_000,
            paid=0,
        ),
        documents=Documents(present=["complaint_letter", "policy_schedule"]),
        scenario="A" * 50,
        rationale="Applies health:v2:4.1 and related wording clauses cleanly "
        + "B" * 20,
        trap="Synthetic test trap",
    )


def _make_content(case_id: str) -> CaseContent:
    """Build a minimal valid CaseContent with 3 pages and 2 evidence refs."""
    page = Page(blocks=[Block(kind="paragraph", text="Synthetic page text.")])
    return CaseContent(
        case_id=case_id,
        identifiers={"policy_no": f"PGI/HLT/2025/{case_id}"},
        documents=[
            Document(
                doc_id=f"{case_id}-D01",
                type="complaint_letter",
                role="evidence",
                title="Complaint letter",
                issued_on=date(2025, 7, 1),
                issuer="Customer",
                pages=[page],
            ),
            Document(
                doc_id=f"{case_id}-D02",
                type="policy_schedule",
                role="evidence",
                title="Policy schedule",
                issued_on=date(2025, 2, 1),
                issuer="Proviso",
                pages=[page, page],
            ),
        ],
        evidence=[
            EvidenceRef(doc_id=f"{case_id}-D01", page=1, fact="Complaint fact one"),
            EvidenceRef(doc_id=f"{case_id}-D02", page=2, fact="Schedule fact two"),
        ],
    )


def _policy_record(
    case_id: str,
    query_id: str,
    *,
    kind: str = "issue",
    boost: bool = False,
    dense: list[str | None] | None = None,
    sparse: list[str | None] | None = None,
    bm25: list[str | None] | None = None,
    fused: list[str | None] | None = None,
    reranked: list[str | None] | None = None,
    rerank_cached: bool | None = False,
    latency_ms: dict[str, float] | None = None,
) -> PolicyRankingRecord:
    return PolicyRankingRecord(
        case_id=case_id,
        query_id=query_id,
        kind=kind,  # type: ignore[arg-type]
        target="policy",
        boost=boost,
        identifiers=["Clause 4.1"] if boost else [],
        lists=PolicyRankingLists(
            dense=dense if dense is not None else ["health:v2:d1"],
            sparse=sparse if sparse is not None else ["health:v2:s1"],
            bm25=bm25 if bm25 is not None else ["health:v2:b1"],
            fused=fused if fused is not None else ["health:v2:f1"],
            reranked=reranked if reranked is not None else ["health:v2:r1"],
        ),
        reranked=True,
        rerank_cached=rerank_cached,
        rerank_cost_usd=0.0022 if rerank_cached is False else None,
        latency_ms=latency_ms
        if latency_ms is not None
        else {
            "dense": 40.0,
            "sparse": 50.0,
            "bm25": 30.0,
            "fusion": 1.0,
            "rerank": 100.0,
            "total": 151.0,
        },
    )


def _case_record(
    case_id: str,
    query_id: str,
    *,
    kind: str = "issue",
    dense: list[tuple[str | None, int | None, int | None]] | None = None,
    sparse: list[tuple[str | None, int | None, int | None]] | None = None,
    bm25: list[tuple[str | None, int | None, int | None]] | None = None,
    fused: list[tuple[str | None, int | None, int | None]] | None = None,
    reranked: list[tuple[str | None, int | None, int | None]] | None = None,
) -> CaseRankingRecord:
    return CaseRankingRecord(
        case_id=case_id,
        query_id=query_id,
        kind=kind,  # type: ignore[arg-type]
        target="case",
        boost=False,
        identifiers=[],
        lists=CaseRankingLists(
            dense=dense if dense is not None else [(f"{case_id}-D01", 1, 1)],
            sparse=sparse if sparse is not None else [(f"{case_id}-D02", 1, 1)],
            bm25=bm25 if bm25 is not None else [(f"{case_id}-D02", 2, 2)],
            fused=fused if fused is not None else [(f"{case_id}-D01", 1, 1)],
            reranked=reranked if reranked is not None else [(f"{case_id}-D02", 2, 2)],
        ),
        reranked=True,
        rerank_cached=False,
        rerank_cost_usd=0.0022,
        latency_ms={
            "dense": 30.0,
            "sparse": 35.0,
            "bm25": 25.0,
            "fusion": 1.0,
            "rerank": 90.0,
            "total": 126.0,
        },
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    path.write_bytes(text.encode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Row -> list mapping (including boost fallback)
# ---------------------------------------------------------------------------


def test_row_to_list_mapping_and_boost_fallback() -> None:
    q_with_boost = QueryEntry(
        case_id="C001",
        query_id="C001-q1",
        kind="issue",
        text="Clause 4.1 hospitalisation minimum 24 hours",
        generator="test",
    )
    q_no_boost = QueryEntry(
        case_id="C001",
        query_id="C001-q2",
        kind="issue",
        text="day care treatment coverage",
        generator="test",
    )
    q_complaint = QueryEntry(
        case_id="C001",
        query_id="C001-c",
        kind="complaint",
        text="complaint letter text",
        generator="code:complaint-letter",
    )

    records: list[RankingRecord] = [
        _policy_record(
            "C001",
            "C001-q1",
            boost=False,
            dense=["p-dense"],
            sparse=["p-sparse"],
            bm25=["p-bm25"],
            fused=["p-fused"],
            reranked=["p-reranked"],
        ),
        _policy_record(
            "C001",
            "C001-q1",
            boost=True,
            fused=["p-boost-fused"],
            reranked=["p-boost-reranked"],
        ),
        _case_record(
            "C001",
            "C001-q1",
            dense=[("C001-D01", 1, 1)],
            sparse=[("C001-D01", 2, 2)],
            bm25=[("C001-D02", 1, 1)],
            fused=[("C001-D02", 1, 2)],
            reranked=[("C001-D02", 2, 2)],
        ),
        # No boost=True record exists for q2 -> must fall back to boost=False.
        _policy_record(
            "C001",
            "C001-q2",
            boost=False,
            fused=["q2-plain-fused"],
            reranked=["q2-plain-reranked"],
        ),
        _case_record("C001", "C001-q2"),
        _policy_record(
            "C001",
            "C001-c",
            kind="complaint",
            boost=False,
            fused=["c-fused"],
            reranked=["c-reranked"],
        ),
        _case_record(
            "C001",
            "C001-c",
            kind="complaint",
            fused=[("C001-D01", 1, 1)],
            reranked=[("C001-D02", 2, 2)],
        ),
    ]
    indexed = index_rankings(records)

    expected_q1 = {
        "dense": (["p-dense"], [("C001-D01", 1, 1)]),
        "sparse": (["p-sparse"], [("C001-D01", 2, 2)]),
        "bm25": (["p-bm25"], [("C001-D02", 1, 1)]),
        "rrf": (["p-fused"], [("C001-D02", 1, 2)]),
        "rrf-rerank": (["p-reranked"], [("C001-D02", 2, 2)]),
        "rrf-boost": (["p-boost-fused"], [("C001-D02", 1, 2)]),
        "rrf-boost-rerank": (["p-boost-reranked"], [("C001-D02", 2, 2)]),
    }
    for row_name, (want_policy, want_case) in expected_q1.items():
        row = _ROWS_BY_NAME[row_name]
        assert row_policy_list(row, q_with_boost, indexed) == want_policy
        assert row_case_list(row, q_with_boost, indexed) == want_case

    # Boost fallback when no boost call exists for the query.
    assert row_policy_list(_ROWS_BY_NAME["rrf-boost"], q_no_boost, indexed) == [
        "q2-plain-fused"
    ]
    assert row_policy_list(_ROWS_BY_NAME["rrf-boost-rerank"], q_no_boost, indexed) == [
        "q2-plain-reranked"
    ]

    # Complaint-only rows.
    assert row_policy_list(_ROWS_BY_NAME["complaint-rrf"], q_complaint, indexed) == [
        "c-fused"
    ]
    assert row_case_list(_ROWS_BY_NAME["complaint-rrf"], q_complaint, indexed) == [
        ("C001-D01", 1, 1)
    ]
    assert row_policy_list(
        _ROWS_BY_NAME["complaint-rrf-rerank"], q_complaint, indexed
    ) == ["c-reranked"]
    assert row_case_list(
        _ROWS_BY_NAME["complaint-rrf-rerank"], q_complaint, indexed
    ) == [("C001-D02", 2, 2)]

    # Empty case lists remain CaseRankingRecord via discriminated union.
    empty_case = _case_record(
        "C001", "C001-q9", dense=[], sparse=[], bm25=[], fused=[], reranked=[]
    )
    reloaded = ablation._RANKING_RECORD_ADAPTER.validate_json(
        empty_case.model_dump_json()
    )
    assert isinstance(reloaded, CaseRankingRecord)
    assert reloaded.lists.fused == []


# ---------------------------------------------------------------------------
# 2. Vetoes dropped only for their own file; non-dev cases dropped
# ---------------------------------------------------------------------------


def test_vetoes_dropped_only_for_own_file_and_non_dev_dropped() -> None:
    queries = [
        QueryEntry(case_id="C001", query_id="C001-q1", kind="issue", text="q1"),
        QueryEntry(case_id="C001", query_id="C001-q2", kind="issue", text="q2"),
        QueryEntry(case_id="C001", query_id="C001-q3", kind="issue", text="q3"),
        QueryEntry(case_id="C003", query_id="C003-q1", kind="issue", text="test split"),
    ]
    vetoes = {
        "dev.jsonl": {"C001-q2"},
        "dev.sol.jsonl": {"C001-q3"},
    }
    dev_ids = {"C001"}

    kept_dev, dropped_dev = filter_queries(
        queries,
        query_filename="dev.jsonl",
        vetoes_by_file=vetoes,
        dev_case_ids=dev_ids,
    )
    assert [q.query_id for q in kept_dev] == ["C001-q1", "C001-q3"]
    assert dropped_dev == ["C001-q2"]

    kept_sol, dropped_sol = filter_queries(
        queries,
        query_filename="dev.sol.jsonl",
        vetoes_by_file=vetoes,
        dev_case_ids=dev_ids,
    )
    assert [q.query_id for q in kept_sol] == ["C001-q1", "C001-q2"]
    assert dropped_sol == ["C001-q3"]

    with pytest.raises(ValueError, match="non-dev"):
        filter_queries(
            queries,
            query_filename="dev.jsonl",
            vetoes_by_file=vetoes,
            dev_case_ids=dev_ids,
            selected_cases=["C003"],
        )


# ---------------------------------------------------------------------------
# 3. Pooling follows file order; complaint-only rows use only kind == complaint
# ---------------------------------------------------------------------------


def test_pooling_follows_file_order_and_complaint_rows_filter_kind(
    tmp_path: Path,
) -> None:
    case = _make_case("C001", deciding_clauses=["health:v2:target"])
    content = _make_content("C001")

    # Query file intentionally puts q2 BEFORE q1 BEFORE c (opposite of sorted query_id).
    queries_q2_first = [
        QueryEntry(case_id="C001", query_id="C001-q2", kind="issue", text="issue two"),
        QueryEntry(case_id="C001", query_id="C001-q1", kind="issue", text="issue one"),
        QueryEntry(
            case_id="C001", query_id="C001-c", kind="complaint", text="complaint text"
        ),
    ]
    queries_c_first = [queries_q2_first[2], queries_q2_first[1], queries_q2_first[0]]

    # Only q2 retrieves the gold clause at rank 1; q1 and c retrieve distractors.
    # Complaint retrieves a different clause ("health:v2:miss") so complaint-only rows score 0.
    rankings: list[RankingRecord] = [
        _policy_record(
            "C001",
            "C001-c",
            kind="complaint",
            fused=["health:v2:miss-c"],
            reranked=["health:v2:miss-c"],
        ),
        _case_record("C001", "C001-c", kind="complaint"),
        _policy_record(
            "C001",
            "C001-q1",
            kind="issue",
            fused=["health:v2:miss-q1"],
            reranked=["health:v2:miss-q1"],
        ),
        _case_record("C001", "C001-q1", kind="issue"),
        _policy_record(
            "C001",
            "C001-q2",
            kind="issue",
            fused=["health:v2:target"],
            reranked=["health:v2:target"],
        ),
        _case_record("C001", "C001-q2", kind="issue"),
    ]
    cfg = AblationConfig(
        query_file=(tmp_path / "dev.jsonl").as_posix(),
        query_file_sha256="a" * 64,
        vetoed_ids_dropped=[],
        n_queries=3,
        n_cases=1,
        index_name="dry-run",
        dense_model="llama-text-embed-v2",
        sparse_model="pinecone-sparse-english-v0",
        rerank_model="cohere/rerank-4-fast",
        rerank_providers=["azure"],
        rrf_k=60,
        candidates=40,
        top_k=8,
        boost_weight=2.0,
        split_digests={"dev_digest": "d", "test_digest": "t", "references_digest": "r"},
        run_date_utc="2026-12-04",
        rerank_real_calls=6,
        rerank_cost_usd=0.0,
        latency_measured=LATENCY_MEASURED_NOTE,
    )

    scored_q2_first = score_ablation_run(
        stem="dev",
        config=cfg,
        rankings=rankings,
        queries=queries_q2_first,
        cases_by_id={"C001": case},
        contents_by_id={"C001": content},
    )
    scored_c_first = score_ablation_run(
        stem="dev",
        config=cfg,
        rankings=rankings,
        queries=queries_c_first,
        cases_by_id={"C001": case},
        contents_by_id={"C001": content},
    )

    rows_q2_first = {r["row"]: r for r in scored_q2_first["rows"]}
    rows_c_first = {r["row"]: r for r in scored_c_first["rows"]}

    # When q2 is first in file order, target lands at pooled rank 1 -> MRR = 1.0.
    assert rows_q2_first["rrf"]["metrics"]["mrr"]["value"] == pytest.approx(1.0)
    # When c, q1 precede q2, target lands at pooled rank 3 -> MRR = 1/3.
    assert rows_c_first["rrf"]["metrics"]["mrr"]["value"] == pytest.approx(1.0 / 3.0)

    # Complaint-only rows ignore issue queries (q1, q2), so target is never retrieved.
    assert rows_q2_first["complaint-rrf"]["metrics"]["recall@10"]["value"] == 0.0
    assert rows_q2_first["complaint-rrf-rerank"]["metrics"]["recall@10"]["value"] == 0.0

    # Recall@50 is reported only for rows without reranking.
    assert rows_q2_first["rrf"]["metrics"]["recall@50"] is not None
    assert rows_q2_first["rrf-rerank"]["metrics"]["recall@50"] is None
    assert rows_q2_first["rrf-boost-rerank"]["metrics"]["recall@50"] is None
    assert rows_q2_first["complaint-rrf-rerank"]["metrics"]["recall@50"] is None


# ---------------------------------------------------------------------------
# 4. retrieve --dry-run end-to-end on 2 fake cases (shape, sorting, no text)
# ---------------------------------------------------------------------------


def test_retrieve_dry_run_end_to_end_shape_and_no_text(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_query_phrase = "UNIQUE_QUERY_SENTINEL_PHRASE_XYZ"
    queries_path = tmp_path / "dev.jsonl"
    vetoes_path = tmp_path / "vetoes.json"
    out_dir = tmp_path / "ablation"

    _write_jsonl(
        queries_path,
        [
            {
                "case_id": "C001",
                "query_id": "C001-q1",
                "kind": "issue",
                "text": f"Clause 4.1 {secret_query_phrase}",
                "generator": "test-model",
            },
            {
                "case_id": "C001",
                "query_id": "C001-q2",
                "kind": "issue",
                "text": "vetoed query text should not run",
                "generator": "test-model",
            },
            {
                "case_id": "C001",
                "query_id": "C001-c",
                "kind": "complaint",
                "text": "plain complaint without any identifiers",
                "generator": "code:complaint-letter",
            },
            {
                "case_id": "C002",
                "query_id": "C002-q1",
                "kind": "issue",
                "text": "plain motor policy query without identifiers",
                "generator": "test-model",
            },
            {
                "case_id": "C002",
                "query_id": "C002-c",
                "kind": "complaint",
                "text": "complaint referencing IMT 22 motor endorsement",
                "generator": "code:complaint-letter",
            },
            # Non-dev case must be dropped automatically.
            {
                "case_id": "C003",
                "query_id": "C003-q1",
                "kind": "issue",
                "text": "test split case must be dropped",
                "generator": "test-model",
            },
        ],
    )
    vetoes_path.write_text(
        json.dumps(
            {
                "vetoed": [
                    {"query_id": "C001-q2", "file": "dev.jsonl", "rule": 3},
                    {"query_id": "C002-q1", "file": "dev.sol.jsonl", "rule": 3},
                ]
            }
        ),
        encoding="utf-8",
    )

    fake_cases = [
        _make_case("C001", split="dev", product="health"),
        _make_case("C002", split="dev", product="motor"),
        _make_case("C003", split="test", product="health"),
    ]
    fake_settings = Settings.model_validate({"policies_dir": POLICIES_DIR})

    with caplog.at_level(logging.INFO, logger=ablation.__name__):
        target_dir = retrieve(
            queries_path=queries_path,
            dry_run=True,
            out_dir=out_dir,
            vetoes_path=vetoes_path,
            settings=fake_settings,
            cases_loader=lambda: fake_cases,
            lock_checker=lambda: [],
            split_checker=lambda: {
                "dev_digest": "d" * 64,
                "test_digest": "t" * 64,
                "references_digest": "r" * 64,
            },
            run_date=date(2026, 12, 4),
        )

    assert target_dir == out_dir / "dev"
    rankings_raw = (target_dir / RANKINGS_FILENAME).read_text(encoding="utf-8")
    config_raw = (target_dir / CONFIG_FILENAME).read_text(encoding="utf-8")

    # No query text or synthetic chunk text in output files or logs.
    assert secret_query_phrase not in rankings_raw
    assert secret_query_phrase not in config_raw
    assert "dry-run synthetic" not in rankings_raw
    assert secret_query_phrase not in caplog.text
    assert "dry-run synthetic" not in caplog.text

    lines = [json.loads(line) for line in rankings_raw.splitlines() if line.strip()]
    # 4 active queries * 2 (policy + case) + 2 boost calls (C001-q1, C002-c) = 10 rows.
    assert len(lines) == 10

    # Sorted by (case_id, query_id, target, boost).
    keys = [(r["case_id"], r["query_id"], r["target"], r["boost"]) for r in lines]
    assert keys == sorted(keys)
    assert all(r["case_id"] in {"C001", "C002"} for r in lines)
    assert all(r["query_id"] != "C001-q2" for r in lines)

    boost_queries = {r["query_id"] for r in lines if r["boost"]}
    assert boost_queries == {"C001-q1", "C002-c"}

    expected_record_keys = {
        "case_id",
        "query_id",
        "kind",
        "target",
        "boost",
        "identifiers",
        "lists",
        "reranked",
        "rerank_cached",
        "rerank_cost_usd",
        "latency_ms",
    }
    for rec in lines:
        assert set(rec) == expected_record_keys
        assert set(rec["lists"]) == {"dense", "sparse", "bm25", "fused", "reranked"}
        assert len(rec["lists"]["fused"]) <= 50
        assert rec["reranked"] is True
        assert rec["rerank_cached"] is False
        if rec["target"] == "policy":
            assert None in rec["lists"]["dense"]  # front matter preserved as null
            assert all(x is None or isinstance(x, str) for x in rec["lists"]["fused"])
        else:
            for item in rec["lists"]["fused"]:
                assert isinstance(item, list) and len(item) == 3
                assert isinstance(item[0], str)
                assert isinstance(item[1], int) and isinstance(item[2], int)

    cfg = json.loads(config_raw)
    assert cfg["query_file_sha256"] == sha256_file(queries_path)
    assert cfg["vetoed_ids_dropped"] == ["C001-q2"]
    assert cfg["n_queries"] == 4
    assert cfg["n_cases"] == 2
    assert cfg["index_name"] == "dry-run"
    assert cfg["dense_model"] == fake_settings.pinecone_dense_model
    assert cfg["sparse_model"] == "pinecone-sparse-english-v0"
    assert cfg["rerank_model"] == fake_settings.rerank_model
    assert cfg["rerank_providers"] == list(fake_settings.rerank_providers)
    assert cfg["rrf_k"] == 60
    assert cfg["candidates"] == 40
    assert cfg["top_k"] == 8
    assert cfg["boost_weight"] == 2.0
    assert cfg["run_date_utc"] == "2026-12-04"
    assert cfg["rerank_real_calls"] == 10
    assert cfg["rerank_cost_usd"] == 0.0
    assert cfg["latency_measured"] == LATENCY_MEASURED_NOTE


def test_retrieve_dry_run_requires_out_and_stops_on_no_wording_in_force(
    tmp_path: Path,
) -> None:
    queries_path = tmp_path / "dev.jsonl"
    vetoes_path = tmp_path / "vetoes.json"
    _write_jsonl(
        queries_path,
        [
            {
                "case_id": "C001",
                "query_id": "C001-q1",
                "kind": "issue",
                "text": "hospitalisation cover",
                "generator": "test",
            }
        ],
    )
    vetoes_path.write_text('{"vetoed": []}', encoding="utf-8")

    with pytest.raises(AblationError, match="--out is required"):
        retrieve(queries_path=queries_path, dry_run=True, out_dir=None)

    # Policy period start before any wording took effect triggers NoWordingInForce.
    early_case = _make_case("C001", policy_period_start=date(2015, 1, 1))
    with pytest.raises(AblationError, match="NoWordingInForce"):
        retrieve(
            queries_path=queries_path,
            dry_run=True,
            out_dir=tmp_path / "out",
            vetoes_path=vetoes_path,
            settings=Settings.model_validate({"policies_dir": POLICIES_DIR}),
            cases_loader=lambda: [early_case],
            lock_checker=lambda: [],
            split_checker=lambda: {
                "dev_digest": "d",
                "test_digest": "t",
                "references_digest": "r",
            },
        )


# ---------------------------------------------------------------------------
# 5. report is byte-identical on re-run and makes zero network calls
# ---------------------------------------------------------------------------


def test_report_is_byte_identical_and_makes_no_network_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ablation_dir = tmp_path / "ablation"
    vetoes_path = tmp_path / "vetoes.json"
    vetoes_path.write_text('{"vetoed": []}', encoding="utf-8")

    fake_cases = [
        _make_case("C001", split="dev", product="health"),
        _make_case(
            "C002", split="dev", product="motor", deciding_clauses=["motor:v2:s1.1"]
        ),
    ]
    fake_contents = {
        "C001": _make_content("C001"),
        "C002": _make_content("C002"),
    }
    fake_settings = Settings.model_validate({"policies_dir": POLICIES_DIR})

    for filename in ("dev.jsonl", "dev.sol.jsonl"):
        q_path = tmp_path / filename
        _write_jsonl(
            q_path,
            [
                {
                    "case_id": "C001",
                    "query_id": "C001-c",
                    "kind": "complaint",
                    "text": "complaint Clause 4.1 health claim",
                    "generator": "code:complaint-letter",
                },
                {
                    "case_id": "C001",
                    "query_id": "C001-q1",
                    "kind": "issue",
                    "text": "day care hospitalisation cover",
                    "generator": "test",
                },
                {
                    "case_id": "C002",
                    "query_id": "C002-c",
                    "kind": "complaint",
                    "text": "motor accident claim IMT 22",
                    "generator": "code:complaint-letter",
                },
                {
                    "case_id": "C002",
                    "query_id": "C002-q1",
                    "kind": "issue",
                    "text": "own damage section cover",
                    "generator": "test",
                },
            ],
        )
        retrieve(
            queries_path=q_path,
            dry_run=True,
            out_dir=ablation_dir,
            vetoes_path=vetoes_path,
            settings=fake_settings,
            cases_loader=lambda: fake_cases,
            lock_checker=lambda: [],
            split_checker=lambda: {
                "dev_digest": "d" * 64,
                "test_digest": "t" * 64,
                "references_digest": "r" * 64,
            },
            run_date=date(2026, 12, 4),
        )

    # Poison every network client so any network attempt fails immediately.
    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("report must not instantiate network clients")

    monkeypatch.setattr(ablation, "get_client", _forbid)
    monkeypatch.setattr(ablation, "Reranker", _forbid)
    monkeypatch.setattr(vectorstore_mod, "get_client", _forbid)
    monkeypatch.setattr(rerank_mod, "Reranker", _forbid)
    monkeypatch.setattr(httpx2, "Client", _forbid)

    out_a = tmp_path / "rep_a"
    out_b = tmp_path / "rep_b"
    json_a, md_a = generate_report(
        out_dir=out_a,
        ablation_dir=ablation_dir,
        cases_loader=lambda: fake_cases,
        content_loader=lambda cid: fake_contents[cid],
    )
    json_b, md_b = generate_report(
        out_dir=out_b,
        ablation_dir=ablation_dir,
        cases_loader=lambda: fake_cases,
        content_loader=lambda cid: fake_contents[cid],
    )

    assert json_a.read_bytes() == json_b.read_bytes()
    assert md_a.read_bytes() == md_b.read_bytes()

    parsed = json.loads(json_a.read_text(encoding="utf-8"))
    assert [r["stem"] for r in parsed["runs"]] == ["dev", "dev.sol"]

    md_text = md_a.read_text(encoding="utf-8")
    assert md_text.index("## Headline: `dev`") < md_text.index(
        "## Sensitivity: `dev.sol`"
    )
    assert "gold-conditioned" in md_text.lower()
    assert "sanity check" in md_text.lower()
    assert "random-evidence" in md_text
    assert "| `oracle` |" in md_text
    assert LATENCY_MEASURED_NOTE in md_text
    assert (
        "| row | R@5 | R@10 | R@50 | MRR | EvR@3 | EvR@5 | p50 ms | p95 ms | Δ R@10 vs rrf [CI] | W/T/L | verdict |"
        in md_text
    )


# ---------------------------------------------------------------------------
# 6. Latency: cached rerank excluded; all-cached gives "n/a (cached)"
# ---------------------------------------------------------------------------


def test_latency_excludes_cached_reranks_and_all_cached_label(tmp_path: Path) -> None:
    rec_real_fast = _policy_record(
        "C001",
        "C001-q1",
        rerank_cached=False,
        latency_ms={
            "dense": 40.0,
            "sparse": 60.0,
            "bm25": 30.0,
            "fusion": 2.0,
            "rerank": 100.0,
        },
    )
    rec_real_slow = _policy_record(
        "C001",
        "C001-q2",
        rerank_cached=False,
        latency_ms={
            "dense": 50.0,
            "sparse": 80.0,
            "bm25": 40.0,
            "fusion": 3.0,
            "rerank": 200.0,
        },
    )
    rec_cached = _policy_record(
        "C001",
        "C001-q3",
        rerank_cached=True,
        latency_ms={
            "dense": 10.0,
            "sparse": 10.0,
            "bm25": 10.0,
            "fusion": 1.0,
            "rerank": 0.5,
        },
    )

    # Single signal & RRF stage math.
    assert policy_query_latency_ms(
        _ROWS_BY_NAME["dense"], rec_real_fast
    ) == pytest.approx(40.0)
    assert policy_query_latency_ms(
        _ROWS_BY_NAME["sparse"], rec_real_fast
    ) == pytest.approx(60.0)
    assert policy_query_latency_ms(
        _ROWS_BY_NAME["bm25"], rec_real_fast
    ) == pytest.approx(30.0)
    # RRF: max(40, 60, 30) + 2 = 62.0
    assert policy_query_latency_ms(
        _ROWS_BY_NAME["rrf"], rec_real_fast
    ) == pytest.approx(62.0)
    # Rerank (non-cached): 62.0 + 100.0 = 162.0; cached call excluded (None).
    assert policy_query_latency_ms(
        _ROWS_BY_NAME["rrf-rerank"], rec_real_fast
    ) == pytest.approx(162.0)
    assert policy_query_latency_ms(_ROWS_BY_NAME["rrf-rerank"], rec_cached) is None

    # Mixed cached + non-cached: only the 2 non-cached calls (162.0 and 283.0) count.
    mixed = summarize_latency(
        _ROWS_BY_NAME["rrf-rerank"], [rec_real_fast, rec_real_slow, rec_cached]
    )
    assert mixed["n"] == 2
    assert mixed["p50_ms"] == pytest.approx((162.0 + 283.0) / 2.0)
    assert mixed["note"] is None

    # All cached -> "n/a (cached)" in summary and Markdown output.
    all_cached = summarize_latency(_ROWS_BY_NAME["rrf-rerank"], [rec_cached])
    assert all_cached["p50_ms"] is None
    assert all_cached["p95_ms"] is None
    assert all_cached["n"] == 0
    assert all_cached["note"] == CACHED_LATENCY_LABEL

    # Also verify full report rendering shows "n/a (cached)" for an all-cached run.
    case = _make_case("C001")
    content = _make_content("C001")
    query = QueryEntry(case_id="C001", query_id="C001-c", kind="complaint", text="text")
    cached_policy = _policy_record(
        "C001", "C001-c", kind="complaint", rerank_cached=True
    )
    cached_case = _case_record("C001", "C001-c", kind="complaint")
    cfg = AblationConfig(
        query_file=(tmp_path / "dev.jsonl").as_posix(),
        query_file_sha256="b" * 64,
        vetoed_ids_dropped=[],
        n_queries=1,
        n_cases=1,
        index_name="dry-run",
        dense_model="llama-text-embed-v2",
        sparse_model="pinecone-sparse-english-v0",
        rerank_model="cohere/rerank-4-fast",
        rerank_providers=["azure"],
        rrf_k=60,
        candidates=40,
        top_k=8,
        boost_weight=2.0,
        split_digests={"dev_digest": "d", "test_digest": "t", "references_digest": "r"},
        run_date_utc="2026-12-04",
        rerank_real_calls=0,
        rerank_cost_usd=0.0,
        latency_measured=LATENCY_MEASURED_NOTE,
    )
    scored = score_ablation_run(
        stem="dev",
        config=cfg,
        rankings=[cached_policy, cached_case],
        queries=[query],
        cases_by_id={"C001": case},
        contents_by_id={"C001": content},
    )
    md = render_markdown_report({"runs": [scored]})
    assert CACHED_LATENCY_LABEL in md


# ---------------------------------------------------------------------------
# 7. Refuses to run when verify_lock() reports problems
# ---------------------------------------------------------------------------


def test_retrieve_refuses_when_verify_lock_reports_problems(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queries_path = tmp_path / "dev.jsonl"
    _write_jsonl(
        queries_path,
        [
            {
                "case_id": "C001",
                "query_id": "C001-q1",
                "kind": "issue",
                "text": "hospitalisation cover",
                "generator": "test",
            }
        ],
    )
    out_dir = tmp_path / "out"

    with pytest.raises(AblationError, match="query lock verification failed"):
        retrieve(
            queries_path=queries_path,
            dry_run=True,
            out_dir=out_dir,
            lock_checker=lambda: ["[files] evals/queries/dev.jsonl: sha256 mismatch"],
        )
    assert not out_dir.exists()

    # Also verify CLI exits non-zero with a clear message when verify_lock fails.
    monkeypatch.setattr(
        ablation,
        "verify_lock",
        lambda: ["[files] evals/queries/dev.jsonl: missing"],
    )
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "retrieve",
                "--queries",
                str(queries_path),
                "--dry-run",
                "--out",
                str(out_dir),
            ]
        )
    assert "query lock verification failed" in str(exc_info.value)


def test_retrieve_refuses_when_dev_split_changed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evals.split import Change

    queries_path = tmp_path / "dev.jsonl"
    _write_jsonl(
        queries_path,
        [
            {
                "case_id": "C001",
                "query_id": "C001-q1",
                "kind": "issue",
                "text": "hospitalisation cover",
                "generator": "test",
            }
        ],
    )
    monkeypatch.setattr(ablation, "verify_lock", lambda: [])
    monkeypatch.setattr(
        ablation,
        "load_frozen",
        lambda: {
            "dev_digest": "a",
            "test_digest": "b",
            "references_digest": "c",
        },
    )
    monkeypatch.setattr(ablation, "fingerprint", lambda: {})
    monkeypatch.setattr(
        ablation,
        "differences",
        lambda frozen, current: [Change("dev", "C001 tuple changed")],
    )

    with pytest.raises(AblationError, match="golden set changed"):
        retrieve(
            queries_path=queries_path,
            dry_run=True,
            out_dir=tmp_path / "out",
        )


def test_paired_comparison_calls_better_only_when_ci_excludes_zero(
    tmp_path: Path,
) -> None:
    cases = {
        f"C{i:03d}": _make_case(f"C{i:03d}", deciding_clauses=["health:v2:gold"])
        for i in range(1, 11)
    }
    contents = {cid: _make_content(cid) for cid in cases}
    queries = [
        QueryEntry(case_id=cid, query_id=f"{cid}-c", kind="complaint", text="claim")
        for cid in sorted(cases)
    ]
    # rrf misses gold on every case; rrf-rerank hits gold on every case -> CI strictly > 0.
    # dense ties rrf on every case -> no detectable difference.
    rankings: list[RankingRecord] = []
    for cid in sorted(cases):
        rankings.append(
            _policy_record(
                cid,
                f"{cid}-c",
                kind="complaint",
                dense=["health:v2:miss"],
                fused=["health:v2:miss"],
                reranked=["health:v2:gold"],
            )
        )
        rankings.append(_case_record(cid, f"{cid}-c", kind="complaint"))

    cfg = AblationConfig(
        query_file=(tmp_path / "dev.jsonl").as_posix(),
        query_file_sha256="c" * 64,
        vetoed_ids_dropped=[],
        n_queries=10,
        n_cases=10,
        index_name="dry-run",
        dense_model="llama-text-embed-v2",
        sparse_model="pinecone-sparse-english-v0",
        rerank_model="cohere/rerank-4-fast",
        rerank_providers=["azure"],
        rrf_k=60,
        candidates=40,
        top_k=8,
        boost_weight=2.0,
        split_digests={"dev_digest": "d", "test_digest": "t", "references_digest": "r"},
        run_date_utc="2026-12-04",
        rerank_real_calls=20,
        rerank_cost_usd=0.044,
        latency_measured=LATENCY_MEASURED_NOTE,
    )
    scored = score_ablation_run(
        stem="dev",
        config=cfg,
        rankings=rankings,
        queries=queries,
        cases_by_id=cases,
        contents_by_id=contents,
    )
    rows = {r["row"]: r for r in scored["rows"]}
    assert rows["rrf"]["vs_rrf"] is None
    assert rows["rrf-rerank"]["vs_rrf"]["recall@10"]["verdict"] == "better"
    assert rows["rrf-rerank"]["vs_rrf"]["recall@10"]["low"] > 0.0
    assert rows["rrf-rerank"]["vs_rrf"]["recall@10"]["wins"] == 10
    assert rows["dense"]["vs_rrf"]["recall@10"]["verdict"] == "no detectable difference"
