"""Tests for the eval harness (Step 10): metric maths, stubs and input checks."""

import json
from pathlib import Path

import pytest

from evals.baselines import escalate, oracle
from evals.content import load_content
from evals.design import load_cases
from evals.run import (
    COSTS_FILE,
    CaseScore,
    PageRef,
    Prediction,
    evidence_recall_at_k,
    load_costs,
    load_predictions,
    markdown_report,
    oracle_ceiling,
    random_evidence_baseline,
    recall_at_k,
    reciprocal_rank,
    score_case,
    summarise,
)


def _score_all(predictions: list[Prediction]) -> list[CaseScore]:
    """Score predictions for every case, without the frozen-split check."""
    costs = load_costs()
    by_case = {p.case_id: p for p in predictions}
    scores: list[CaseScore] = []
    for case in load_cases():
        content = load_content(case.case_id)
        evidence = {(e.doc_id, e.page) for e in content.evidence}
        total_pages = sum(len(doc.pages) for doc in content.documents)
        scores.append(
            score_case(
                case,
                by_case.get(case.case_id),
                evidence,
                costs,
                total_pages=total_pages,
            )
        )
    return scores


def test_recall_and_mrr_use_the_path_prefix_rule() -> None:
    expected = ["motor:v1:s1.dep", "motor:v1:imt.22"]
    retrieved = ["motor:v1:cond.1", "motor:v1:s1.dep.4", "motor:v2:imt.22"]
    assert recall_at_k(expected, retrieved, 1) == 0.0
    assert (
        recall_at_k(expected, retrieved, 3) == 0.5
    )  # v2's imt.22 is the wrong version
    assert reciprocal_rank(expected, retrieved) == 0.5


def test_oracle_scores_perfectly() -> None:
    metrics = summarise(_score_all(oracle(load_cases())))["metrics"]
    for name in ("decision_accuracy", "version_accuracy", "payment_accuracy"):
        assert metrics[name]["value"] == 1.0
    assert metrics["mean_decision_cost"]["value"] == 0.0
    assert metrics["mrr"]["value"] == 1.0
    assert metrics["recall@10"]["value"] == 1.0
    assert metrics["evidence_recall"]["value"] == 1.0


def test_always_escalate_matches_the_escalate_share() -> None:
    cases = load_cases()
    result = summarise(_score_all(escalate(cases)))
    share = sum(c.expected_decision == "Escalate" for c in cases) / len(cases)
    assert result["metrics"]["decision_accuracy"]["value"] == pytest.approx(share)
    assert result["metrics"]["payment_accuracy"]["value"] == 0.0
    assert "mrr" not in result["metrics"]  # no retrieval given, so none scored


def test_missing_prediction_costs_the_row_maximum() -> None:
    costs = load_costs()
    case = load_cases()[0]
    score = score_case(case, None, set(), costs)
    assert not score.decision_ok
    assert score.cost == max(costs[case.expected_decision].values())


def test_cost_matrix_rejects_a_nonzero_diagonal(tmp_path: Path) -> None:
    data = json.loads(COSTS_FILE.read_text(encoding="utf-8"))
    data["costs"]["Uphold"]["Uphold"] = 1
    bad = tmp_path / "costs.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="diagonal"):
        load_costs(bad)


def test_predictions_file_rejects_duplicates_and_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    line = '{"case_id": "C001", "decision": "Uphold"}'
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        load_predictions(path)
    path.write_text('{"case_id": "C001", "decision": "Approve"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=":1:"):
        load_predictions(path)


def _stub_run_metadata() -> dict[str, object]:
    """Minimal run header so markdown_report can render synthetic summaries."""
    return {
        "name": "synthetic",
        "predictions": "synthetic.jsonl",
        "predictions_sha256": "0" * 64,
        "split": "dev",
        "cases": 1,
        "missing": 0,
        "digests": {"dev_digest": "a" * 64},
        "scored_at": "2026-12-01T00:00:00+00:00",
    }


def test_evidence_recall_and_random_order_baseline_on_hand_made_case() -> None:
    costs = load_costs()
    base_case = load_cases()[0]
    gold_evidence = {("C001-D02", 1), ("C001-D04", 2)}
    # 10 total pages across all documents (evidence + distractor).
    total_pages = 10
    prediction = Prediction(
        case_id=base_case.case_id,
        decision=base_case.expected_decision,
        version=base_case.version,
        payment=base_case.additional_payment,
        retrieved=list(base_case.deciding_clauses),
        retrieved_evidence=[
            PageRef(doc_id="C001-D01", page=1),
            PageRef(doc_id="C001-D02", page=1),  # gold #1 at rank 2
            PageRef(doc_id="C001-D03", page=1),
            PageRef(doc_id="C001-D05", page=1),  # distractor page at rank 4
            PageRef(doc_id="C001-D04", page=2),  # gold #2 at rank 5
        ],
    )
    score = score_case(
        base_case, prediction, gold_evidence, costs, total_pages=total_pages
    )
    assert score.evidence_recall_at == {3: 0.5, 5: 1.0}
    assert evidence_recall_at_k(gold_evidence, prediction.retrieved_evidence, 3) == 0.5
    assert evidence_recall_at_k(gold_evidence, prediction.retrieved_evidence, 5) == 1.0
    assert random_evidence_baseline([10], 3) == pytest.approx(0.3)
    assert random_evidence_baseline([10], 5) == pytest.approx(0.5)
    assert random_evidence_baseline([2, 10], 3) == pytest.approx((1.0 + 0.3) / 2)

    result = summarise([score])
    metrics = result["metrics"]
    assert metrics["evidence_recall@3"]["value"] == pytest.approx(0.5)
    assert metrics["evidence_recall@5"]["value"] == pytest.approx(1.0)
    assert metrics["evidence_recall@3_random_baseline"] == pytest.approx(0.3)
    assert metrics["evidence_recall@5_random_baseline"] == pytest.approx(0.5)
    assert result["cases"][0]["evidence_recall@3"] == pytest.approx(0.5)
    assert result["cases"][0]["evidence_recall@5"] == pytest.approx(1.0)

    result["run"] = _stub_run_metadata()
    md = markdown_report(result)
    assert "Evidence recall@3 (random-order baseline 30%)" in md
    assert "Evidence recall@5 (random-order baseline 50%)" in md


def test_oracle_ceiling_matches_min_k_over_deciding_clauses() -> None:
    costs = load_costs()
    cases = load_cases()
    two_clause_case = cases[0].model_copy(
        update={"deciding_clauses": ["health:v2:4.1", "health:v2:9.3"]}
    )
    eight_clause_case = cases[1].model_copy(
        update={"deciding_clauses": [f"health:v2:c{i}" for i in range(1, 9)]}
    )

    assert oracle_ceiling([two_clause_case, eight_clause_case], 5) == pytest.approx(
        (1.0 + 5 / 8) / 2
    )
    assert oracle_ceiling([two_clause_case, eight_clause_case], 10) == pytest.approx(
        1.0
    )

    scores = [
        score_case(
            case,
            Prediction(
                case_id=case.case_id,
                decision=case.expected_decision,
                retrieved=list(case.deciding_clauses),
            ),
            set(),
            costs,
        )
        for case in (two_clause_case, eight_clause_case)
    ]
    result = summarise(scores)
    assert result["metrics"]["recall@5_oracle_ceiling"] == pytest.approx(
        (1.0 + 5 / 8) / 2
    )
    assert result["metrics"]["recall@10_oracle_ceiling"] == pytest.approx(1.0)
    result["run"] = _stub_run_metadata()
    md = markdown_report(result)
    assert "Oracle ceiling (recall@5 / @10)" in md


def test_recall_at_50_hidden_when_lists_are_short_and_shown_when_long() -> None:
    costs = load_costs()
    case = load_cases()[0].model_copy(
        update={"deciding_clauses": ["health:v2:4.1", "health:v2:9.3"]}
    )

    short_pred = Prediction(
        case_id=case.case_id,
        decision=case.expected_decision,
        retrieved=["health:v2:4.1", *[f"health:v2:x{i}" for i in range(9)]],
    )
    short_result = summarise([score_case(case, short_pred, set(), costs)])
    assert "recall@50" not in short_result["metrics"]
    assert "recall@50" not in short_result["cases"][0]
    short_result["run"] = _stub_run_metadata()
    assert "Recall@50" not in markdown_report(short_result)

    long_pred = Prediction(
        case_id=case.case_id,
        decision=case.expected_decision,
        retrieved=[
            "health:v2:4.1",
            *[f"health:v2:x{i}" for i in range(10)],
            "health:v2:9.3",  # rank 12: missed at @10, found at @50
        ],
    )
    long_result = summarise([score_case(case, long_pred, set(), costs)])
    assert long_result["metrics"]["recall@10"]["value"] == pytest.approx(0.5)
    assert long_result["metrics"]["recall@50"]["value"] == pytest.approx(1.0)
    assert long_result["cases"][0]["recall@50"] == pytest.approx(1.0)
    long_result["run"] = _stub_run_metadata()
    md = markdown_report(long_result)
    assert "Recall@50" in md
    assert "Oracle ceiling (recall@5 / @10 / @50)" in md


def test_old_predictions_without_retrieved_evidence_still_load(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(
        '{"case_id":"C001","decision":"Uphold","retrieved":["health:v2:4.1"]}\n',
        encoding="utf-8",
    )
    loaded = load_predictions(legacy)
    assert loaded["C001"].retrieved_evidence == []

    oracle_loaded = load_predictions(Path("evals/stubs/oracle.jsonl"))
    assert len(oracle_loaded) > 0
    assert all(p.retrieved_evidence == [] for p in oracle_loaded.values())

    result = summarise(_score_all(list(oracle_loaded.values())))
    assert "evidence_recall@3" not in result["metrics"]
    assert "evidence_recall@5" not in result["metrics"]
    assert "recall@5" in result["cases"][0]
    assert "recall@10" in result["cases"][0]
    assert "mrr" in result["cases"][0]
