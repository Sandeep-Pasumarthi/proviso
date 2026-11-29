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
    Prediction,
    load_costs,
    load_predictions,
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
        evidence = {(e.doc_id, e.page) for e in load_content(case.case_id).evidence}
        scores.append(score_case(case, by_case.get(case.case_id), evidence, costs))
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
