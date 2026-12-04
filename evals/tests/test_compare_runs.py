"""Tests for paired bootstrap run comparisons."""

import json
from pathlib import Path

import pytest

from evals.compare_runs import (
    compare_runs,
    compare_values,
    format_comparison,
    load_case_metrics,
)


def _write_run(path: Path, name: str, metric: str, scores: dict[str, float]) -> Path:
    """Write a minimal evals.run-compatible report.json."""
    payload = {
        "run": {"name": name},
        "cases": [{"case_id": cid, metric: val} for cid, val in scores.items()],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_identical_runs_have_zero_difference_and_no_winner(tmp_path: Path) -> None:
    scores = {f"C{i:03d}": 0.5 + (i % 4) * 0.1 for i in range(1, 21)}
    run_a = _write_run(tmp_path / "a" / "report.json", "run-a", "recall@5", scores)
    run_b = _write_run(tmp_path / "b" / "report.json", "run-b", "recall@5", scores)

    comp = compare_runs(run_a, run_b, "recall@5")
    assert comp.n == 20
    assert comp.mean_diff == 0.0
    assert comp.low == 0.0
    assert comp.high == 0.0
    assert comp.wins == 0
    assert comp.ties == 20
    assert comp.losses == 0
    assert comp.verdict == "no detectable difference"

    # Passing the containing run directory also works.
    assert compare_runs(tmp_path / "a", tmp_path / "b", "recall@5") == comp


def test_run_better_on_every_case_calls_winner(tmp_path: Path) -> None:
    scores_a = {f"C{i:03d}": 0.4 for i in range(1, 21)}
    scores_b = {f"C{i:03d}": 0.7 for i in range(1, 21)}
    run_a = _write_run(tmp_path / "a.json", "run-a", "recall@5", scores_a)
    run_b = _write_run(tmp_path / "b.json", "run-b", "recall@5", scores_b)

    comp_b_wins = compare_runs(run_a, run_b, "recall@5")
    assert comp_b_wins.mean_diff == pytest.approx(0.3)
    assert comp_b_wins.low > 0.0
    assert comp_b_wins.wins == 20
    assert comp_b_wins.ties == 0
    assert comp_b_wins.losses == 0
    assert comp_b_wins.verdict == "B better"

    comp_a_wins = compare_runs(run_b, run_a, "recall@5")
    assert comp_a_wins.mean_diff == pytest.approx(-0.3)
    assert comp_a_wins.high < 0.0
    assert comp_a_wins.wins == 0
    assert comp_a_wins.ties == 0
    assert comp_a_wins.losses == 20
    assert comp_a_wins.verdict == "A better"

    text = format_comparison(comp_b_wins, "run-a", "run-b")
    assert "Verdict: B better" in text
    assert "20 / 0 / 0" in text


def test_win_tie_loss_counts_and_ambiguous_interval() -> None:
    values_a = {
        "C001": 0.5,
        "C002": 0.5,
        "C003": 0.5,
        "C004": 0.5,
        "C005": 0.5,
        "C006": 0.5,
        "C007": 0.5,
        "C008": 0.5,
        "C009": 0.5,
        "C010": 0.5,
    }
    values_b = {
        "C001": 0.8,  # win
        "C002": 0.7,  # win
        "C003": 0.6,  # win
        "C004": 0.5,  # tie
        "C005": 0.5,  # tie
        "C006": 0.5,  # tie
        "C007": 0.5,  # tie
        "C008": 0.4,  # loss
        "C009": 0.3,  # loss
        "C010": 0.2,  # loss
    }
    comp = compare_values(values_a, values_b, metric="mrr")
    assert comp.wins == 3
    assert comp.ties == 4
    assert comp.losses == 3
    assert comp.mean_diff == pytest.approx(0.0)
    assert comp.low < 0.0 < comp.high
    assert comp.verdict == "no detectable difference"


def test_mismatched_cases_and_missing_metric_fail_closed(tmp_path: Path) -> None:
    run_a = _write_run(tmp_path / "a.json", "a", "recall@5", {"C001": 1.0})
    run_b = _write_run(tmp_path / "b.json", "b", "recall@5", {"C002": 1.0})

    with pytest.raises(ValueError, match="same cases"):
        compare_runs(run_a, run_b, "recall@5")

    with pytest.raises(ValueError, match="recall@50"):
        load_case_metrics(run_a, "recall@50")
