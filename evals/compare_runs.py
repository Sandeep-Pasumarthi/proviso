"""Paired bootstrap comparison of two evals.run reports on a single metric.

    uv run python -m evals.compare_runs RUN_A RUN_B --metric recall@5

Reads the per-case values for ``--metric`` from two ``report.json`` files
written by ``evals.run``, computes the paired per-case differences ``B - A``,
and builds a 95% percentile bootstrap interval over 10,000 resamples with the
same fixed seed and percentile indexing as ``evals.run.bootstrap_interval``.
Higher metric values are treated as better; a winner is called ("B better" or
"A better") only when the interval strictly excludes 0.
"""

import argparse
import json
import statistics
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from evals.run import BOOTSTRAP_SEED, CONFIDENCE, bootstrap_interval

PAIRED_BOOTSTRAP_RESAMPLES: Final[int] = 10_000
TIE_TOLERANCE: Final[float] = 1e-12

Verdict = Literal["B better", "A better", "no detectable difference"]


@dataclass(frozen=True)
class RunComparison:
    """Paired bootstrap summary of ``B - A`` across matched cases.

    Attributes:
        metric: Name of the compared per-case metric.
        n: Number of paired cases.
        mean_a: Mean metric value across cases in run A.
        mean_b: Mean metric value across cases in run B.
        mean_diff: Mean per-case difference ``B - A``.
        low: Lower bound of the 95% percentile bootstrap interval for ``B - A``.
        high: Upper bound of the 95% percentile bootstrap interval for ``B - A``.
        wins: Cases where run B scored strictly higher than run A.
        ties: Cases where run B and run A tied (within ``TIE_TOLERANCE``).
        losses: Cases where run B scored strictly lower than run A.
        verdict: ``"B better"`` if ``low > 0``, ``"A better"`` if ``high < 0``,
            else ``"no detectable difference"``.
    """

    metric: str
    n: int
    mean_a: float
    mean_b: float
    mean_diff: float
    low: float
    high: float
    wins: int
    ties: int
    losses: int
    verdict: Verdict


def _resolve_report_path(path: Path) -> Path:
    """Resolve either a report.json path or its containing run directory."""
    return path / "report.json" if path.is_dir() else path


def _load_report(path: Path) -> dict[str, Any]:
    """Read and parse an evals.run report JSON file.

    Raises:
        FileNotFoundError: If the report file does not exist.
        ValueError: If the file is not valid JSON or is not a JSON object.
    """
    resolved = _resolve_report_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"{resolved} not found")
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{resolved}: invalid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{resolved}: expected a JSON object")
    return data


def load_case_metrics(path: Path, metric: str) -> dict[str, float]:
    """Extract per-case values for one metric from a run report JSON.

    Args:
        path: Path to a ``report.json`` file or its parent run directory.
        metric: Key to read from each case entry (e.g. ``"recall@5"``).

    Returns:
        Mapping from ``case_id`` to float metric value.

    Raises:
        FileNotFoundError: If the report file does not exist.
        ValueError: If the report lacks ``cases``, contains duplicate case IDs,
            or any case is missing a numeric/boolean value for ``metric``.
    """
    resolved = _resolve_report_path(path)
    data = _load_report(resolved)
    cases = data.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"{resolved}: missing 'cases' list")
    values: dict[str, float] = {}
    for entry in cases:
        if not isinstance(entry, dict) or not isinstance(entry.get("case_id"), str):
            raise ValueError(f"{resolved}: malformed case entry")
        case_id: str = entry["case_id"]
        if case_id in values:
            raise ValueError(f"{resolved}: duplicate case_id {case_id}")
        raw = entry.get(metric)
        if not isinstance(raw, (bool, int, float)):
            raise ValueError(
                f"{resolved}: case {case_id} has no numeric value for metric {metric!r}"
            )
        values[case_id] = float(raw)
    return values


def compare_values(
    values_a: Mapping[str, float],
    values_b: Mapping[str, float],
    *,
    metric: str,
    resamples: int = PAIRED_BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> RunComparison:
    """Run a paired bootstrap comparison of ``B - A`` over matched case metrics.

    Args:
        values_a: Per-case metric values for run A, keyed by ``case_id``.
        values_b: Per-case metric values for run B, keyed by ``case_id``.
        metric: Metric name to record on the result.
        resamples: Number of bootstrap resamples (default 10,000).
        seed: Fixed PRNG seed.
        confidence: Two-sided confidence level (default 0.95).

    Returns:
        The paired comparison summary.

    Raises:
        ValueError: If the two runs have no cases or do not cover the exact
            same set of case IDs.
    """
    keys_a = set(values_a)
    keys_b = set(values_b)
    if keys_a != keys_b:
        only_a = sorted(keys_a - keys_b)
        only_b = sorted(keys_b - keys_a)
        raise ValueError(
            f"runs do not cover the same cases (only in A: {only_a}, only in B: {only_b})"
        )
    if not keys_a:
        raise ValueError("cannot compare runs with no cases")

    case_ids = sorted(keys_a)
    a_scores = [values_a[cid] for cid in case_ids]
    b_scores = [values_b[cid] for cid in case_ids]
    diffs = [b - a for a, b in zip(a_scores, b_scores, strict=True)]

    mean_a = statistics.fmean(a_scores)
    mean_b = statistics.fmean(b_scores)
    mean_diff = statistics.fmean(diffs)
    low, high = bootstrap_interval(
        diffs, resamples=resamples, seed=seed, confidence=confidence
    )

    wins = sum(d > TIE_TOLERANCE for d in diffs)
    losses = sum(d < -TIE_TOLERANCE for d in diffs)
    ties = len(diffs) - wins - losses

    verdict: Verdict
    if low > 0.0:
        verdict = "B better"
    elif high < 0.0:
        verdict = "A better"
    else:
        verdict = "no detectable difference"

    return RunComparison(
        metric=metric,
        n=len(diffs),
        mean_a=mean_a,
        mean_b=mean_b,
        mean_diff=mean_diff,
        low=low,
        high=high,
        wins=wins,
        ties=ties,
        losses=losses,
        verdict=verdict,
    )


def compare_runs(run_a: Path, run_b: Path, metric: str) -> RunComparison:
    """Load two run JSON reports and compare them on ``metric``.

    Args:
        run_a: Path to run A's ``report.json`` (or its run directory).
        run_b: Path to run B's ``report.json`` (or its run directory).
        metric: Per-case metric name to compare (e.g. ``"recall@5"``).

    Returns:
        The paired comparison summary.

    Raises:
        FileNotFoundError: If either report file is missing.
        ValueError: If either report is invalid, lacks ``metric``, or covers
            a different set of cases.
    """
    return compare_values(
        load_case_metrics(run_a, metric),
        load_case_metrics(run_b, metric),
        metric=metric,
    )


def format_comparison(
    comparison: RunComparison, label_a: str = "A", label_b: str = "B"
) -> str:
    """Format a paired comparison for terminal output.

    Args:
        comparison: The paired comparison result.
        label_a: Human-readable label for run A.
        label_b: Human-readable label for run B.

    Returns:
        Multi-line summary text ending with a newline.
    """
    pct = int(round(CONFIDENCE * 100))
    lines = [
        f"Metric: {comparison.metric} (n={comparison.n})",
        f"Run A ({label_a}): {comparison.mean_a:.4f}",
        f"Run B ({label_b}): {comparison.mean_b:.4f}",
        f"Difference (B - A): {comparison.mean_diff:+.4f} "
        f"({pct}% CI [{comparison.low:+.4f}, {comparison.high:+.4f}])",
        f"Win / Tie / Loss (B vs A): {comparison.wins} / {comparison.ties} / {comparison.losses}",
        f"Verdict: {comparison.verdict}",
    ]
    return "\n".join(lines) + "\n"


def _run_label(path: Path) -> str:
    """Return the run's recorded name, falling back to its path."""
    try:
        data = _load_report(path)
    except (FileNotFoundError, ValueError):
        return path.as_posix()
    run_info = data.get("run")
    if isinstance(run_info, dict) and isinstance(run_info.get("name"), str):
        return run_info["name"]
    return path.as_posix()


def main() -> None:
    """Parse CLI arguments and print the paired bootstrap comparison."""
    parser = argparse.ArgumentParser(
        prog="python -m evals.compare_runs",
        description="Paired bootstrap comparison of two evals.run reports on one metric.",
    )
    parser.add_argument(
        "run_a", type=Path, help="Path to run A report.json (or its directory)"
    )
    parser.add_argument(
        "run_b", type=Path, help="Path to run B report.json (or its directory)"
    )
    parser.add_argument(
        "--metric",
        required=True,
        help="Per-case metric to compare, e.g. recall@5, recall@10, mrr, evidence_recall@3",
    )
    args = parser.parse_args()
    try:
        result = compare_runs(args.run_a, args.run_b, args.metric)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    print(
        format_comparison(
            result,
            label_a=_run_label(args.run_a),
            label_b=_run_label(args.run_b),
        ),
        end="",
    )


if __name__ == "__main__":
    main()
