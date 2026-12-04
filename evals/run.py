"""Step 10: score a system's predictions against the golden set.

    uv run python -m evals.run evals/stubs/oracle.jsonl               dev split (default)
    uv run python -m evals.run PREDICTIONS.jsonl --split test         logged to evals/reports/test-runs.md
    uv run python -m evals.run PREDICTIONS.jsonl --split all --name baseline

A predictions file is JSON Lines, one Prediction per case. The harness refuses to
score if the scored split or the reference files no longer match evals/split.json.
It writes report.json and report.md to evals/reports/runs/<name>/.

Metrics, each with a 95% interval (Wilson for proportions, bootstrap for means):
    decision accuracy, confusion matrix and mean cost (evals/costs.json)
    version and payment accuracy
    retrieval: recall@k and MRR of the ranked retrieved clause IDs
    citations: precision and recall of the cited clause IDs
    evidence: precision and recall of the cited (document, page) pairs
    latency p50/p95 and total cost, if the system reports them
A clause counts as found if the system gives the expected ID or one below it in
the path (expected s1.dep matches s1.dep.2), the rule the clause catalogue defines.
Retrieval, evidence, latency and cost are reported only when at least one
prediction provides them, so a system that does not retrieve is not scored as 0.
"""

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals.compare import covers, wilson
from evals.content import load_content
from evals.design import DECISIONS, CaseTuple, Decision, Version, load_cases
from evals.split import differences, fingerprint, load_frozen

COSTS_FILE = Path("evals/costs.json")
RUNS_DIR = Path("evals/reports/runs")
TEST_LOG = Path("evals/reports/test-runs.md")
K_VALUES = (5, 10)
RETRIEVAL_K_VALUES: Final[tuple[int, ...]] = (5, 10, 50)
EVIDENCE_K_VALUES: Final[tuple[int, ...]] = (3, 5)
DEEP_RETRIEVAL_THRESHOLD: Final[int] = 10
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0
CONFIDENCE = 0.95
LATENCY_QUANTILES = 100
NO_PREDICTION = "(none)"

SplitChoice = Literal["dev", "test", "all"]
CostMatrix = dict[str, dict[str, float]]


class PageRef(BaseModel):
    """One page of one case document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str = Field(pattern=r"^C\d{3}-D\d{2}$")
    page: int = Field(ge=1)


class Prediction(BaseModel):
    """What a system outputs for one case. Only case_id and decision are required."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(pattern=r"^C\d{3}$")
    decision: Decision
    version: Version | None = None
    payment: int | None = Field(default=None, ge=0)
    retrieved: list[str] = Field(default_factory=list)
    retrieved_evidence: list[PageRef] = Field(default_factory=list)
    cited_clauses: list[str] = Field(default_factory=list)
    cited_evidence: list[PageRef] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class CaseScore:
    """How one prediction scores against its case. Rates are None when undefined."""

    case: CaseTuple
    prediction: Prediction | None
    decision_ok: bool
    version_ok: bool
    payment_ok: bool
    recall_at: dict[int, float]
    reciprocal_rank: float
    evidence_recall_at: dict[int, float]
    citation_precision: float | None
    citation_recall: float
    evidence_precision: float | None
    evidence_recall: float
    cost: float
    total_pages: int | None = None


def load_predictions(path: Path) -> dict[str, Prediction]:
    """Load a JSON Lines predictions file.

    Args:
        path: The file; blank lines are ignored.

    Returns:
        Predictions by case ID.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a line is invalid or a case appears twice; the message names the line.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    predictions: dict[str, Prediction] = {}
    for number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            prediction = Prediction.model_validate_json(line)
        except ValidationError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        if prediction.case_id in predictions:
            raise ValueError(f"{path}:{number}: {prediction.case_id} appears twice")
        predictions[prediction.case_id] = prediction
    return predictions


def write_predictions(path: Path, predictions: Sequence[Prediction]) -> None:
    """Write predictions as JSON Lines, leaving out fields at their defaults."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [p.model_dump_json(exclude_defaults=True) for p in predictions]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_costs(path: Path = COSTS_FILE) -> CostMatrix:
    """Load and check the decision cost matrix.

    Raises:
        ValueError: If the matrix is not square over the five decisions, has a
            non-zero diagonal or a negative cost.
    """
    costs: CostMatrix = json.loads(path.read_text(encoding="utf-8"))["costs"]
    if set(costs) != set(DECISIONS) or any(
        set(row) != set(DECISIONS) for row in costs.values()
    ):
        raise ValueError(
            f"{path}: costs must have a row and a column for each of {DECISIONS}"
        )
    for expected, row in costs.items():
        if row[expected] != 0 or any(value < 0 for value in row.values()):
            raise ValueError(
                f"{path}: row {expected} needs 0 on the diagonal and no negative cost"
            )
    return costs


def recall_at_k(expected: Sequence[str], retrieved: Sequence[str], k: int) -> float:
    """Return the share of expected clauses found in the top k retrieved IDs."""
    top = retrieved[:k]
    return sum(any(covers(e, r) for r in top) for e in expected) / len(expected)


def reciprocal_rank(expected: Sequence[str], retrieved: Sequence[str]) -> float:
    """Return 1/rank of the first retrieved ID that matches any expected clause, or 0."""
    for rank, r in enumerate(retrieved, start=1):
        if any(covers(e, r) for e in expected):
            return 1 / rank
    return 0.0


def evidence_recall_at_k(
    expected: set[tuple[str, int]], retrieved: Sequence[PageRef], k: int
) -> float:
    """Return the share of gold evidence pages found in the top k retrieved pages."""
    if not expected:
        return 0.0
    top = {(p.doc_id, p.page) for p in retrieved[:k]}
    return len(top & expected) / len(expected)


def oracle_ceiling(cases: Sequence[CaseTuple], k: int) -> float:
    """Return the mean maximum achievable clause recall@k across cases.

    A case with G deciding clauses has at most min(k, G) / G recall@k.
    """
    if not cases:
        return 0.0
    return statistics.fmean(
        min(k, len(case.deciding_clauses)) / len(case.deciding_clauses)
        for case in cases
    )


def random_evidence_baseline(total_pages: Sequence[int], k: int) -> float:
    """Return the mean random-order expected evidence recall@k across cases.

    In a case with T total pages across all documents (evidence and distractor),
    a uniformly random page ordering puts each gold page in the top k with
    probability min(k, T) / T.
    """
    if not total_pages:
        return 0.0
    return statistics.fmean(min(k, pages) / pages for pages in total_pages)


def score_case(
    case: CaseTuple,
    prediction: Prediction | None,
    evidence: set[tuple[str, int]],
    costs: CostMatrix,
    total_pages: int | None = None,
) -> CaseScore:
    """Score one prediction, or a missing one, against its case.

    Args:
        case: The designed tuple.
        prediction: The system's prediction, or None if it gave none.
        evidence: The (doc_id, page) pairs that hold the case's deciding facts.
        costs: The decision cost matrix.
        total_pages: Total page count across all documents in the case (evidence
            and distractor), used to compute the random-order evidence baseline.

    Returns:
        The case's scores. A missing prediction fails everything and costs its row's maximum.
    """
    expected = case.deciding_clauses
    if prediction is None:
        return CaseScore(
            case=case,
            prediction=None,
            decision_ok=False,
            version_ok=False,
            payment_ok=False,
            recall_at=dict.fromkeys(RETRIEVAL_K_VALUES, 0.0),
            reciprocal_rank=0.0,
            evidence_recall_at=dict.fromkeys(EVIDENCE_K_VALUES, 0.0),
            citation_precision=None,
            citation_recall=0.0,
            evidence_precision=None,
            evidence_recall=0.0,
            cost=max(costs[case.expected_decision].values()),
            total_pages=total_pages,
        )
    cited = prediction.cited_clauses
    relevant = [c for c in cited if any(covers(e, c) for e in expected)]
    found = [e for e in expected if any(covers(e, c) for c in cited)]
    pages = {(p.doc_id, p.page) for p in prediction.cited_evidence}
    return CaseScore(
        case=case,
        prediction=prediction,
        decision_ok=prediction.decision == case.expected_decision,
        version_ok=prediction.version == case.version,
        payment_ok=prediction.payment == case.additional_payment,
        recall_at={
            k: recall_at_k(expected, prediction.retrieved, k)
            for k in RETRIEVAL_K_VALUES
        },
        reciprocal_rank=reciprocal_rank(expected, prediction.retrieved),
        evidence_recall_at={
            k: evidence_recall_at_k(evidence, prediction.retrieved_evidence, k)
            for k in EVIDENCE_K_VALUES
        },
        citation_precision=len(relevant) / len(cited) if cited else None,
        citation_recall=len(found) / len(expected),
        evidence_precision=len(pages & evidence) / len(pages) if pages else None,
        evidence_recall=len(pages & evidence) / len(evidence) if evidence else 0.0,
        cost=costs[case.expected_decision][prediction.decision],
        total_pages=total_pages,
    )


def bootstrap_interval(
    values: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = CONFIDENCE,
) -> tuple[float, float]:
    """Return a percentile bootstrap interval for the mean, with a fixed seed.

    Args:
        values: One value per case.
        resamples: Number of bootstrap draws.
        seed: Fixed PRNG seed for reproducibility.
        confidence: Two-sided confidence level in (0, 1).

    Returns:
        The lower and upper bounds at the requested confidence level.
    """
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    tail = (1 - confidence) / 2
    return means[int(tail * resamples)], means[int((1 - tail) * resamples) - 1]


def _proportion(flags: Sequence[bool]) -> dict[str, Any]:
    """Summarise pass/fail flags as a rate with a Wilson interval."""
    low, high = wilson(sum(flags), len(flags))
    return {"value": sum(flags) / len(flags), "n": len(flags), "low": low, "high": high}


def _mean(values: Sequence[float]) -> dict[str, Any]:
    """Summarise per-case values as a mean with a bootstrap interval."""
    low, high = bootstrap_interval(values)
    return {
        "value": statistics.fmean(values),
        "n": len(values),
        "low": low,
        "high": high,
    }


def _rate_metric(
    scores: Sequence[CaseScore], get: Callable[[CaseScore], float | None]
) -> dict[str, Any] | None:
    """Average a per-case rate over the cases where it is defined."""
    values = [v for s in scores if (v := get(s)) is not None]
    return _mean(values) if values else None


def summarise(scores: Sequence[CaseScore]) -> dict[str, Any]:
    """Aggregate per-case scores into the report's metrics.

    Args:
        scores: One score per case in the scored split.

    Returns:
        Metrics, confusion matrix, breakdowns and per-case results.
    """
    predicted = [s.prediction for s in scores if s.prediction is not None]
    has_retrieval = any(p.retrieved for p in predicted)
    has_deep_retrieval = any(
        len(p.retrieved) > DEEP_RETRIEVAL_THRESHOLD for p in predicted
    )
    has_retrieved_evidence = any(p.retrieved_evidence for p in predicted)
    has_evidence = any(p.cited_evidence for p in predicted)
    latencies = [p.latency_ms for p in predicted if p.latency_ms is not None]
    costs_usd = [p.cost_usd for p in predicted if p.cost_usd is not None]
    active_retrieval_ks = tuple(
        k
        for k in RETRIEVAL_K_VALUES
        if k <= DEEP_RETRIEVAL_THRESHOLD or has_deep_retrieval
    )

    metrics: dict[str, Any] = {
        "decision_accuracy": _proportion([s.decision_ok for s in scores]),
        "mean_decision_cost": _mean([s.cost for s in scores]),
        "version_accuracy": _proportion([s.version_ok for s in scores]),
        # Only cases that owe a payment: otherwise "no payment" would score free
        # marks for every system that never pays.
        "payment_accuracy": _proportion(
            [s.payment_ok for s in scores if s.case.additional_payment is not None]
        ),
        "escalation_rate": _proportion(
            [
                s.prediction is not None and s.prediction.decision == "Escalate"
                for s in scores
            ]
        ),
        "expected_escalation_rate": sum(
            s.case.expected_decision == "Escalate" for s in scores
        )
        / len(scores),
        "citation_precision": _rate_metric(scores, lambda s: s.citation_precision),
        "citation_recall": _mean([s.citation_recall for s in scores]),
    }
    cases = [s.case for s in scores]
    for k in active_retrieval_ks:
        metrics[f"recall@{k}_oracle_ceiling"] = oracle_ceiling(cases, k)
    if has_retrieval:
        for k in active_retrieval_ks:
            metrics[f"recall@{k}"] = _mean([s.recall_at[k] for s in scores])
        metrics["mrr"] = _mean([s.reciprocal_rank for s in scores])
    page_counts = [
        s.total_pages for s in scores if s.total_pages is not None and s.total_pages > 0
    ]
    if page_counts:
        for k in EVIDENCE_K_VALUES:
            metrics[f"evidence_recall@{k}_random_baseline"] = random_evidence_baseline(
                page_counts, k
            )
    if has_retrieved_evidence:
        for k in EVIDENCE_K_VALUES:
            metrics[f"evidence_recall@{k}"] = _mean(
                [s.evidence_recall_at[k] for s in scores]
            )
    if has_evidence:
        metrics["evidence_precision"] = _rate_metric(
            scores, lambda s: s.evidence_precision
        )
        metrics["evidence_recall"] = _mean([s.evidence_recall for s in scores])
    if len(latencies) >= 2:
        cuts = statistics.quantiles(latencies, n=LATENCY_QUANTILES, method="inclusive")
        metrics["latency_ms"] = {"p50": statistics.median(latencies), "p95": cuts[94]}
    if costs_usd:
        metrics["cost_usd_total"] = sum(costs_usd)

    confusion = {e: Counter[str]() for e in DECISIONS}
    for s in scores:
        confusion[s.case.expected_decision][
            s.prediction.decision if s.prediction else NO_PREDICTION
        ] += 1

    def accuracy_by(
        key: Callable[[CaseTuple], Sequence[str]],
    ) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[bool]] = {}
        for s in scores:
            for value in key(s.case):
                groups.setdefault(value, []).append(s.decision_ok)
        return {value: _proportion(flags) for value, flags in sorted(groups.items())}

    return {
        "metrics": metrics,
        "confusion": {e: dict(row) for e, row in confusion.items()},
        "decision_accuracy_by": {
            "product": accuracy_by(lambda c: [c.product]),
            "version": accuracy_by(lambda c: [c.version]),
            "difficulty": accuracy_by(lambda c: [c.difficulty]),
            "tag": accuracy_by(lambda c: list(c.tags)),
        },
        "cases": [
            {
                "case_id": s.case.case_id,
                "expected": s.case.expected_decision,
                "predicted": s.prediction.decision if s.prediction else None,
                "decision_ok": s.decision_ok,
                "version_ok": s.version_ok,
                "payment_ok": s.payment_ok,
                "cost": s.cost,
                "citation_recall": s.citation_recall,
                **(
                    {
                        **{f"recall@{k}": s.recall_at[k] for k in active_retrieval_ks},
                        "mrr": s.reciprocal_rank,
                    }
                    if has_retrieval
                    else {}
                ),
                **(
                    {
                        f"evidence_recall@{k}": s.evidence_recall_at[k]
                        for k in EVIDENCE_K_VALUES
                    }
                    if has_retrieved_evidence
                    else {}
                ),
            }
            for s in scores
        ],
    }


def _fmt(metric: dict[str, Any] | None, percent: bool = True) -> str:
    """Format a metric with its interval for the Markdown report."""
    if metric is None:
        return "n/a"
    if percent:
        return f"{metric['value']:.0%} ({metric['low']:.0%}-{metric['high']:.0%}, n={metric['n']})"
    return f"{metric['value']:.2f} ({metric['low']:.2f}-{metric['high']:.2f}, n={metric['n']})"


def markdown_report(result: dict[str, Any]) -> str:
    """Render the run result as Markdown.

    Args:
        result: The run result, as written to report.json.

    Returns:
        The report text.
    """
    m = result["metrics"]
    run = result["run"]
    lines = [
        f"# Eval run: {run['name']}",
        "",
        f"- Predictions: `{run['predictions']}` (sha256 {run['predictions_sha256'][:12]})",
        f"- Split: {run['split']} ({run['cases']} cases, {run['missing']} without a prediction)",
        f"- Split digests: {', '.join(f'{k} {v[:12]}' for k, v in run['digests'].items())}",
        f"- Scored at: {run['scored_at']}",
        "",
        "## Metrics (95% intervals)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Decision accuracy | {_fmt(m['decision_accuracy'])} |",
        f"| Mean decision cost (0 best) | {_fmt(m['mean_decision_cost'], percent=False)} |",
        f"| Version accuracy | {_fmt(m['version_accuracy'])} |",
        f"| Payment accuracy (cases owed a payment) | {_fmt(m['payment_accuracy'])} |",
        f"| Escalation rate (expected {m['expected_escalation_rate']:.0%}) | {_fmt(m['escalation_rate'])} |",
        f"| Citation precision | {_fmt(m['citation_precision'])} |",
        f"| Citation recall | {_fmt(m['citation_recall'])} |",
    ]
    for k in RETRIEVAL_K_VALUES:
        if k <= DEEP_RETRIEVAL_THRESHOLD or f"recall@{k}" in m:
            lines.append(f"| Recall@{k} | {_fmt(m.get(f'recall@{k}'))} |")
    ceiling_ks = [k for k in RETRIEVAL_K_VALUES if f"recall@{k}_oracle_ceiling" in m]
    if ceiling_ks:
        labels = " / ".join(
            f"recall@{k}" if idx == 0 else f"@{k}" for idx, k in enumerate(ceiling_ks)
        )
        values = " / ".join(
            f"{m[f'recall@{k}_oracle_ceiling']:.0%}" for k in ceiling_ks
        )
        lines.append(f"| Oracle ceiling ({labels}) | {values} |")
    lines.append(f"| MRR | {_fmt(m.get('mrr'), percent=False)} |")
    for k in EVIDENCE_K_VALUES:
        baseline = m.get(f"evidence_recall@{k}_random_baseline")
        if baseline is not None:
            label = f"Evidence recall@{k} (random-order baseline {baseline:.0%})"
        else:
            label = f"Evidence recall@{k}"
        lines.append(f"| {label} | {_fmt(m.get(f'evidence_recall@{k}'))} |")
    lines += [
        f"| Evidence precision | {_fmt(m.get('evidence_precision'))} |",
        f"| Evidence recall | {_fmt(m.get('evidence_recall'))} |",
    ]
    if "latency_ms" in m:
        lines.append(
            f"| Latency p50 / p95 | {m['latency_ms']['p50']:.0f} / {m['latency_ms']['p95']:.0f} ms |"
        )
    if "cost_usd_total" in m:
        lines.append(f"| Model cost | ${m['cost_usd_total']:.4f} |")

    columns = [*DECISIONS, NO_PREDICTION]
    lines += [
        "",
        "## Confusion matrix (rows: expected, columns: predicted)",
        "",
        "| Expected | " + " | ".join(columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for expected, row in result["confusion"].items():
        lines.append(
            f"| {expected} | " + " | ".join(str(row.get(c, 0)) for c in columns) + " |"
        )

    lines += ["", "## Decision accuracy by group", ""]
    for group, values in result["decision_accuracy_by"].items():
        lines.append(
            f"- {group}: " + "; ".join(f"{k} {_fmt(v)}" for k, v in values.items())
        )

    lines += [
        "",
        "## Cases",
        "",
        "| Case | Expected | Predicted | Decision | Payment | Cost |",
        "|---|---|---|---|---|---|",
    ]
    for c in result["cases"]:
        mark = "ok" if c["decision_ok"] else "WRONG"
        pay = "ok" if c["payment_ok"] else "wrong"
        lines.append(
            f"| {c['case_id']} | {c['expected']} | {c['predicted'] or NO_PREDICTION} | {mark} | {pay} | {c['cost']:g} |"
        )
    return "\n".join(lines) + "\n"


def _check_frozen(split: SplitChoice) -> dict[str, str]:
    """Refuse to score a split whose files changed since it was frozen.

    Returns:
        The frozen digests, to record in the report.

    Raises:
        ValueError: If the scored split, the references or the schema changed.
    """
    frozen = load_frozen()
    scopes = {"dev", "test"} if split == "all" else {split}
    blocking = [
        c
        for c in differences(frozen, fingerprint())
        if c.scope in scopes | {"references", "schema"}
    ]
    if blocking:
        lines = "\n".join(f"  {c}" for c in blocking)
        raise ValueError(
            f"the golden set changed since it was frozen:\n{lines}\nrun: uv run python -m evals.split verify"
        )
    return {
        key: frozen[key] for key in ("dev_digest", "test_digest", "references_digest")
    }


def _log_test_run(run: dict[str, Any], accuracy: dict[str, Any]) -> None:
    """Append a scored test run to the test-run log, so every look at test is on record."""
    if not TEST_LOG.exists():
        TEST_LOG.parent.mkdir(parents=True, exist_ok=True)
        TEST_LOG.write_text(
            "# Test-split runs\n\nEvery scoring of the test split is logged here. Do not tune on these results.\n\n"
            "| Scored at | Name | Predictions sha256 | Test digest | Decision accuracy |\n|---|---|---|---|---|\n",
            encoding="utf-8",
        )
    row = (
        f"| {run['scored_at']} | {run['name']} | {run['predictions_sha256'][:12]} | "
        f"{run['digests']['test_digest'][:12]} | {accuracy['value']:.0%} (n={accuracy['n']}) |\n"
    )
    with TEST_LOG.open("a", encoding="utf-8") as log:
        log.write(row)


def run(predictions_path: Path, split: SplitChoice, name: str) -> Path:
    """Score a predictions file on a split and write report.json and report.md.

    Args:
        predictions_path: The JSON Lines predictions file.
        split: dev, test or all.
        name: The run's name; the report goes to evals/reports/runs/<name>/.

    Returns:
        The directory the report was written to.

    Raises:
        FileNotFoundError: If a needed file is missing.
        ValueError: If the predictions are invalid, name unknown cases, or the
            golden set changed since it was frozen.
    """
    digests = _check_frozen(split)
    cases = [
        c
        for c in sorted(load_cases(), key=lambda c: c.case_id)
        if split == "all" or c.split == split
    ]
    predictions = load_predictions(predictions_path)
    unknown = sorted(set(predictions) - {c.case_id for c in load_cases()})
    if unknown:
        raise ValueError(f"{predictions_path}: unknown case IDs {', '.join(unknown)}")
    costs = load_costs()

    scores = []
    for case in cases:
        content = load_content(case.case_id)
        evidence = {(e.doc_id, e.page) for e in content.evidence}
        total_pages = sum(len(doc.pages) for doc in content.documents)
        scores.append(
            score_case(
                case,
                predictions.get(case.case_id),
                evidence,
                costs,
                total_pages=total_pages,
            )
        )

    result = summarise(scores)
    result["run"] = {
        "name": name,
        "predictions": predictions_path.as_posix(),
        "predictions_sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        "split": split,
        "cases": len(cases),
        "missing": sum(s.prediction is None for s in scores),
        "digests": digests,
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out = RUNS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (out / "report.md").write_text(markdown_report(result), encoding="utf-8")
    if split in ("test", "all"):
        _log_test_run(result["run"], result["metrics"]["decision_accuracy"])
    return out


def main() -> None:
    """Parse the command line and run the scoring."""
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description="Score a system's predictions against the golden set.",
    )
    parser.add_argument(
        "predictions", type=Path, help="JSON Lines file, one prediction per case"
    )
    parser.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    parser.add_argument(
        "--name", help="report folder name (default: <predictions stem>-<split>)"
    )
    args = parser.parse_args()
    split: SplitChoice = args.split
    name: str = args.name or f"{args.predictions.stem}-{split}"
    try:
        out = run(args.predictions, split, name)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
