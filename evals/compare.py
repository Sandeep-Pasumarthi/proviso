"""Step 7: compare Astra's blind labels with the designed labels.

    uv run python -m evals.compare

reads evals/labels/astra.txt (one LABEL line per case, in the format that
evals/prompts/blind-label.md asks for), checks that every cited ID exists, and
compares each case with its tuple on version, decision, payment and deciding
clauses. It prints agreement with 95% Wilson intervals and every disagreement
to adjudicate, and writes the same report to evals/reports/astra-agreement.md.
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from evals.corpus import load_manifest
from evals.design import (
    CaseTuple,
    Decision,
    Version,
    _catalogue_ids,  # pyright: ignore[reportPrivateUsage]
    _sop_rule_ids,  # pyright: ignore[reportPrivateUsage]
    load_cases,
)

LABELS_FILE = Path("evals/labels/astra.txt")
REPORT_FILE = Path("evals/reports/astra-agreement.md")
LINE_PREFIX = "LABEL"
FIELDS = ("version", "decision", "payment", "clauses", "sops", "confidence", "reason")
NONE = "none"
Z_95 = 1.96

Confidence = Literal["high", "medium", "low"]


class Label(BaseModel):
    """One blind label, as parsed from a LABEL line."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    version: Version | Literal["unknown"]
    decision: Decision
    payment: int | None
    clauses: list[str]
    sops: list[str]
    confidence: Confidence
    reason: str


@dataclass(frozen=True)
class CaseResult:
    """How one label compares with its tuple."""

    case: CaseTuple
    label: Label
    missing_clauses: list[str]
    extra_clauses: list[str]
    sop_recall: float

    @property
    def version_ok(self) -> bool:
        """Return True if the label names the tuple's version."""
        return self.label.version == self.case.version

    @property
    def decision_ok(self) -> bool:
        """Return True if the label reaches the tuple's decision."""
        return self.label.decision == self.case.expected_decision

    @property
    def payment_ok(self) -> bool:
        """Return True if the label's payment equals the tuple's additional payment."""
        return self.label.payment == self.case.additional_payment

    @property
    def clauses_ok(self) -> bool:
        """Return True if every deciding clause is cited."""
        return not self.missing_clauses

    @property
    def agrees(self) -> bool:
        """Return True if the label agrees on every compared field."""
        return (
            self.version_ok and self.decision_ok and self.payment_ok and self.clauses_ok
        )


def _ids(value: str) -> list[str]:
    """Split a comma-separated ID list; "none" means no IDs."""
    if value.strip().lower() == NONE:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _payment(value: str) -> int | None:
    """Parse a payment in whole rupees; "none" means no payment."""
    value = value.strip().lower()
    if value == NONE:
        return None
    digits = value.replace(",", "")
    if not digits.isdigit():
        raise ValueError(f"payment must be whole rupees or none, got {value!r}")
    return int(digits)


def parse_line(line: str) -> Label:
    """Parse one LABEL line.

    Args:
        line: A line in the blind-label format, e.g.
            "LABEL | C001 | version=v2 | decision=Uphold | ... | reason=...".

    Returns:
        The parsed label.

    Raises:
        ValueError: If the line does not follow the format.
    """
    # The reason comes last, so any stray "|" inside it stays part of the reason.
    parts = [part.strip() for part in line.split("|", len(FIELDS) + 1)]
    if len(parts) != len(FIELDS) + 2 or parts[0] != LINE_PREFIX:
        raise ValueError(f"expected {LINE_PREFIX} | <case ID> | {' | '.join(FIELDS)}")
    values: dict[str, str] = {}
    for field, part in zip(FIELDS, parts[2:], strict=True):
        key, sep, value = part.partition("=")
        if not sep or key.strip() != field:
            raise ValueError(f"expected {field}=..., got {part[:40]!r}")
        values[field] = value.strip()
    try:
        return Label.model_validate(
            {
                "case_id": parts[1],
                "version": values["version"],
                "decision": values["decision"],
                "payment": _payment(values["payment"]),
                "clauses": _ids(values["clauses"]),
                "sops": _ids(values["sops"]),
                "confidence": values["confidence"].lower(),
                "reason": values["reason"],
            }
        )
    except ValidationError as error:
        raise ValueError(str(error)) from error


def load_labels(path: Path = LABELS_FILE) -> dict[str, Label]:
    """Load every label in the labels file.

    Args:
        path: The labels file; blank lines are ignored.

    Returns:
        Labels by case ID.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a line is malformed or a case is labelled twice; the
            message names the line.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    labels: dict[str, Label] = {}
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            label = parse_line(line)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
        if label.case_id in labels:
            raise ValueError(f"{path}:{number}: {label.case_id} is labelled twice")
        labels[label.case_id] = label
    return labels


def covers(expected: str, cited: str) -> bool:
    """Return True if a cited ID equals the expected ID or sits below it in the path."""
    return cited == expected or cited.startswith(f"{expected}.")


def compare_case(case: CaseTuple, label: Label) -> CaseResult:
    """Compare one label with its tuple.

    Args:
        case: The designed tuple.
        label: Astra's label for the same case.

    Returns:
        The comparison.
    """
    missing = [
        e for e in case.deciding_clauses if not any(covers(e, c) for c in label.clauses)
    ]
    extra = [
        c for c in label.clauses if not any(covers(e, c) for e in case.deciding_clauses)
    ]
    cited_sops = set(label.sops)
    sop_recall = sum(rule in cited_sops for rule in case.sop_rules) / len(
        case.sop_rules
    )
    return CaseResult(case, label, missing, extra, sop_recall)


def wilson(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Return the Wilson score interval for a proportion.

    Args:
        successes: Number of agreeing cases.
        total: Number of cases compared.
        z: Normal quantile for the interval's confidence level.

    Returns:
        The lower and upper bounds, between 0 and 1.
    """
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(successes: int, total: int) -> str:
    """Format a count with its percentage and 95% interval."""
    low, high = wilson(successes, total)
    pct = 100 * successes / total if total else 0.0
    return f"{successes}/{total} ({pct:.0f}%, 95% CI {100 * low:.0f}-{100 * high:.0f}%)"


def _invalid_ids(labels: dict[str, Label], cases: dict[str, CaseTuple]) -> list[str]:
    """List cited IDs that are not in the catalogue or the SOPs, or belong to another product."""
    catalogue = _catalogue_ids()
    rules = _sop_rule_ids(load_manifest())
    problems: list[str] = []
    for case_id, label in labels.items():
        product = cases[case_id].product if case_id in cases else ""
        bad = [
            c
            for c in label.clauses
            if c not in catalogue or not c.startswith(f"{product}:")
        ]
        bad += [
            r
            for r in label.sops
            if r not in rules
            or not r.startswith(("sop-complaints:", f"sop-{product}:"))
        ]
        if bad:
            problems.append(f"{case_id}: {', '.join(bad)}")
    return problems


def report(results: list[CaseResult], unlabelled: list[str], invalid: list[str]) -> str:
    """Build the agreement report as Markdown.

    Args:
        results: One comparison per labelled case.
        unlabelled: Case IDs with no label.
        invalid: Cited IDs that do not exist, by case.

    Returns:
        The report text.
    """
    n = len(results)
    lines = [
        "# Astra blind labels vs designed labels",
        "",
        f"Labels: {LABELS_FILE}. Cases compared: {n}.",
        "",
        "| Field | Agreement |",
        "|---|---|",
        f"| Version | {_rate(sum(r.version_ok for r in results), n)} |",
        f"| Decision | {_rate(sum(r.decision_ok for r in results), n)} |",
        f"| Payment | {_rate(sum(r.payment_ok for r in results), n)} |",
        f"| All deciding clauses cited | {_rate(sum(r.clauses_ok for r in results), n)} |",
        f"| All four | {_rate(sum(r.agrees for r in results), n)} |",
        "",
    ]
    if n:
        mean_sop = sum(r.sop_recall for r in results) / n
        lines += [
            f"Mean share of the tuple's SOP rules cited (information only): {mean_sop:.0%}.",
            "",
        ]

    lines += ["## Decision agreement by difficulty", ""]
    for difficulty in ("easy", "medium", "hard"):
        group = [r for r in results if r.case.difficulty == difficulty]
        if group:
            lines.append(
                f"- {difficulty}: {_rate(sum(r.decision_ok for r in group), len(group))}"
            )
    lines.append("")

    wrong = [r for r in results if not r.decision_ok]
    if wrong:
        lines += ["## Decision disagreements (designed -> Astra)", ""]
        lines += [
            f"- {r.case.case_id}: {r.case.expected_decision} -> {r.label.decision}"
            for r in wrong
        ]
        lines.append("")
    if unlabelled:
        lines += ["## Cases with no label", "", ", ".join(unlabelled), ""]
    if invalid:
        lines += [
            "## Cited IDs that do not exist",
            "",
            *(f"- {p}" for p in invalid),
            "",
        ]

    lines += ["## Cases to adjudicate", ""]
    disputed = [r for r in results if not r.agrees]
    if not disputed:
        lines.append("None.")
    for r in disputed:
        case, label = r.case, r.label
        lines.append(
            f"### {case.case_id} ({case.difficulty}, Astra confidence {label.confidence})"
        )
        if not r.version_ok:
            lines.append(f"- Version: designed {case.version}, Astra {label.version}")
        if not r.decision_ok:
            lines.append(
                f"- Decision: designed {case.expected_decision}, Astra {label.decision}"
            )
        if not r.payment_ok:
            lines.append(
                f"- Payment: designed {case.additional_payment}, Astra {label.payment}"
            )
        if r.missing_clauses:
            lines.append(
                f"- Deciding clauses Astra did not cite: {', '.join(r.missing_clauses)}"
            )
        if r.extra_clauses:
            lines.append(f"- Clauses only Astra cited: {', '.join(r.extra_clauses)}")
        lines += [f"- Astra's reason: {label.reason}", ""]
    return "\n".join(lines).rstrip() + "\n"


def compare() -> None:
    """Compare every label with its tuple, print the report and write it to disk."""
    cases = {case.case_id: case for case in load_cases()}
    labels = load_labels()
    unknown = sorted(set(labels) - set(cases))
    if unknown:
        raise ValueError(
            f"{LABELS_FILE} labels cases with no tuple: {', '.join(unknown)}"
        )
    results = [compare_case(cases[cid], labels[cid]) for cid in sorted(labels)]
    unlabelled = sorted(set(cases) - set(labels))
    text = report(results, unlabelled, _invalid_ids(labels, cases))
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(text, encoding="utf-8")
    print(text)
    print(f"written to {REPORT_FILE}")


def main() -> None:
    """Run the comparison."""
    if len(sys.argv) != 1:
        sys.exit("usage: python -m evals.compare")
    try:
        compare()
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
