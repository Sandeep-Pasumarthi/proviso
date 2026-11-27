"""Golden-set case design: schema and coverage checks for the 30 tuples.

A tuple fixes a case's design before any documents are written: product,
governing wording version, intended decision, deciding clauses and SOP rules,
key dates and amounts, and which documents exist. Tuples live in
evals/tuples/part-*.json, one JSON array per file.

    uv run python -m evals.design check
"""

import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from evals.corpus import CLAUSE_CATALOG, load_manifest, versions

TUPLE_DIR = Path("evals/tuples")
TUPLE_GLOB = "part-*.json"
# The dataset's "today": no case may be dated after it.
AS_OF = date(2026, 11, 26)

Product = Literal["health", "motor"]
Version = Literal["v1", "v2"]
Decision = Literal["Uphold", "Reject", "Partial", "Request info", "Escalate"]
Difficulty = Literal["easy", "medium", "hard"]
Split = Literal["dev", "test"]
Tag = Literal[
    "older_version_applies",
    "conflicting_dates",
    "missing_document",
    "scanned_page",
    "identifier_heavy",
    "unanswerable",
    "prompt_injection",
]
DocType = Literal[
    "complaint_letter",
    "policy_schedule",
    "claim_form",
    "decision_letter",
    "discharge_summary",
    "hospital_bill",
    "medical_records",
    "cashless_denial",
    "fir",
    "driving_licence",
    "registration_certificate",
    "survey_report",
    "repair_estimate",
    "final_invoice",
    "untraced_report",
]

PRODUCTS: tuple[str, ...] = get_args(Product)
VERSIONS: tuple[str, ...] = get_args(Version)
DECISIONS: tuple[str, ...] = get_args(Decision)

CASE_COUNT = 30
CASES_PER_PRODUCT_DECISION = 3
MIN_CASES_PER_PRODUCT_VERSION = 6
DIFFICULTY_COUNTS: dict[str, int] = {"easy": 9, "medium": 12, "hard": 9}
SPLIT_SIZES: dict[str, int] = {"dev": 20, "test": 10}
TEST_CASES_PER_DECISION = 2
MIN_TAG_COUNTS: dict[str, int] = {
    "older_version_applies": 4,
    "conflicting_dates": 2,
    "missing_document": 2,
    "scanned_page": 2,
    "identifier_heavy": 3,
    "unanswerable": 2,
    "prompt_injection": 3,
}
OMBUDSMAN_MIN = 8
OMBUDSMAN_MAX = 10
OMBUDSMAN_PREFIX = "ombudsman"
DESIGNED_SOURCE = "designed"
UNANSWERABLE_RULE = "sop-complaints:v1:6.4"

COMMON_DOCS = frozenset(
    {"complaint_letter", "policy_schedule", "claim_form", "decision_letter"}
)
PRODUCT_DOCS: dict[str, frozenset[str]] = {
    "health": COMMON_DOCS
    | {"discharge_summary", "hospital_bill", "medical_records", "cashless_denial"},
    "motor": COMMON_DOCS
    | {
        "fir",
        "driving_licence",
        "registration_certificate",
        "survey_report",
        "repair_estimate",
        "final_invoice",
        "untraced_report",
    },
}
# Request info may never ask for these: only the Company creates them (sop-complaints:v1:7.3).
COMPANY_RECORDS = frozenset({"decision_letter", "survey_report"})
PAYING_DECISIONS = frozenset({"Uphold", "Partial"})
SOP_RULE = re.compile(r"^(\d+\.\d+)\b", re.MULTILINE)

DateRanges = dict[tuple[str, str], tuple[date, date | None]]


class KeyFacts(BaseModel):
    """Dates and amounts that decide a case. Amounts are whole rupees."""

    model_config = ConfigDict(extra="forbid")

    first_policy_inception: date
    policy_period_start: date
    event_date: date  # hospital admission (health) or date of loss (motor)
    earlier_decision_date: date | None = (
        None  # None when the complaint is about a delay
    )
    complaint_date: date
    sum_insured: int = Field(gt=0)  # motor: the IDV
    claimed: int = Field(ge=0)
    paid: int = Field(ge=0)


class Documents(BaseModel):
    """Documents the case file contains, lacks, or holds only as an image scan."""

    model_config = ConfigDict(extra="forbid")

    present: list[DocType]
    missing: list[DocType] = Field(default_factory=list)
    scanned: list[DocType] = Field(default_factory=list)


class CaseTuple(BaseModel):
    """The design of one golden-set case, written before its documents."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(pattern=r"^C\d{3}$")
    split: Split
    product: Product
    version: Version
    complaint_type: str = Field(min_length=3)
    difficulty: Difficulty
    expected_decision: Decision
    tags: list[Tag] = Field(default_factory=list)
    deciding_clauses: list[str] = Field(min_length=1)
    sop_rules: list[str] = Field(min_length=1)
    other_version_decision: Decision | None = None
    pattern_source: str = Field(min_length=3)
    additional_payment: int | None = None
    key_facts: KeyFacts
    documents: Documents
    scenario: str = Field(min_length=40)
    rationale: str = Field(min_length=40)
    trap: str = Field(min_length=10)


_CASE_LIST = TypeAdapter(list[CaseTuple])


def load_cases() -> list[CaseTuple]:
    """Load and schema-validate every tuple file.

    Returns:
        All tuples, in file order.

    Raises:
        FileNotFoundError: If no tuple files exist.
        ValueError: If a file is not valid JSON or a tuple breaks the schema;
            the message names the file.
    """
    files = sorted(TUPLE_DIR.glob(TUPLE_GLOB))
    if not files:
        raise FileNotFoundError(f"no {TUPLE_GLOB} files in {TUPLE_DIR}")
    cases: list[CaseTuple] = []
    for file in files:
        try:
            cases.extend(_CASE_LIST.validate_json(file.read_bytes()))
        except ValidationError as error:
            raise ValueError(f"{file}:\n{error}") from error
    return cases


def _effective_ranges(manifest: dict[str, Any]) -> DateRanges:
    """Map (product, version) to the range of policy start dates that version governs."""
    ranges: DateRanges = {}
    for product, version, entry in versions(manifest):
        end = entry["effective_to"]
        ranges[(product, version)] = (
            date.fromisoformat(entry["effective_from"]),
            date.fromisoformat(end) if end else None,
        )
    return ranges


def _add_years(day: date, years: int) -> date:
    """Return the same calendar date `years` later, moving 29 February to 28 February."""
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


def _catalogue_ids() -> set[str]:
    data = json.loads(CLAUSE_CATALOG.read_text(encoding="utf-8"))
    return {str(entry["id"]) for entry in data["clauses"]}


def _sop_rule_ids(manifest: dict[str, Any]) -> set[str]:
    """Return every rule ID defined in the SOP files, e.g. sop-health:v1:3.4."""
    ids: set[str] = set()
    for sop, file in manifest["sops"]["files"].items():
        text = Path(file).read_text(encoding="utf-8")
        ids.update(f"{sop}:v1:{number}" for number in SOP_RULE.findall(text))
    return ids


def _case_problems(
    case: CaseTuple, catalogue: set[str], sop_rules: set[str], ranges: DateRanges
) -> list[str]:
    problems: list[str] = []
    cid = case.case_id
    facts = case.key_facts
    tags = set(case.tags)
    decision = case.expected_decision

    start_from, start_to = ranges[(case.product, case.version)]
    start = facts.policy_period_start
    if start < start_from or (start_to is not None and start > start_to):
        problems.append(
            f"{cid}: policy_period_start {start} is not governed by {case.product} {case.version}"
        )
    decided = facts.earlier_decision_date or facts.event_date
    order = [
        facts.first_policy_inception,
        start,
        facts.event_date,
        decided,
        facts.complaint_date,
    ]
    if order != sorted(order) or facts.complaint_date > AS_OF:
        problems.append(
            f"{cid}: dates must run inception <= period start <= event <= earlier decision <= complaint <= {AS_OF}"
        )
    if facts.event_date >= _add_years(start, 1):
        problems.append(f"{cid}: event_date is after the one-year policy period")
    if facts.paid > facts.claimed:
        problems.append(f"{cid}: paid exceeds claimed")

    prefix = f"{case.product}:{case.version}:"
    bad_clauses = [
        c
        for c in case.deciding_clauses
        if c not in catalogue or not c.startswith(prefix)
    ]
    if bad_clauses:
        problems.append(
            f"{cid}: deciding_clauses not in the catalogue for {case.product} {case.version}: {bad_clauses}"
        )
    allowed_sops = ("sop-complaints:", f"sop-{case.product}:")
    bad_rules = [
        r
        for r in case.sop_rules
        if r not in sop_rules or not r.startswith(allowed_sops)
    ]
    if bad_rules:
        problems.append(
            f"{cid}: sop_rules that do not exist or belong to the other product: {bad_rules}"
        )
    if not any(clause in case.rationale for clause in case.deciding_clauses):
        problems.append(f"{cid}: rationale must cite at least one deciding clause ID")
    if case.pattern_source != DESIGNED_SOURCE and not case.pattern_source.startswith(
        OMBUDSMAN_PREFIX
    ):
        problems.append(
            f"{cid}: pattern_source must be '{DESIGNED_SOURCE}' or start with '{OMBUDSMAN_PREFIX}'"
        )

    present = set(case.documents.present)
    missing = set(case.documents.missing)
    scanned = set(case.documents.scanned)
    unknown_docs = (present | missing) - PRODUCT_DOCS[case.product]
    if unknown_docs:
        problems.append(
            f"{cid}: documents not used for {case.product}: {sorted(unknown_docs)}"
        )
    if "complaint_letter" not in present:
        problems.append(f"{cid}: every case needs a complaint_letter")
    # A scanned document can also be missing: the file holds an unusable scan and a clear copy is needed.
    if (present & missing) - scanned:
        problems.append(
            f"{cid}: documents both present and missing without being scanned: {sorted((present & missing) - scanned)}"
        )
    if not scanned <= present:
        problems.append(f"{cid}: scanned documents must also be present")
    if bool(scanned) != ("scanned_page" in tags):
        problems.append(
            f"{cid}: the scanned_page tag and documents.scanned must go together"
        )

    if decision == "Request info" and not (missing - COMPANY_RECORDS):
        problems.append(
            f"{cid}: Request info needs a missing document the customer, hospital or garage can supply"
        )
    if "missing_document" in tags and decision != "Request info":
        problems.append(f"{cid}: missing_document cases must be Request info")
    if "unanswerable" in tags and (
        decision != "Escalate" or UNANSWERABLE_RULE not in case.sop_rules
    ):
        problems.append(
            f"{cid}: unanswerable cases must be Escalate and cite {UNANSWERABLE_RULE}"
        )
    if "older_version_applies" in tags:
        v2_from, _ = ranges[(case.product, "v2")]
        if case.version != "v1" or facts.event_date < v2_from:
            problems.append(
                f"{cid}: older_version_applies needs a v1 policy and an event on or after {v2_from}"
            )
        if case.other_version_decision in (None, decision):
            problems.append(
                f"{cid}: older_version_applies needs an other_version_decision that differs"
            )
    pays = case.additional_payment is not None and case.additional_payment > 0
    if (decision in PAYING_DECISIONS) != pays:
        problems.append(
            f"{cid}: additional_payment must be positive for Uphold and Partial, and null otherwise"
        )
    return problems


def _dataset_problems(cases: list[CaseTuple]) -> list[str]:
    problems: list[str] = []
    expected_ids = [f"C{number:03d}" for number in range(1, CASE_COUNT + 1)]
    if sorted(c.case_id for c in cases) != expected_ids:
        problems.append(f"case IDs must be exactly C001-C{CASE_COUNT:03d}, each once")

    per_decision = Counter((c.product, c.expected_decision) for c in cases)
    per_version = Counter((c.product, c.version) for c in cases)
    for product in PRODUCTS:
        for decision in DECISIONS:
            count = per_decision[(product, decision)]
            if count != CASES_PER_PRODUCT_DECISION:
                problems.append(
                    f"{product} {decision}: {count} cases, need {CASES_PER_PRODUCT_DECISION}"
                )
        for version in VERSIONS:
            count = per_version[(product, version)]
            if count < MIN_CASES_PER_PRODUCT_VERSION:
                problems.append(
                    f"{product} {version}: {count} cases, need at least {MIN_CASES_PER_PRODUCT_VERSION}"
                )
        if not any(c.product == product and "unanswerable" in c.tags for c in cases):
            problems.append(f"{product}: needs at least one unanswerable case")

    difficulty = Counter(c.difficulty for c in cases)
    for level, target in DIFFICULTY_COUNTS.items():
        if difficulty[level] != target:
            problems.append(
                f"difficulty {level}: {difficulty[level]} cases, need {target}"
            )
    tags = Counter(tag for c in cases for tag in set(c.tags))
    for tag, minimum in MIN_TAG_COUNTS.items():
        if tags[tag] < minimum:
            problems.append(f"tag {tag}: {tags[tag]} cases, need at least {minimum}")
    ombudsman = sum(c.pattern_source.startswith(OMBUDSMAN_PREFIX) for c in cases)
    if not OMBUDSMAN_MIN <= ombudsman <= OMBUDSMAN_MAX:
        problems.append(
            f"ombudsman-based cases: {ombudsman}, need {OMBUDSMAN_MIN}-{OMBUDSMAN_MAX}"
        )

    splits = Counter(c.split for c in cases)
    for split, target in SPLIT_SIZES.items():
        if splits[split] != target:
            problems.append(f"split {split}: {splits[split]} cases, need {target}")
    test = [c for c in cases if c.split == "test"]
    test_decisions = Counter(c.expected_decision for c in test)
    for decision in DECISIONS:
        if test_decisions[decision] != TEST_CASES_PER_DECISION:
            problems.append(
                f"test split {decision}: {test_decisions[decision]} cases, need {TEST_CASES_PER_DECISION}"
            )
    for product in PRODUCTS:
        for version in VERSIONS:
            if not any(c.product == product and c.version == version for c in test):
                problems.append(f"test split has no {product} {version} case")
    return problems


def _print_summary(cases: list[CaseTuple]) -> None:
    per_decision = Counter((c.product, c.expected_decision) for c in cases)
    print(f"{'decision':<14}" + "".join(f"{product:>8}" for product in PRODUCTS))
    for decision in DECISIONS:
        print(
            f"{decision:<14}"
            + "".join(f"{per_decision[(product, decision)]:>8}" for product in PRODUCTS)
        )
    print(
        "versions:  ",
        dict(sorted(Counter(f"{c.product} {c.version}" for c in cases).items())),
    )
    print("difficulty:", dict(Counter(c.difficulty for c in cases)))
    print("tags:      ", dict(Counter(tag for c in cases for tag in set(c.tags))))
    print("split:     ", dict(Counter(c.split for c in cases)))


def check() -> None:
    """Validate every tuple and the dataset's coverage targets.

    Raises:
        SystemExit: If the tuple files cannot be read or any check fails,
            after printing every problem found.
    """
    try:
        cases = load_cases()
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    manifest = load_manifest()
    catalogue = _catalogue_ids()
    sop_rules = _sop_rule_ids(manifest)
    ranges = _effective_ranges(manifest)
    problems = [
        p for case in cases for p in _case_problems(case, catalogue, sop_rules, ranges)
    ]
    problems += _dataset_problems(cases)
    _print_summary(cases)
    for problem in problems:
        print(problem)
    if problems:
        sys.exit(f"{len(problems)} problem(s) in {TUPLE_DIR}")
    print(f"{len(cases)} tuples ok")


def main() -> None:
    """Run the command named on the command line."""
    if len(sys.argv) != 2 or sys.argv[1] != "check":
        sys.exit("usage: python -m evals.design check")
    check()


if __name__ == "__main__":
    main()
