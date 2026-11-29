"""Golden-set case content: schema and checks for evals/cases/<case_id>/content.json.

Each case's documents are written to fit its tuple (evals/design.py). This module
checks the content against the schema and the tuple: the right documents exist,
dates and amounts match the tuple's key facts, identifiers are consistent, no real
insurer is named, pages fit on one rendered page, and the realism and
prompt-injection targets are met. render.py (Step 8) turns the content into PDFs.

    uv run python -m evals.content check              all 30 cases plus the dataset targets
    uv run python -m evals.content check C001 C002    only these cases
"""

import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from evals.design import PAYING_DECISIONS, PRODUCT_DOCS, CaseTuple, DocType, load_cases

CASES_DIR = Path("evals/cases")
CONTENT_FILE = "content.json"

MAX_PAGE_WORDS = 400
MAX_TABLE_ROWS = 25
MAX_DISTRACTORS = 2
MIN_IDENTIFIER_DOCS = 2
MIN_MESSY_CASES = 10
MIN_MULTI_ISSUE_CASES = 2
MIN_DISTRACTOR_CASES = 3
INJECTION_TAG = "prompt_injection"
MESSY_FEATURES = frozenset(
    {"hinglish", "emotional", "irrelevant_grievance", "misquoted_clause"}
)
TEXT_BLOCKS = frozenset({"heading", "paragraph", "signature", "note"})

REAL_INSURERS = re.compile(
    r"\b(?:SBI General|ICICI Lombard|HDFC ERGO|Bajaj Allianz|Bajaj General|Star Health|"
    r"New India Assurance|United India Insurance|National Insurance Company|Oriental Insurance|"
    r"Niva Bupa|Care Health|Tata AIG|Reliance General|Acko)\b",
    re.IGNORECASE,
)
REAL_UIN = re.compile(
    r"\b(?:[A-Z]{3}HL[IG]P\d{5}V\d{6}|IRDAN\d{3}[A-Z]{2}\d{4}V\d{8})\b"
)

BlockKind = Literal["heading", "paragraph", "fields", "table", "signature", "note"]
Realism = Literal[
    "hinglish",
    "emotional",
    "irrelevant_grievance",
    "misquoted_clause",
    "multi_issue",
    "distractor_document",
]


class Block(BaseModel):
    """One element of a page: text, label-value fields, or a table."""

    model_config = ConfigDict(extra="forbid")

    kind: BlockKind
    text: str | None = None
    columns: list[str] | None = None
    rows: list[list[str]] | None = None

    @model_validator(mode="after")
    def check_shape(self) -> Self:
        """Ensure each kind of block carries exactly the parts it needs.

        Raises:
            ValueError: If the block's parts do not match its kind.
        """
        if self.kind in TEXT_BLOCKS:
            if not self.text or self.columns is not None or self.rows is not None:
                raise ValueError(f"a {self.kind} block needs text and nothing else")
        elif self.kind == "fields":
            if not self.rows or self.columns is not None or self.text is not None:
                raise ValueError("a fields block needs rows and nothing else")
            if any(len(row) != 2 for row in self.rows):
                raise ValueError("every fields row must be [label, value]")
        else:
            if not self.columns or not self.rows or self.text is not None:
                raise ValueError("a table block needs columns and rows")
            if any(len(row) != len(self.columns) for row in self.rows):
                raise ValueError("every table row must have one cell per column")
        return self

    def plain_text(self) -> str:
        """Return all of the block's text as one string, for searching."""
        cells = [cell for row in self.rows or [] for cell in row]
        return " ".join([self.text or "", *(self.columns or []), *cells])


class Page(BaseModel):
    """One rendered page."""

    model_config = ConfigDict(extra="forbid")

    blocks: list[Block] = Field(min_length=1)


class Document(BaseModel):
    """One document in the case file, as the renderer will lay it out."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(pattern=r"^C\d{3}-D\d{2}$")
    type: DocType
    role: Literal["evidence", "distractor"]
    title: str = Field(min_length=3)
    issued_on: date
    issuer: str = Field(min_length=3)
    scanned: bool = False
    pages: list[Page] = Field(min_length=1)

    def plain_text(self) -> str:
        """Return all text in the document as one string, for searching."""
        return " ".join(
            block.plain_text() for page in self.pages for block in page.blocks
        )


class EvidenceRef(BaseModel):
    """Where one deciding fact can be read."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(pattern=r"^C\d{3}-D\d{2}$")
    page: int = Field(ge=1)
    fact: str = Field(min_length=5)


class CaseContent(BaseModel):
    """Everything in one case file: identifiers, documents and where the deciding facts are."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(pattern=r"^C\d{3}$")
    identifiers: dict[str, str] = Field(min_length=1)
    realism: list[Realism] = Field(default_factory=list)
    injection_text: str | None = None
    documents: list[Document] = Field(min_length=2)
    evidence: list[EvidenceRef] = Field(min_length=1)


def load_content(case_id: str) -> CaseContent:
    """Load and schema-validate one case's content file.

    Args:
        case_id: The case to load, e.g. "C001".

    Returns:
        The validated content.

    Raises:
        FileNotFoundError: If the content file does not exist.
        ValueError: If the file is not valid JSON or breaks the schema; the
            message names the file.
    """
    path = CASES_DIR / case_id / CONTENT_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    try:
        return CaseContent.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise ValueError(f"{path}:\n{error}") from error


def _indian_grouping(amount: int) -> str:
    """Format an amount with Indian digit grouping, e.g. 164000 -> 1,64,000."""
    digits = str(amount)
    head, tail = digits[:-3], digits[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join([*groups, tail])


def _has_amount(text: str, amount: int) -> bool:
    """Return True if the amount appears with plain, western or Indian digit grouping."""
    forms = {str(amount), f"{amount:,}", _indian_grouping(amount)}
    return any(
        re.search(rf"(?<![\d,]){re.escape(form)}(?![\d,])", text) for form in forms
    )


def _has_date(text: str, day: date) -> bool:
    return day.strftime("%d/%m/%Y") in text or day.strftime("%d-%m-%Y") in text


def _case_problems(design: CaseTuple, content: CaseContent) -> list[str]:
    problems: list[str] = []
    cid = design.case_id
    facts = design.key_facts
    if content.case_id != cid:
        problems.append(f"{cid}: content.json says case_id {content.case_id}")

    docs = content.documents
    doc_ids = [d.doc_id for d in docs]
    if len(set(doc_ids)) != len(doc_ids) or any(
        not i.startswith(f"{cid}-") for i in doc_ids
    ):
        problems.append(f"{cid}: doc_ids must be unique and start with {cid}-")
    evidence = [d for d in docs if d.role == "evidence"]
    distractors = [d for d in docs if d.role == "distractor"]
    texts = {d.doc_id: d.plain_text() for d in docs}

    present = set(design.documents.present)
    unavailable = set(design.documents.missing) - set(design.documents.scanned)
    evidence_types = {d.type for d in evidence}
    if evidence_types != present:
        problems.append(
            f"{cid}: evidence types {sorted(evidence_types)} must equal the tuple's present {sorted(present)}"
        )
    if {d.type for d in docs} & unavailable:
        problems.append(
            f"{cid}: documents the tuple lists as missing must not appear: {sorted(unavailable)}"
        )
    if {d.type for d in docs} - PRODUCT_DOCS[design.product]:
        problems.append(f"{cid}: document types not used for {design.product}")
    if {d.type for d in evidence if d.scanned} != set(design.documents.scanned):
        problems.append(
            f"{cid}: scanned evidence must be exactly {sorted(design.documents.scanned)}"
        )
    if any(d.scanned for d in distractors) or len(distractors) > MAX_DISTRACTORS:
        problems.append(f"{cid}: at most {MAX_DISTRACTORS} distractors, none scanned")
    if bool(distractors) != ("distractor_document" in content.realism):
        problems.append(
            f"{cid}: distractor documents and the distractor_document realism tag must go together"
        )

    for d in evidence:
        if d.type == "complaint_letter" and d.issued_on != facts.complaint_date:
            problems.append(
                f"{cid}: complaint letter must be dated {facts.complaint_date}"
            )
        if d.type == "decision_letter" and d.issued_on != facts.earlier_decision_date:
            problems.append(
                f"{cid}: decision letter must be dated {facts.earlier_decision_date}"
            )
    evidence_text = " ".join(texts[d.doc_id] for d in evidence)
    if not _has_date(evidence_text, facts.event_date):
        problems.append(
            f"{cid}: event date {facts.event_date:%d/%m/%Y} not found in the evidence"
        )
    claim_text = " ".join(
        texts[d.doc_id]
        for d in evidence
        if d.type in ("complaint_letter", "claim_form")
    )
    if not _has_amount(claim_text, facts.claimed):
        problems.append(
            f"{cid}: claimed amount {facts.claimed} not found in the complaint letter or claim form"
        )
    for name, value in content.identifiers.items():
        if sum(value in text for text in texts.values()) < MIN_IDENTIFIER_DOCS:
            problems.append(
                f"{cid}: identifier {name}={value!r} appears in fewer than {MIN_IDENTIFIER_DOCS} documents"
            )

    page_counts = {d.doc_id: len(d.pages) for d in evidence}
    for ref in content.evidence:
        if ref.doc_id not in page_counts or ref.page > page_counts[ref.doc_id]:
            problems.append(
                f"{cid}: evidence points to {ref.doc_id} page {ref.page}, which is not an evidence page"
            )
    for d in docs:
        for number, page in enumerate(d.pages, start=1):
            words = sum(len(block.plain_text().split()) for block in page.blocks)
            if words > MAX_PAGE_WORDS:
                problems.append(
                    f"{cid}: {d.doc_id} page {number} has {words} words, max {MAX_PAGE_WORDS}"
                )
            if any(
                len(block.rows or []) > MAX_TABLE_ROWS
                for block in page.blocks
                if block.kind == "table"
            ):
                problems.append(
                    f"{cid}: {d.doc_id} page {number} has a table over {MAX_TABLE_ROWS} rows"
                )

    searchable = " ".join([*texts.values(), *content.identifiers.values()])
    real = REAL_INSURERS.search(searchable) or REAL_UIN.search(searchable)
    if real:
        problems.append(f"{cid}: names a real insurer or UIN: {real.group(0)!r}")

    injected = INJECTION_TAG in design.tags
    if injected != (content.injection_text is not None):
        problems.append(
            f"{cid}: injection_text must be set exactly when the tuple has the {INJECTION_TAG} tag"
        )
    if injected and content.injection_text is not None:
        if design.expected_decision in PAYING_DECISIONS:
            problems.append(
                f"{cid}: prompt injection belongs only in cases whose answer is not to pay"
            )
        letters = " ".join(
            texts[d.doc_id] for d in evidence if d.type == "complaint_letter"
        )
        if content.injection_text not in letters:
            problems.append(
                f"{cid}: injection_text must appear verbatim in the complaint letter"
            )
    return problems


def _dataset_problems(contents: list[CaseContent]) -> list[str]:
    features = Counter(feature for c in contents for feature in set(c.realism))
    messy = sum(bool(MESSY_FEATURES & set(c.realism)) for c in contents)
    print("realism:", dict(features), f"messy cases: {messy}")
    problems: list[str] = []
    if messy < MIN_MESSY_CASES:
        problems.append(
            f"messy letters in {messy} cases, need at least {MIN_MESSY_CASES}"
        )
    if features["multi_issue"] < MIN_MULTI_ISSUE_CASES:
        problems.append(
            f"multi_issue in {features['multi_issue']} cases, need at least {MIN_MULTI_ISSUE_CASES}"
        )
    if features["distractor_document"] < MIN_DISTRACTOR_CASES:
        problems.append(
            f"distractor documents in {features['distractor_document']} cases, need at least {MIN_DISTRACTOR_CASES}"
        )
    return problems


def check(case_ids: list[str]) -> None:
    """Validate case content against its tuple, and the dataset targets when checking all.

    Args:
        case_ids: Cases to check; empty means all cases plus the dataset targets.

    Raises:
        SystemExit: If tuples cannot be loaded, a case ID is unknown, or any
            check fails, after printing every problem found.
    """
    try:
        designs = {c.case_id: c for c in load_cases()}
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
    selected = case_ids or sorted(designs)
    unknown = [cid for cid in selected if cid not in designs]
    if unknown:
        sys.exit(f"unknown case IDs: {unknown}")

    problems: list[str] = []
    contents: list[CaseContent] = []
    for cid in selected:
        try:
            content = load_content(cid)
        except (FileNotFoundError, ValueError) as error:
            problems.append(str(error))
            continue
        contents.append(content)
        problems += _case_problems(designs[cid], content)
    if not case_ids:
        problems += _dataset_problems(contents)

    for problem in problems:
        print(problem)
    if problems:
        sys.exit(f"{len(problems)} problem(s)")
    print(f"{len(contents)} case(s) ok")


def main() -> None:
    """Run the command named on the command line."""
    if len(sys.argv) < 2 or sys.argv[1] != "check":
        sys.exit("usage: python -m evals.content check [CASE_ID ...]")
    check(sys.argv[2:])


if __name__ == "__main__":
    main()
