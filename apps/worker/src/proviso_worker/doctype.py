"""Infer a case document's type from its own text.

The type labels in evals/cases/*/content.json are answer-key data, so the
pipeline never reads them. It works the type out from the words at the top of
the first page, the way a claims handler sorts incoming post.

The rules were written from the dev split only. The corpus tests score dev and
test separately, so the test score shows how well the rules carry over to
documents they were not written from. A document that matches no rule is
"unknown", which is safer for retrieval than a confident wrong type.
"""

import re
from typing import Final, Literal

DocType = Literal[
    "cashless_denial",
    "claim_form",
    "complaint_letter",
    "decision_letter",
    "discharge_summary",
    "driving_licence",
    "final_invoice",
    "fir",
    "hospital_bill",
    "medical_records",
    "policy_schedule",
    "registration_certificate",
    "repair_estimate",
    "survey_report",
    "untraced_report",
    "unknown",
]

# The title zone is searched first, so a letter's letterhead wins over words
# further down (a decision letter that mentions "your claim form"). The head
# zone then catches letters whose title sits below an address block.
TITLE_ZONE_CHARS: Final = 150
HEAD_ZONE_CHARS: Final = 400

# Checked in order; the first match wins. Specific titles come before generic
# words they could contain: "claim form" before "claims department",
# "discharge summary" and "medical records" before "bill".
_RULES: Final[tuple[tuple[DocType, re.Pattern[str]], ...]] = (
    ("claim_form", re.compile(r"claim form")),
    ("policy_schedule", re.compile(r"policy schedule|schedule of insurance")),
    ("complaint_letter", re.compile(r"grievance redressal officer|grievance cell")),
    (
        "cashless_denial",
        re.compile(
            r"cashless.{0,80}\b(?:denial|denied|rejected|not approved|regret)"
            r"|denial of (?:cashless|pre-?authori[sz]ation)"
        ),
    ),
    (
        "decision_letter",
        re.compile(r"claims? (?:department|hub|team|cell|unit|office)"),
    ),
    (
        "untraced_report",
        re.compile(r"final report.{0,60}\b(?:untraced|undetected)|untraced report"),
    ),
    ("fir", re.compile(r"first information report")),
    (
        "registration_certificate",
        re.compile(r"certificate of registration|registration certificate"),
    ),
    ("driving_licence", re.compile(r"driving licen[cs]e")),
    (
        "survey_report",
        re.compile(r"survey report|investigation report|loss assessment report"),
    ),
    (
        "repair_estimate",
        re.compile(r"estimate (?:for|of) (?:accident )?repairs?|repair estimate"),
    ),
    ("final_invoice", re.compile(r"tax invoice|final invoice")),
    ("discharge_summary", re.compile(r"discharge summary")),
    (
        "medical_records",
        re.compile(
            r"medical records|opd (?:card|no)|progress notes|case sheet|clinic\b"
        ),
    ),
    ("hospital_bill", re.compile(r"\bbill\b|cash memo")),
)


def infer_doc_type(first_page_text: str) -> DocType:
    """Infer a document's type from the text of its first page.

    Args:
        first_page_text: Clean text of page 1, as returned by the parser.

    Returns:
        The inferred type, or "unknown" if no rule matches.
    """
    text = " ".join(first_page_text.split()).lower()
    for zone in (TITLE_ZONE_CHARS, HEAD_ZONE_CHARS):
        head = text[:zone]
        for doc_type, pattern in _RULES:
            if pattern.search(head):
                return doc_type
    return "unknown"
