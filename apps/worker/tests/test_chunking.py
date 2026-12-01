"""Unit tests for proviso_worker.chunking, using small hand-made documents."""

from datetime import date

import pytest

from proviso_worker.chunking import (
    FRONT_MATTER_TITLE,
    MAX_CHUNK_CHARS,
    OPEN_ENDED,
    CatalogueMismatchError,
    Chunk,
    chunk_case_document,
    chunk_policy,
)
from proviso_worker.masking import PROVISO_NAME
from proviso_worker.parsing import ParsedDocument, ParsedPage
from proviso_worker.policy_catalogue import ClauseEntry, PolicyVersion


def _document(*pages: str) -> ParsedDocument:
    """A parsed document whose pages hold the given text."""
    return ParsedDocument(
        pages=tuple(
            ParsedPage(number=number, text=text, source="text")
            for number, text in enumerate(pages, 1)
        ),
        rotated_lines_dropped=0,
        margin_lines_removed=0,
    )


def _clause(path: str, page: int, anchor: str, title: str) -> ClauseEntry:
    return ClauseEntry(id=f"health:v1:{path}", page=page, anchor=anchor, title=title)


def _policy(
    *clauses: ClauseEntry, effective_to: date | None = date(2024, 9, 30)
) -> PolicyVersion:
    return PolicyVersion(
        product="health",
        version="v1",
        name="Test Health Policy",
        effective_from=date(2020, 4, 1),
        effective_to=effective_to,
        pages=2,
        clauses=clauses,
    )


def _body(chunk: Chunk) -> str:
    """The chunk text without its header line."""
    return chunk.text.split("\n\n", 1)[1]


WORDING = _document(
    "POLICY WORDING\nSBI General Insurance Company Limited\n"
    "3. DEFINITIONS\nThe terms below have these meanings.\n"
    "3.1 Hospital means any institution\nregistered as a hospital.",
    "4.\nCOVERAGE\nThe Company shall pay for a stay\nin a Hospital, as \u2018defined\u2019 above.",
)
CLAUSES = (
    _clause("3", 1, "DEFINITIONS The terms below", "Definitions"),
    _clause("3.1", 1, "Hospital means any institution", "Definition: hospital"),
    # Matching ignores case, curly quotes and line wrapping.
    _clause(
        "4",
        2,
        "COVERAGE The Company shall pay for a stay in a hospital, as 'defined'",
        "Coverage",
    ),
)


def test_policy_is_cut_at_clause_anchors() -> None:
    chunks = chunk_policy(WORDING, _policy(*CLAUSES))

    assert [chunk.index for chunk in chunks] == [0, 1, 2, 3]
    assert [chunk.metadata.get("clause_id") for chunk in chunks] == [
        None,
        "health:v1:3",
        "health:v1:3.1",
        "health:v1:4",
    ]
    # Printed labels go with their own clause, whether on the anchor's line
    # ("3.1 Hospital") or alone on the line above ("4." then "COVERAGE").
    assert _body(chunks[1]) == "3. DEFINITIONS\nThe terms below have these meanings."
    assert (
        _body(chunks[2])
        == "3.1 Hospital means any institution\nregistered as a hospital."
    )
    assert _body(chunks[3]).startswith("4.\nCOVERAGE\n")


def test_front_matter_is_kept_and_insurer_masked() -> None:
    front = chunk_policy(WORDING, _policy(*CLAUSES))[0]

    assert front.metadata["title"] == FRONT_MATTER_TITLE
    assert "clause_id" not in front.metadata
    assert _body(front) == f"POLICY WORDING\n{PROVISO_NAME}"


def test_chunks_carry_hierarchy_pages_dates_and_definitions() -> None:
    chunks = chunk_policy(WORDING, _policy(*CLAUSES))
    definition, coverage = chunks[2], chunks[3]

    assert definition.metadata["parent_id"] == "health:v1:3"
    assert definition.metadata["section_path"] == "Definitions > Definition: hospital"
    assert (definition.metadata["page_start"], definition.metadata["page_end"]) == (
        1,
        1,
    )
    assert (coverage.metadata["page_start"], coverage.metadata["page_end"]) == (2, 2)
    # effective_to is exclusive: the day after the manifest's last day.
    assert coverage.metadata["effective_from"] == 20200401
    assert coverage.metadata["effective_to"] == 20241001
    assert coverage.metadata["defined_terms"] == ["health:v1:3.1"]
    assert "defined_terms" not in chunks[1].metadata
    assert coverage.text.startswith(
        "Test Health Policy, v1 wording (in force 2020-04-01 to 2024-09-30) > Coverage\n\n"
    )


def test_open_ended_wording() -> None:
    chunk = chunk_policy(WORDING, _policy(*CLAUSES, effective_to=None))[1]

    assert chunk.metadata["effective_to"] == OPEN_ENDED
    assert "(in force 2020-04-01 to date)" in chunk.text


def test_repeated_anchor_is_found_on_its_page() -> None:
    document = _document(
        "Intro\nGrace Period means thirty days.",
        "Notes\nGrace Period means thirty days.",
    )
    clause = _clause("3.19", 2, "Grace Period means", "Definition: grace period")

    chunks = chunk_policy(document, _policy(clause))

    assert chunks[-1].metadata["clause_id"] == "health:v1:3.19"
    assert chunks[-1].metadata["page_start"] == 2


@pytest.mark.parametrize(
    ("anchor", "page"),
    [("Not in the document", 1), ("Hospital means any institution", 2)],
)
def test_anchor_must_start_on_its_page(anchor: str, page: int) -> None:
    with pytest.raises(CatalogueMismatchError):
        chunk_policy(WORDING, _policy(_clause("9", page, anchor, "Missing")))


def test_clause_and_first_sub_clause_can_share_a_start() -> None:
    document = _document("6.1 i. Cataract surgery up to 25% of the sum insured.")
    parent = _clause("6.1", 1, "Cataract surgery", "Specified limits")
    child = _clause("6.1.i", 1, "Cataract surgery", "Cataract")

    chunks = chunk_policy(document, _policy(parent, child))

    assert [chunk.metadata.get("clause_id") for chunk in chunks] == ["health:v1:6.1.i"]
    assert chunks[0].metadata["parent_id"] == "health:v1:6.1"


def test_unrelated_clauses_cannot_share_a_start() -> None:
    document = _document("Cataract surgery up to 25% of the sum insured.")
    first = _clause("6.1", 1, "Cataract surgery", "Specified limits")
    second = _clause("7.2", 1, "Cataract surgery", "Something else")

    with pytest.raises(CatalogueMismatchError):
        chunk_policy(document, _policy(first, second))


def test_long_clause_is_split_into_parts() -> None:
    lines = [f"Line {number} " + "x" * 90 for number in range(80)]
    document = _document("1. LONG CLAUSE\n" + "\n".join(lines))
    clause = _clause("1", 1, "LONG CLAUSE", "Long clause")

    chunks = chunk_policy(document, _policy(clause))

    assert len(chunks) > 1
    assert [chunk.metadata["clause_id"] for chunk in chunks] == ["health:v1:1"] * len(
        chunks
    )
    assert [chunk.metadata["part"] for chunk in chunks] == list(
        range(1, len(chunks) + 1)
    )
    assert all(len(_body(chunk)) <= MAX_CHUNK_CHARS for chunk in chunks)
    assert "(part 1 of " in chunks[0].text
    # Nothing is lost or duplicated at the cuts.
    kept = [line for chunk in chunks for line in _body(chunk).splitlines()]
    assert kept == ["1. LONG CLAUSE", *lines]


def test_case_document_is_cut_by_page_and_skips_empty_pages() -> None:
    document = _document("Final Bill (Inpatient)\nBill No. 123", "")

    chunks = chunk_case_document(
        document, case_id="C001", doc_id="C001-D06", doc_type="hospital_bill"
    )

    [chunk] = chunks
    assert chunk.text == (
        "Case C001, document C001-D06 (hospital bill), page 1\n\n"
        "Final Bill (Inpatient)\nBill No. 123"
    )
    assert chunk.metadata == {
        "kind": "case",
        "case_id": "C001",
        "doc_id": "C001-D06",
        "doc_type": "hospital_bill",
        "page_start": 1,
        "page_end": 1,
        "source": "text",
        "part": 1,
        "parts": 1,
    }
