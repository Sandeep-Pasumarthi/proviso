"""Unit tests for proviso_worker.doctype."""

import pytest

from proviso_worker.doctype import DocType, infer_doc_type


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            (
                "Haryana Police - First Information Report (under Section 173 BNSS)\n"
                "FIR No. 0729/2026"
            ),
            "fir",
        ),
        (
            # The letterhead decides, even though the body mentions a claim form.
            (
                "Proviso General Insurance Ltd (fictional) - Motor Claims Hub, Gurugram\n"
                "Ref. MCH/GGN/REP/26/0884\nDate 18/09/2026\n"
                "To Mr Aditya Kapoor, H. No. 1187, Sector 46, Gurugram 122003\n"
                "We have examined your claim form and the survey report."
            ),
            "decision_letter",
        ),
        (
            # The title sits below the sender's address block.
            (
                "Meenakshi Sundaram\n14, Bharathi Street, R.S. Puram\nCoimbatore 641002\n"
                "Phone: 98XXXXXX47\nDate: 12/08/2025\n"
                "To The Grievance Redressal Officer\nSubject: hospital bill not paid"
            ),
            "complaint_letter",
        ),
        (
            (
                "Kovai Orthocare Hospital\nDepartment of Orthopaedics - Discharge Summary\n"
                "Final bill attached"
            ),
            "discharge_summary",
        ),
        ("Minutes of the residents' association meeting", "unknown"),
    ],
)
def test_infer_doc_type(text: str, expected: DocType) -> None:
    assert infer_doc_type(text) == expected
