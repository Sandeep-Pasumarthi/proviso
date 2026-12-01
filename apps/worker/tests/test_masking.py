"""Unit tests for proviso_worker.masking."""

import pytest

from proviso_worker.masking import PROVISO_NAME, mask_insurer


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("SBI General Insurance Company Limited", PROVISO_NAME),
        (
            "issued by SBI General (hereinafter",
            f"issued by {PROVISO_NAME} (hereinafter",
        ),
        ("ICICI Lombard GIC Company Limited", PROVISO_NAME),
        ("ICICI Lombard House", f"{PROVISO_NAME} House"),
        ("SBI is working as Corporate Agent", "Proviso is working as Corporate Agent"),
        ("UIN: IRDAN115RP0017V01200102/A0368V01200910", "UIN: [UIN]"),
        ("UIN SBIHLIP20180V011920", "UIN [UIN]"),
        ("CIN: U66000MH2009PLC190546", "CIN: [CIN]"),
        ("IRDAI Reg No: 144", "IRDAI Reg No: [number]"),
        ("IRDA Reg. No. 115", "IRDA Reg. No. [number]"),
        (
            "write to gro@sbigeneral.in today",
            "write to [insurer website or email] today",
        ),
        (
            "visit https://www.icicilombard.com/claims",
            "visit [insurer website or email]",
        ),
        ("call 1800-22-1111 or 18001021111", "call [insurer phone] or [insurer phone]"),
        ("Ombudsman, Tel.: 0484 - 2358759", "Ombudsman, Tel.: 0484 - 2358759"),
        ("Sum insured Rs 18000", "Sum insured Rs 18000"),
    ],
)
def test_mask_insurer(raw: str, expected: str) -> None:
    assert mask_insurer(raw) == expected
