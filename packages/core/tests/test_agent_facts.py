"""Unit tests for fact extraction schemas, quote verification and ``DocumentPolicyLookup``."""

from __future__ import annotations

import asyncio
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from proviso_core.agent.facts import (
    DocumentPolicyLookup,
    ExtractedFacts,
    ExtractedValue,
    ValueKind,
    to_case_facts,
    verify_quote,
)
from proviso_core.agent.policy import PolicyLookup
from proviso_core.agent.state import (
    CaseChunk,
    FactSource,
    GoverningWording,
    PolicyFacts,
    SourcedDate,
    SourcedText,
)

REPO_MANIFEST = (
    Path(__file__).resolve().parents[3] / "data" / "policies" / "manifest.json"
)


def _chunk(
    chunk_id: str = "C001/C001-D01#0000",
    *,
    doc_id: str = "C001-D01",
    doc_type: str = "policy_schedule",
    text: str,
) -> CaseChunk:
    return CaseChunk(
        id=chunk_id,
        doc_id=doc_id,
        doc_type=doc_type,
        page_start=1,
        page_end=1,
        part=1,
        text=text,
    )


def _blank_extracted(**overrides: Any) -> ExtractedFacts:
    base: dict[str, Any] = {
        "policy_number": None,
        "holder": None,
        "product": None,
        "policy_period_start": None,
        "first_inception": None,
        "event_date": None,
        "claim_date": None,
        "decision_date": None,
        "claimed_amount": None,
        "settled_amount": None,
        "diagnosis": None,
        "decision_reason": None,
        "conflicts": [],
    }
    base.update(overrides)
    return ExtractedFacts.model_validate(base)


def _temp_policies_dir(tmp_path: Path) -> Path:
    policies_dir = tmp_path / "policies"
    policies_dir.mkdir()
    shutil.copy2(REPO_MANIFEST, policies_dir / "manifest.json")
    return policies_dir


def test_extracted_facts_schema_is_strict_with_all_fields_required() -> None:
    schema = ExtractedFacts.model_json_schema()
    assert schema["additionalProperties"] is False
    expected_fields = {
        "policy_number",
        "holder",
        "product",
        "policy_period_start",
        "first_inception",
        "event_date",
        "claim_date",
        "decision_date",
        "claimed_amount",
        "settled_amount",
        "diagnosis",
        "decision_reason",
        "conflicts",
    }
    assert set(schema["required"]) == expected_fields
    value_schema = ExtractedValue.model_json_schema()
    assert value_schema["additionalProperties"] is False
    assert set(value_schema["required"]) == {"value", "chunk_id", "quote"}


@pytest.mark.parametrize(
    ("quote_text", "iso_value"),
    [
        ("Policy Period Start: 01/11/2025", "2025-11-01"),
        ("Policy Period Start: 01-11-2025", "2025-11-01"),
        ("Policy Period Start: 01.11.2025", "2025-11-01"),
        ("Policy Period Start: 1 November 2025", "2025-11-01"),
        ("Policy Period Start: 1 Nov 2025", "2025-11-01"),
        ("Policy Period Start: November 1, 2025", "2025-11-01"),
        ("Policy Period Start: 2025-11-01", "2025-11-01"),
    ],
)
def test_verify_quote_accepts_all_supported_date_formats(
    quote_text: str, iso_value: str
) -> None:
    chunk = _chunk(text=f"Header\n{quote_text}\nFooter")
    extracted = ExtractedValue(
        value=iso_value,
        chunk_id=chunk.id,
        quote=quote_text,
    )

    source = verify_quote("date", extracted, {chunk.id: chunk})

    assert source == FactSource(
        system="documents",
        chunk_id=chunk.id,
        doc_id=chunk.doc_id,
        quote=quote_text,
    )


def test_verify_quote_does_not_swap_day_and_month() -> None:
    chunk = _chunk(text="Policy Period: 02/11/2025 to 01/11/2026")
    swapped = ExtractedValue(
        value="2025-02-11",
        chunk_id=chunk.id,
        quote="Policy Period: 02/11/2025 to 01/11/2026",
    )
    correct = ExtractedValue(
        value="2025-11-02",
        chunk_id=chunk.id,
        quote="Policy Period: 02/11/2025 to 01/11/2026",
    )

    assert verify_quote("date", swapped, {chunk.id: chunk}) is None
    assert verify_quote("date", correct, {chunk.id: chunk}) is not None


@pytest.mark.parametrize(
    ("quote_text", "value"),
    [
        ("Total Claimed: Rs. 1,25,000/-", "125000"),
        ("Total Claimed: Rs 1,25,000", "125000"),
        ("Total Claimed: ₹1,25,000.00", "125000"),
        ("Total Claimed: INR 1 25 000", "125000"),
        ("Bill 5, Rs. 1,25,000 payable", "125000"),
        ("Approved Amount: Rs. 0", "0"),
    ],
)
def test_verify_quote_accepts_indian_amounts_and_currency_markers(
    quote_text: str, value: str
) -> None:
    chunk = _chunk(text=f"Hospital Bill\n{quote_text}\nEnd")
    extracted = ExtractedValue(value=value, chunk_id=chunk.id, quote=quote_text)

    source = verify_quote("amount", extracted, {chunk.id: chunk})

    assert source is not None
    assert source.chunk_id == chunk.id


@pytest.mark.parametrize(
    ("quote_text", "bad_value"),
    [
        ("Total Claimed: Rs. 1,25,000", "25000"),
        ("Total Claimed: Rs. 1,25,000", "0"),
        ("Total Claimed: Rs. 1,25,000", "125000.50"),
        ("Total Claimed: Rs. 1,25,000", "Rs 1,25,000"),
        ("Total Claimed: Rs. 1,25,000.50", "125000"),
    ],
)
def test_verify_quote_rejects_partial_or_unparsable_amounts(
    quote_text: str, bad_value: str
) -> None:
    chunk = _chunk(text=quote_text)
    extracted = ExtractedValue(value=bad_value, chunk_id=chunk.id, quote=quote_text)

    assert verify_quote("amount", extracted, {chunk.id: chunk}) is None


@pytest.mark.parametrize(
    ("value_kind", "chunk_text", "extracted_value", "quote", "expected_ok"),
    [
        (
            "product",
            "PROVISO AROGYA SANJEEVANI POLICY SCHEDULE",
            "health",
            "AROGYA SANJEEVANI POLICY",
            True,
        ),
        (
            "product",
            "Private Car Package Policy Schedule",
            "motor",
            "Private Car Package Policy",
            True,
        ),
        (
            "product",
            "Private Car Package Policy Schedule",
            "health",
            "Private Car Package Policy",
            False,
        ),
        (
            "text",
            "Policy No: PGI/HLT/2025/318742\nHolder: Asha   Sharma",
            "Asha Sharma",
            "Holder: Asha Sharma",
            True,
        ),
        (
            "text",
            "Holder: Asha Sharma",
            "Rohan Verma",
            "Holder: Asha Sharma",
            False,
        ),
    ],
)
def test_verify_quote_product_and_text_rules(
    value_kind: ValueKind,
    chunk_text: str,
    extracted_value: str,
    quote: str,
    expected_ok: bool,
) -> None:
    chunk = _chunk(text=chunk_text)
    extracted = ExtractedValue(
        value=extracted_value,
        chunk_id=chunk.id,
        quote=quote,
    )

    result = verify_quote(value_kind, extracted, {chunk.id: chunk})

    assert (result is not None) is expected_ok


def test_verify_quote_rejects_missing_quote_wrong_chunk_and_unknown_chunk() -> None:
    chunk_a = _chunk("C001/C001-D01#0000", doc_id="C001-D01", text="Policy: PGI-100")
    chunk_b = _chunk("C001/C001-D02#0000", doc_id="C001-D02", text="Amount: Rs. 50,000")
    chunks_by_id = {chunk_a.id: chunk_a, chunk_b.id: chunk_b}

    not_in_chunk = ExtractedValue(
        value="PGI-100",
        chunk_id=chunk_a.id,
        quote="Policy: PGI-999",
    )
    wrong_chunk = ExtractedValue(
        value="50000",
        chunk_id=chunk_a.id,
        quote="Amount: Rs. 50,000",
    )
    unknown_chunk = ExtractedValue(
        value="PGI-100",
        chunk_id="C001/C001-D99#0000",
        quote="Policy: PGI-100",
    )
    empty_quote = ExtractedValue(
        value="PGI-100",
        chunk_id=chunk_a.id,
        quote="   ",
    )

    assert verify_quote("text", not_in_chunk, chunks_by_id) is None
    assert verify_quote("amount", wrong_chunk, chunks_by_id) is None
    assert verify_quote("text", unknown_chunk, chunks_by_id) is None
    assert verify_quote("text", empty_quote, chunks_by_id) is None


def test_period_start_vs_continuous_cover_picks_wording_from_period_start_only(
    tmp_path: Path,
) -> None:
    policies_dir = _temp_policies_dir(tmp_path)
    schedule_chunk = _chunk(
        "C001/C001-D01#0000",
        doc_id="C001-D01",
        doc_type="policy_schedule",
        text=(
            "Arogya Sanjeevani Policy Schedule\n"
            "Policy Number: PGI/HLT/2025/318742\n"
            "Continuous Cover Since: 01/05/2021\n"
            "Policy Period: 01/11/2025 to 31/10/2026\n"
        ),
    )
    chunks_by_id = {schedule_chunk.id: schedule_chunk}

    # Case 1: Correct extraction of both dates -> DocumentPolicyLookup chooses v2 from 2025-11-01,
    # never v1 from continuous cover 2021-05-01.
    extracted_ok = _blank_extracted(
        product=ExtractedValue(
            value="health",
            chunk_id=schedule_chunk.id,
            quote="Arogya Sanjeevani Policy Schedule",
        ),
        policy_period_start=ExtractedValue(
            value="2025-11-01",
            chunk_id=schedule_chunk.id,
            quote="Policy Period: 01/11/2025 to 31/10/2026",
        ),
        first_inception=ExtractedValue(
            value="2021-05-01",
            chunk_id=schedule_chunk.id,
            quote="Continuous Cover Since: 01/05/2021",
        ),
    )
    facts, flags = to_case_facts(extracted_ok, chunks_by_id)
    assert flags == []
    assert facts.policy.wordings == ()
    assert facts.policy.policy_period_start is not None
    assert facts.policy.policy_period_start.value == date(2025, 11, 1)
    assert facts.policy.first_inception is not None
    assert facts.policy.first_inception.value == date(2021, 5, 1)

    lookup: PolicyLookup = DocumentPolicyLookup(policies_dir)
    resolved = asyncio.run(lookup.lookup(case_id="C001", stated=facts.policy))

    assert resolved.wordings == (
        GoverningWording(product="health", version="v2", kind="base"),
    )
    assert "wording_in_force" not in resolved.missing

    # Case 2: Wrong extraction putting inception date with the period-start quote fails verification.
    extracted_wrong = _blank_extracted(
        product=ExtractedValue(
            value="health",
            chunk_id=schedule_chunk.id,
            quote="Arogya Sanjeevani Policy Schedule",
        ),
        policy_period_start=ExtractedValue(
            value="2021-05-01",
            chunk_id=schedule_chunk.id,
            quote="Policy Period: 01/11/2025 to 31/10/2026",
        ),
        first_inception=ExtractedValue(
            value="2021-05-01",
            chunk_id=schedule_chunk.id,
            quote="Continuous Cover Since: 01/05/2021",
        ),
    )
    bad_facts, bad_flags = to_case_facts(extracted_wrong, chunks_by_id)
    assert bad_facts.policy.policy_period_start is None
    assert "policy_period_start" in bad_facts.policy.missing
    assert "unverified_fact:policy_period_start" in bad_flags

    # Even though first_inception (2021-05-01) is verified, DocumentPolicyLookup NEVER uses it.
    unresolved = asyncio.run(lookup.lookup(case_id="C001", stated=bad_facts.policy))
    assert unresolved.wordings == ()
    assert "policy_period_start" in unresolved.missing


def test_case_with_no_schedule_marks_policy_period_start_missing_and_empty_wordings(
    tmp_path: Path,
) -> None:
    policies_dir = _temp_policies_dir(tmp_path)
    bill_chunk = _chunk(
        "C002/C002-D01#0000",
        doc_id="C002-D01",
        doc_type="hospital_bill",
        text="Hospital Bill Total: Rs. 80,000",
    )
    extracted = _blank_extracted(
        claimed_amount=ExtractedValue(
            value="80000",
            chunk_id=bill_chunk.id,
            quote="Hospital Bill Total: Rs. 80,000",
        ),
        conflicts=["Two bills show different totals (C002-D01, C002-D02)"],
    )

    facts, flags = to_case_facts(extracted, {bill_chunk.id: bill_chunk})
    resolved = asyncio.run(
        DocumentPolicyLookup(policies_dir).lookup(case_id="C002", stated=facts.policy)
    )

    assert flags == []
    assert "policy_period_start" in resolved.missing
    assert "wording_in_force" not in resolved.missing
    assert resolved.wordings == ()
    assert resolved.conflicts == (
        "Two bills show different totals (C002-D01, C002-D02)",
    )
    assert facts.claimed_amount is not None
    assert facts.claimed_amount.value == 80_000


def test_document_policy_lookup_flags_missing_wording_when_date_outside_manifest(
    tmp_path: Path,
) -> None:
    policies_dir = _temp_policies_dir(tmp_path)
    src = FactSource(
        system="documents",
        chunk_id="C003/C003-D01#0000",
        doc_id="C003-D01",
        quote="Arogya Sanjeevani 01/06/2019",
    )
    stated = PolicyFacts(
        policy_number=None,
        holder=None,
        product=SourcedText(value="health", source=src),
        policy_period_start=SourcedDate(value=date(2019, 6, 1), source=src),
        first_inception=None,
        wordings=(),
        conflicts=(),
        missing=("policy_number",),
    )

    resolved = asyncio.run(
        DocumentPolicyLookup(policies_dir).lookup(case_id="C003", stated=stated)
    )

    assert resolved.wordings == ()
    assert "wording_in_force" in resolved.missing
    assert "policy_number" in resolved.missing


def test_nil_in_quote_verifies_zero_amount() -> None:
    from proviso_core.agent.facts import _extract_amounts_from_quote  # pyright: ignore[reportPrivateUsage]
    from proviso_core.agent.text import normalise_ws

    assert 0 in _extract_amounts_from_quote(normalise_ws("Amount approved: Nil"))
    assert 0 not in _extract_amounts_from_quote(
        normalise_ws("Amount approved: Rs 12,500")
    )
