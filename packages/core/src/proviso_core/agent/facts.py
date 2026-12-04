"""Fact extraction schema, code-level quote verification and document policy lookup.

Facts that select the governing policy wording (product and policy period start)
must be grounded in a verbatim quote from a loaded case chunk before they enter
agent state. Unverified or unparsable extractions fail closed: they are dropped,
recorded in ``missing`` and flagged.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from proviso_core.agent.state import (
    CaseChunk,
    CaseFacts,
    FactSource,
    GoverningWording,
    PolicyFacts,
    SourcedAmount,
    SourcedDate,
    SourcedText,
)
from proviso_core.agent.text import normalise_ws
from proviso_core.retrieval import wording_in_force

ValueKind = Literal["text", "date", "amount", "product"]

DOCUMENT_SOURCE_SYSTEM: Final = "documents"
WORDING_IN_FORCE_MISSING: Final = "wording_in_force"

PRODUCT_QUOTE_MARKERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "health": "arogya sanjeevani",
        "motor": "private car package",
    }
)

_MONTHS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "jan": 1,
        "january": 1,
        "feb": 2,
        "february": 2,
        "mar": 3,
        "march": 3,
        "apr": 4,
        "april": 4,
        "may": 5,
        "jun": 6,
        "june": 6,
        "jul": 7,
        "july": 7,
        "aug": 8,
        "august": 8,
        "sep": 9,
        "sept": 9,
        "september": 9,
        "oct": 10,
        "october": 10,
        "nov": 11,
        "november": 11,
        "dec": 12,
        "december": 12,
    }
)

_ISO_DATE_EXACT_RE: Final = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATE_IN_QUOTE_RE: Final = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
# Indian DMY formats only (DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY); never MDY.
_DMY_DATE_RE: Final = re.compile(r"(?<!\d)(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})(?!\d)")
# "1 November 2025", "01 Nov 2025", "1st Nov. 2025".
_DAY_MONTH_YEAR_RE: Final = re.compile(
    r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\.?,?\s+(\d{4})(?!\d)"
)
# "November 1, 2025", "Nov 1, 2025", "November 1 2025".
_MONTH_DAY_YEAR_RE: Final = re.compile(
    r"(?<![a-z])([a-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*|\s+)(\d{4})(?!\d)"
)

_INTEGER_EXACT_RE: Final = re.compile(r"^\d+$")
# Currency symbols are replaced with a non-digit sentinel so adjacent numbers
# (e.g. "Bill 5, Rs. 1,25,000") cannot concatenate across a currency marker.
_CURRENCY_RE: Final = re.compile(
    r"₹|(?<![a-z])(?:rs\.?|inr)(?![a-z])",
    re.IGNORECASE,
)
_COMMA_BETWEEN_DIGITS_RE: Final = re.compile(r"(?<=\d),(?=\d)")
_SPACE_BETWEEN_DIGITS_RE: Final = re.compile(r"(?<=\d)\s+(?=\d)")
_NUMBER_TOKEN_RE: Final = re.compile(r"(?<!\d)(\d+)(?:\.(\d+))?(?!\d)")


class ExtractedValue(BaseModel):
    """One extracted fact paired with its source chunk ID and verbatim quote."""

    model_config = ConfigDict(extra="forbid")

    value: str
    chunk_id: str
    quote: str


class ExtractedFacts(BaseModel):
    """Strict structured-output schema for the ``extract_facts`` LLM call.

    Every field is required (no defaults) and nullable with ``| None`` so
    OpenRouter's strict JSON schema decoding accepts the schema unchanged.
    """

    model_config = ConfigDict(extra="forbid")

    policy_number: ExtractedValue | None
    holder: ExtractedValue | None
    product: ExtractedValue | None
    policy_period_start: ExtractedValue | None
    first_inception: ExtractedValue | None
    event_date: ExtractedValue | None
    claim_date: ExtractedValue | None
    decision_date: ExtractedValue | None
    claimed_amount: ExtractedValue | None
    settled_amount: ExtractedValue | None
    diagnosis: ExtractedValue | None
    decision_reason: ExtractedValue | None
    conflicts: list[str]


def _parse_iso_date(value: str) -> date | None:
    """Parse a strict ``YYYY-MM-DD`` date string, or return ``None`` if invalid."""
    cleaned = value.strip()
    if not _ISO_DATE_EXACT_RE.fullmatch(cleaned):
        return None
    try:
        return date.fromisoformat(cleaned)
    except ValueError:
        return None


def _safe_date(year: int, month: int, day: int) -> date | None:
    """Construct a ``date``, returning ``None`` for invalid calendar combinations."""
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _extract_dates_from_quote(norm_quote: str) -> set[date]:
    """Parse every supported date expression found in a normalised quote."""
    found: set[date] = set()

    for match in _ISO_DATE_IN_QUOTE_RE.finditer(norm_quote):
        parsed = _safe_date(
            int(match.group(1)), int(match.group(2)), int(match.group(3))
        )
        if parsed is not None:
            found.add(parsed)

    for match in _DMY_DATE_RE.finditer(norm_quote):
        parsed = _safe_date(
            int(match.group(4)), int(match.group(3)), int(match.group(1))
        )
        if parsed is not None:
            found.add(parsed)

    for match in _DAY_MONTH_YEAR_RE.finditer(norm_quote):
        month = _MONTHS.get(match.group(2))
        if month is None:
            continue
        parsed = _safe_date(int(match.group(3)), month, int(match.group(1)))
        if parsed is not None:
            found.add(parsed)

    for match in _MONTH_DAY_YEAR_RE.finditer(norm_quote):
        month = _MONTHS.get(match.group(1))
        if month is None:
            continue
        parsed = _safe_date(int(match.group(3)), month, int(match.group(2)))
        if parsed is not None:
            found.add(parsed)

    return found


def _parse_amount_value(value: str) -> int | None:
    """Parse a non-negative whole-rupee integer string, or return ``None``."""
    cleaned = value.strip()
    if not _INTEGER_EXACT_RE.fullmatch(cleaned):
        return None
    return int(cleaned)


_NIL_AMOUNT_RE: Final = re.compile(r"\bnil\b")


def _extract_amounts_from_quote(norm_quote: str) -> set[int]:
    """Extract whole-rupee integers from a normalised quote after stripping currency and grouping."""
    without_currency = _CURRENCY_RE.sub("|", norm_quote)
    without_commas = _COMMA_BETWEEN_DIGITS_RE.sub("", without_currency)
    collapsed = _SPACE_BETWEEN_DIGITS_RE.sub("", without_commas)

    amounts: set[int] = set()
    for match in _NUMBER_TOKEN_RE.finditer(collapsed):
        whole_str, frac_str = match.group(1), match.group(2)
        if frac_str is not None and any(ch != "0" for ch in frac_str):
            continue
        amounts.add(int(whole_str))
    # Decision letters often say "Nil" rather than printing 0 for a full rejection.
    if _NIL_AMOUNT_RE.search(norm_quote):
        amounts.add(0)
    return amounts


def verify_quote(
    value_kind: ValueKind,
    extracted: ExtractedValue,
    chunks_by_id: Mapping[str, CaseChunk],
) -> FactSource | None:
    """Verify that an extracted value is supported verbatim by its cited case chunk.

    Checks that:
    1. ``extracted.chunk_id`` exists in ``chunks_by_id``.
    2. The whitespace-normalised, casefolded ``quote`` is non-empty and appears
       verbatim inside the normalised chunk text.
    3. The quote contains the extracted ``value`` according to ``value_kind``:
       - ``"date"``: strict ISO ``YYYY-MM-DD`` value matches a parsed date in the
         quote (DMY numeric, named-month or ISO formats; never MDY numeric).
       - ``"amount"``: integer rupee value matches a whole number in the quote
         after removing currency markers, grouping commas and digit spaces.
       - ``"product"``: ``"health"`` requires ``"Arogya Sanjeevani"`` and
         ``"motor"`` requires ``"Private Car Package"`` in the quote.
       - ``"text"``: normalised value is a non-empty substring of the normalised quote.

    Args:
        value_kind: Semantic kind of the fact being checked.
        extracted: Model-extracted value, chunk ID and quote.
        chunks_by_id: Mapping from loaded case chunk IDs to ``CaseChunk`` objects.

    Returns:
        ``FactSource(system="documents", chunk_id=..., doc_id=..., quote=...)``
        when every check passes, otherwise ``None``.
    """
    chunk = chunks_by_id.get(extracted.chunk_id)
    if chunk is None:
        return None

    norm_quote = normalise_ws(extracted.quote)
    if not norm_quote:
        return None

    norm_chunk = normalise_ws(chunk.text)
    if norm_quote not in norm_chunk:
        return None

    if value_kind == "date":
        target_date = _parse_iso_date(extracted.value)
        if target_date is None:
            return None
        if target_date not in _extract_dates_from_quote(norm_quote):
            return None
    elif value_kind == "amount":
        target_amount = _parse_amount_value(extracted.value)
        if target_amount is None:
            return None
        if target_amount not in _extract_amounts_from_quote(norm_quote):
            return None
    elif value_kind == "product":
        marker = PRODUCT_QUOTE_MARKERS.get(extracted.value.strip().casefold())
        if marker is None or marker not in norm_quote:
            return None
    elif value_kind == "text":
        norm_value = normalise_ws(extracted.value)
        if not norm_value or norm_value not in norm_quote:
            return None
    else:
        return None

    return FactSource(
        system=DOCUMENT_SOURCE_SYSTEM,
        chunk_id=chunk.id,
        doc_id=chunk.doc_id,
        quote=extracted.quote,
    )


def _verify_text(
    field_name: str,
    extracted: ExtractedValue | None,
    chunks_by_id: Mapping[str, CaseChunk],
    missing: list[str],
    flags: list[str],
) -> SourcedText | None:
    if extracted is None:
        missing.append(field_name)
        return None
    source = verify_quote("text", extracted, chunks_by_id)
    if source is None:
        missing.append(field_name)
        flags.append(f"unverified_fact:{field_name}")
        return None
    return SourcedText(value=extracted.value.strip(), source=source)


def _verify_product(
    field_name: str,
    extracted: ExtractedValue | None,
    chunks_by_id: Mapping[str, CaseChunk],
    missing: list[str],
    flags: list[str],
) -> SourcedText | None:
    if extracted is None:
        missing.append(field_name)
        return None
    source = verify_quote("product", extracted, chunks_by_id)
    if source is None:
        missing.append(field_name)
        flags.append(f"unverified_fact:{field_name}")
        return None
    return SourcedText(value=extracted.value.strip().casefold(), source=source)


def _verify_date(
    field_name: str,
    extracted: ExtractedValue | None,
    chunks_by_id: Mapping[str, CaseChunk],
    missing: list[str],
    flags: list[str],
) -> SourcedDate | None:
    if extracted is None:
        missing.append(field_name)
        return None
    source = verify_quote("date", extracted, chunks_by_id)
    parsed = _parse_iso_date(extracted.value) if source is not None else None
    if source is None or parsed is None:
        missing.append(field_name)
        flags.append(f"unverified_fact:{field_name}")
        return None
    return SourcedDate(value=parsed, source=source)


def _verify_amount(
    field_name: str,
    extracted: ExtractedValue | None,
    chunks_by_id: Mapping[str, CaseChunk],
    missing: list[str],
    flags: list[str],
) -> SourcedAmount | None:
    if extracted is None:
        missing.append(field_name)
        return None
    source = verify_quote("amount", extracted, chunks_by_id)
    parsed = _parse_amount_value(extracted.value) if source is not None else None
    if source is None or parsed is None:
        missing.append(field_name)
        flags.append(f"unverified_fact:{field_name}")
        return None
    return SourcedAmount(value=parsed, source=source)


def to_case_facts(
    extracted: ExtractedFacts,
    chunks_by_id: Mapping[str, CaseChunk],
) -> tuple[CaseFacts, list[str]]:
    """Verify every extracted fact against loaded chunks and build ``CaseFacts``.

    Verified values become typed ``Sourced*`` dataclasses. Null fields go into
    ``policy.missing``; unverified or unparsable values are dropped, added to
    ``policy.missing`` and flagged as ``"unverified_fact:{field}"``.
    ``policy.wordings`` is always left empty here and resolved later by a
    ``PolicyLookup``.

    Args:
        extracted: Structured extraction returned by the LLM.
        chunks_by_id: Loaded case chunks keyed by chunk ID.

    Returns:
        A ``(facts, flags)`` pair where ``facts.policy.wordings`` is ``()`` and
        ``flags`` lists sorted ``unverified_fact:*`` flags.
    """
    missing: list[str] = []
    flags: list[str] = []

    policy_number = _verify_text(
        "policy_number", extracted.policy_number, chunks_by_id, missing, flags
    )
    holder = _verify_text("holder", extracted.holder, chunks_by_id, missing, flags)
    product = _verify_product(
        "product", extracted.product, chunks_by_id, missing, flags
    )
    policy_period_start = _verify_date(
        "policy_period_start",
        extracted.policy_period_start,
        chunks_by_id,
        missing,
        flags,
    )
    first_inception = _verify_date(
        "first_inception",
        extracted.first_inception,
        chunks_by_id,
        missing,
        flags,
    )
    event_date = _verify_date(
        "event_date", extracted.event_date, chunks_by_id, missing, flags
    )
    claim_date = _verify_date(
        "claim_date", extracted.claim_date, chunks_by_id, missing, flags
    )
    decision_date = _verify_date(
        "decision_date", extracted.decision_date, chunks_by_id, missing, flags
    )
    claimed_amount = _verify_amount(
        "claimed_amount", extracted.claimed_amount, chunks_by_id, missing, flags
    )
    settled_amount = _verify_amount(
        "settled_amount", extracted.settled_amount, chunks_by_id, missing, flags
    )
    diagnosis = _verify_text(
        "diagnosis", extracted.diagnosis, chunks_by_id, missing, flags
    )
    decision_reason = _verify_text(
        "decision_reason", extracted.decision_reason, chunks_by_id, missing, flags
    )

    conflicts = tuple(item.strip() for item in extracted.conflicts if item.strip())
    policy = PolicyFacts(
        policy_number=policy_number,
        holder=holder,
        product=product,
        policy_period_start=policy_period_start,
        first_inception=first_inception,
        wordings=(),
        conflicts=conflicts,
        missing=tuple(missing),
    )
    facts = CaseFacts(
        policy=policy,
        event_date=event_date,
        claim_date=claim_date,
        decision_date=decision_date,
        claimed_amount=claimed_amount,
        settled_amount=settled_amount,
        diagnosis=diagnosis,
        decision_reason=decision_reason,
    )
    return facts, sorted(flags)


class DocumentPolicyLookup:
    """``PolicyLookup`` implementation backed by the local policy manifest.

    Resolves the base governing wording strictly from the verified ``product``
    and ``policy_period_start`` extracted from case documents; never uses
    ``first_inception``.
    """

    def __init__(self, policies_dir: Path) -> None:
        """Initialise the lookup against a policy directory containing ``manifest.json``.

        Args:
            policies_dir: Directory holding ``manifest.json``.
        """
        self._policies_dir = policies_dir

    async def lookup(self, *, case_id: str, stated: PolicyFacts) -> PolicyFacts:
        """Resolve the governing base wording from ``stated`` policy facts.

        Args:
            case_id: Case being investigated (unused by document-only lookup).
            stated: Policy facts extracted from case documents and verified.

        Returns:
            A new ``PolicyFacts`` with ``wordings`` populated when a wording is
            in force on ``stated.policy_period_start``, or ``wordings=()`` when
            product/period start is absent or outside every wording's effective
            window (adding ``"wording_in_force"`` to ``missing`` in the latter case).
        """
        del case_id
        if stated.product is None or stated.policy_period_start is None:
            return replace(stated, wordings=())

        product = stated.product.value
        period_start = stated.policy_period_start.value
        version = await asyncio.to_thread(
            wording_in_force,
            product,
            period_start,
            policies_dir=self._policies_dir,
        )
        if version is None:
            missing = (
                stated.missing
                if WORDING_IN_FORCE_MISSING in stated.missing
                else (*stated.missing, WORDING_IN_FORCE_MISSING)
            )
            return replace(stated, wordings=(), missing=missing)

        wording = GoverningWording(product=product, version=version, kind="base")
        missing = tuple(m for m in stated.missing if m != WORDING_IN_FORCE_MISSING)
        return replace(stated, wordings=(wording,), missing=missing)
