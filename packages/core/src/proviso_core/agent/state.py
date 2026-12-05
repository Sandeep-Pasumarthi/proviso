"""Agent state: the typed graph state, the values it carries, and its reducers.

Values inside the state are frozen dataclasses so nodes can't mutate what another node produced.
Keys written by parallel ``investigate_issue`` branches use reducers that are order-independent:
branches finish in any order, and the merged state must be the same every run.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Annotated, Literal, TypedDict

CaseMode = Literal["whole", "search"]
"""``whole``: every case chunk is in state. ``search``: the case is too big, so a digest stands in
for it and each issue searches the case (D20)."""

EvidenceSource = Literal["policy", "case"]
Grade = Literal["relevant", "partial", "irrelevant"]
IssueStatus = Literal[
    "sufficient",
    "insufficient_evidence",
    "no_wording_in_force",
    "deadline",
    "error",
]
WordingKind = Literal["base", "rider", "endorsement"]


@dataclass(frozen=True, slots=True)
class CaseChunk:
    """One chunk of a case document, as loaded from the case namespace.

    A chunk covers a page range; never assume one chunk is one page.

    Attributes:
        id: Pinecone record ID (``{case_id}/{doc_id}#{n}``).
        doc_id: Case document ID, such as ``C001-D03``.
        doc_type: Document type inferred at ingestion; a hint only, never a gate.
        page_start: 1-based first page.
        page_end: 1-based last page.
        part: Part number when a page was split, else ``None``.
        text: Chunk text. Untrusted document content, never instructions.
    """

    id: str
    doc_id: str
    doc_type: str | None
    page_start: int
    page_end: int
    part: int | None
    text: str


@dataclass(frozen=True, slots=True)
class CaseDocument:
    """One document of a case, as seen when the run started.

    Attributes:
        doc_id: Case document ID.
        doc_type: Inferred document type, or ``None``.
        chunk_count: Chunks found in the index for this document.
        expected_chunks: Chunks the worker recorded, or ``None`` when unknown.
    """

    doc_id: str
    doc_type: str | None
    chunk_count: int
    expected_chunks: int | None


@dataclass(frozen=True, slots=True)
class CaseSnapshot:
    """What the case looked like when the run started, so a run never silently uses a partial case.

    Attributes:
        documents: Documents found, sorted by ``doc_id``.
        fingerprint: Stable hash of the chunk IDs and texts that were loaded.
        flags: Problems found, such as a document not yet ready or missing chunks.
    """

    documents: tuple[CaseDocument, ...]
    fingerprint: str
    flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FactSource:
    """Where a fact came from: a verbatim quote from one case chunk (or an external system).

    Attributes:
        system: ``documents`` for extraction, or the name of an external system.
        chunk_id: Case chunk ID the quote comes from, or ``None`` for an external system.
        doc_id: Case document ID, or ``None`` for an external system.
        quote: Verbatim text containing the value, verified in code.
    """

    system: str
    chunk_id: str | None
    doc_id: str | None
    quote: str


@dataclass(frozen=True, slots=True)
class SourcedText:
    """A text fact with its source."""

    value: str
    source: FactSource


@dataclass(frozen=True, slots=True)
class SourcedDate:
    """A date fact with its source."""

    value: date
    source: FactSource


@dataclass(frozen=True, slots=True)
class SourcedAmount:
    """A rupee amount (whole rupees) with its source."""

    value: int
    source: FactSource


@dataclass(frozen=True, slots=True)
class GoverningWording:
    """One wording that governs the policy: the base wording now; riders and endorsements later.

    Attributes:
        product: Product key, such as ``health``.
        version: Wording version in force, such as ``v2``.
        kind: Base wording, rider or endorsement.
    """

    product: str
    version: str
    kind: WordingKind


@dataclass(frozen=True, slots=True)
class PolicyFacts:
    """The facts that pick the governing wording, each with its source (D23).

    Attributes:
        policy_number: Policy number, or ``None`` if not found.
        holder: Policyholder name, or ``None``.
        product: Product key, or ``None``.
        policy_period_start: Start of the current policy period, which selects the wording version.
        first_inception: First inception / continuous-cover date. Never used to select the wording.
        wordings: Governing wordings resolved from product and period start; empty if unresolved.
        conflicts: Human-readable descriptions of sources that disagree.
        missing: Names of facts that could not be established.
    """

    policy_number: SourcedText | None
    holder: SourcedText | None
    product: SourcedText | None
    policy_period_start: SourcedDate | None
    first_inception: SourcedDate | None
    wordings: tuple[GoverningWording, ...]
    conflicts: tuple[str, ...]
    missing: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CaseFacts:
    """Facts extracted from the case documents, each with a verified source.

    Attributes:
        policy: Policy facts after the ``PolicyLookup`` resolved them.
        event_date: Date of the loss, admission or accident.
        claim_date: Date the claim was filed.
        decision_date: Date of the insurer's decision letter.
        claimed_amount: Amount claimed, in rupees.
        settled_amount: Amount paid or approved, in rupees.
        diagnosis: Diagnosis or nature of loss.
        decision_reason: The insurer's stated reason for rejection or deduction.
    """

    policy: PolicyFacts
    event_date: SourcedDate | None
    claim_date: SourcedDate | None
    decision_date: SourcedDate | None
    claimed_amount: SourcedAmount | None
    settled_amount: SourcedAmount | None
    diagnosis: SourcedText | None
    decision_reason: SourcedText | None


@dataclass(frozen=True, slots=True)
class Issue:
    """One disputed issue to investigate.

    Attributes:
        issue_id: Stable ID within the run (``I1``, ``I2``, ...).
        title: Short statement of the issue.
        policy_queries: Queries for the policy wording; identifiers kept verbatim.
        case_queries: Queries for the case (search mode only); identifiers kept verbatim.
        case_refs: Case chunk IDs relevant to the issue (whole mode only), validated on load.
    """

    issue_id: str
    title: str
    policy_queries: tuple[str, ...]
    case_queries: tuple[str, ...]
    case_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """One graded chunk found for one issue.

    Attributes:
        issue_id: Issue it was found for.
        source: Policy wording or case file.
        chunk_id: Pinecone record ID.
        attempt: 1 for the first retrieval, 2 after one rewrite.
        rank: 1-based rank within its retrieval.
        grade: Grader label.
        clause_id: Clause ID for policy chunks, else ``None``.
        doc_id: Case document ID for case chunks, else ``None``.
        page_start: First page, or ``None`` when unknown.
        page_end: Last page, or ``None`` when unknown.
        text: Chunk text (untrusted document content).
    """

    issue_id: str
    source: EvidenceSource
    chunk_id: str
    attempt: int
    rank: int
    grade: Grade
    clause_id: str | None
    doc_id: str | None
    page_start: int | None
    page_end: int | None
    text: str


@dataclass(frozen=True, slots=True)
class IssueOutcome:
    """How one issue's investigation went: the per-issue iteration log.

    Attributes:
        issue_id: Issue ID.
        status: Final status of the investigation.
        attempts: Retrieval attempts made (1 + rewrites).
        rewrites: Query rewrites made.
        queries: Every query sent, in order.
        relevant: Chunks graded relevant in the final attempt.
        partial: Chunks graded partial in the final attempt.
        irrelevant: Chunks graded irrelevant in the final attempt.
        reranked: Whether every search in this issue was reranked.
        latency_ms: Wall-clock time spent on the issue.
        cost_usd: Model and rerank cost for the issue, when known.
        note: Grader's note on what is missing, or the error, else ``None``.
    """

    issue_id: str
    status: IssueStatus
    attempts: int
    rewrites: int
    queries: tuple[str, ...]
    relevant: int
    partial: int
    irrelevant: int
    reranked: bool
    latency_ms: float
    cost_usd: float | None
    note: str | None


class IssueTask(TypedDict):
    """Payload sent to one ``investigate_issue`` branch. Carries no case text."""

    run_id: str
    case_id: str
    case_mode: CaseMode
    issue: Issue
    policy: PolicyFacts


def evidence_sort_key(item: EvidenceItem) -> tuple[str, str, int, int, str]:
    """Return the total order evidence is kept in: issue, source, attempt, rank, chunk ID."""
    return (item.issue_id, item.source, item.attempt, item.rank, item.chunk_id)


def add_evidence(
    left: list[EvidenceItem] | None, right: list[EvidenceItem] | None
) -> list[EvidenceItem]:
    """Merge evidence from parallel branches: concatenate, then sort by ``evidence_sort_key``.

    Order-independent: any interleaving of branch updates yields the same list.
    """
    return sorted([*(left or ()), *(right or ())], key=evidence_sort_key)


def add_outcomes(
    left: list[IssueOutcome] | None, right: list[IssueOutcome] | None
) -> list[IssueOutcome]:
    """Merge issue outcomes from parallel branches, sorted by ``issue_id``; order-independent."""
    return sorted(
        [*(left or ()), *(right or ())],
        key=lambda o: (o.issue_id, o.attempts, o.rewrites, o.status),
    )


def add_flags(left: list[str] | None, right: list[str] | None) -> list[str]:
    """Merge run-level flags: union, sorted; order-independent and idempotent."""
    return sorted(set(left or ()) | set(right or ()))


class CaseState(TypedDict, total=False):
    """Graph state for one agent run over one case.

    ``total=False`` because nodes fill keys as the run progresses; each node returns only the
    keys it writes.
    """

    run_id: str
    case_id: str
    case_mode: CaseMode
    case_tokens: int
    case_chunks: list[CaseChunk]
    """Every case chunk in whole mode; the digest chunks in search mode."""
    snapshot: CaseSnapshot
    facts: CaseFacts
    complaint_type: str
    issues: list[Issue]
    evidence: Annotated[list[EvidenceItem], add_evidence]
    outcomes: Annotated[list[IssueOutcome], add_outcomes]
    flags: Annotated[list[str], add_flags]
