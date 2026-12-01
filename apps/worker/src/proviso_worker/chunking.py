"""Cut parsed documents into chunks ready for the index.

Policy wordings are cut at clause boundaries from the clause catalogue: each
catalogued clause starts a chunk, which runs until the next clause starts.
Every chunk carries its clause ID, its parent clause, the titles above it and
the definitions it relies on, and its text starts with a short header naming
the product, version and section, so v1 and v2 clauses that read alike still
embed differently.

Case documents are cut by page, because evidence is cited by page.

A chunk longer than MAX_CHUNK_CHARS is split at line breaks into parts that
share the same clause ID or page. llama-text-embed-v2 reads at most 2,048
tokens and silently drops the rest, so no part may come near that.
"""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

from proviso_worker.doctype import DocType
from proviso_worker.masking import mask_insurer
from proviso_worker.parsing import ParsedDocument
from proviso_worker.policy_catalogue import ClauseEntry, PolicyVersion

# About 750 tokens of English, well under the embedding model's 2,048-token limit.
MAX_CHUNK_CHARS: Final = 3000
# effective_to for a wording still in force. Dates are stored as YYYYMMDD
# numbers because Pinecone range filters ($lt, $gte) work on numbers only.
OPEN_ENDED: Final = 99991231
FRONT_MATTER_TITLE: Final = "Front matter (no clause ID)"

_QUOTES: Final = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}
)
_DEFINITION_TITLE: Final = re.compile(r"^Definition:\s*(?P<term>.+?)(?:\s*\(.*\))?$")
# Printed clause labels that can sit before an anchor on its line: "4.1.1",
# "(ii)", "a)", "VIII.", "IMT. 22. A.", "CHAPTER 7 -".
_LABEL_TOKEN: Final = (
    r"(?:[(\[]?\d+(?:\.\d+)*[)\].:]?"
    r"|[(\[]?(?:[ivxlcdm]+|[a-z])[)\].:]"
    r"|imt\.?|section|chapter|part|clause|-)"
)
_LABEL_PREFIX: Final = re.compile(rf"\s*(?:{_LABEL_TOKEN}(?:\s+|$))+", re.IGNORECASE)

MetadataValue = str | int | bool | list[str]


class CatalogueMismatchError(ValueError):
    """Raised when a catalogue anchor can't be found on its page. Retrying won't help."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """One unit of retrieval.

    Attributes:
        index: Position in the document, from 0. Stable for the same input,
            so chunk IDs built from it are too.
        text: Header and body: what gets embedded and keyword-indexed.
        metadata: Filterable fields. Pinecone metadata can't hold None, so
            absent values are left out rather than set to None.
    """

    index: int
    text: str
    metadata: dict[str, MetadataValue]


@dataclass(frozen=True, slots=True)
class _Span:
    """A run of the joined document text: [start, end) offsets."""

    start: int
    end: int


class _JoinedText:
    """All pages of a document joined with newlines, with page lookups by offset."""

    def __init__(self, document: ParsedDocument) -> None:
        self.page_starts: list[int] = []
        parts: list[str] = []
        offset = 0
        for page in document.pages:
            self.page_starts.append(offset)
            parts.append(page.text)
            offset += len(page.text) + 1
        self.text = "\n".join(parts)

    def page_at(self, offset: int) -> int:
        """1-based page number of the character at offset."""
        return bisect_right(self.page_starts, offset)

    def page_start(self, page: int) -> int:
        """Offset where a 1-based page starts; past the last page, the text's end."""
        if page > len(self.page_starts):
            return len(self.text)
        return self.page_starts[page - 1]


def chunk_policy(document: ParsedDocument, policy: PolicyVersion) -> list[Chunk]:
    """Cut a policy wording into clause chunks.

    Args:
        document: The parsed wording.
        policy: Its manifest entry and clause catalogue.

    Returns:
        Chunks in document order: any text before the first clause, then one
        or more chunks per catalogued clause.

    Raises:
        CatalogueMismatchError: If a clause's anchor is not found starting on
            its catalogued page, or two clauses start at the same place.
    """
    joined = _JoinedText(document)
    starts = _locate_clauses(joined, policy.clauses)
    by_id = {clause.id: clause for clause in policy.clauses}
    definitions = _definition_patterns(policy.clauses)
    effective_from = _as_number(policy.effective_from)
    effective_to = (
        _as_number(policy.effective_to + timedelta(days=1))
        if policy.effective_to
        else OPEN_ENDED
    )
    base: dict[str, MetadataValue] = {
        "kind": "policy",
        "product": policy.product,
        "version": policy.version,
        "effective_from": effective_from,
        "effective_to": effective_to,
    }
    in_force = f"in force {policy.effective_from.isoformat()} to " + (
        policy.effective_to.isoformat() if policy.effective_to else "date"
    )

    # At a shared start the outer clause sorts first and gets an empty span,
    # so the text goes to the innermost clause.
    ordered = sorted(starts.items(), key=lambda item: (item[1], item[0].count(".")))
    sections: list[tuple[ClauseEntry | None, _Span]] = []
    if ordered and joined.text[: ordered[0][1]].strip():
        sections.append((None, _Span(0, ordered[0][1])))
    for position, (clause_id, start) in enumerate(ordered):
        end = (
            ordered[position + 1][1]
            if position + 1 < len(ordered)
            else len(joined.text)
        )
        sections.append((by_id[clause_id], _Span(start, end)))

    chunks: list[Chunk] = []
    for clause, span in sections:
        if clause is None:
            titles = [FRONT_MATTER_TITLE]
            clause_meta: dict[str, MetadataValue] = {"title": FRONT_MATTER_TITLE}
        else:
            ancestors = _ancestors(clause.id, by_id)
            titles = [by_id[a].title for a in ancestors] + [clause.title]
            clause_meta = {"clause_id": clause.id, "title": clause.title}
            if ancestors:
                clause_meta["parent_id"] = ancestors[-1]
        section_path = " > ".join(titles)
        header = (
            f"{policy.name}, {policy.version} wording ({in_force}) > {section_path}"
        )
        parts = _split(joined, span)
        for number, part in enumerate(parts, 1):
            trimmed = _trim(joined, part)
            if trimmed is None:
                continue
            body = mask_insurer(joined.text[trimmed.start : trimmed.end])
            metadata: dict[str, MetadataValue] = {
                **base,
                **clause_meta,
                "section_path": section_path,
                "page_start": joined.page_at(trimmed.start),
                "page_end": joined.page_at(trimmed.end - 1),
                "part": number,
                "parts": len(parts),
            }
            terms = [
                term_id
                for term_id, pattern in definitions
                if pattern.search(body) and term_id != clause_meta.get("clause_id")
            ]
            if terms:
                metadata["defined_terms"] = terms
            suffix = f" (part {number} of {len(parts)})" if len(parts) > 1 else ""
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=f"{header}{suffix}\n\n{body}",
                    metadata=metadata,
                )
            )
    return chunks


def chunk_case_document(
    document: ParsedDocument, *, case_id: str, doc_id: str, doc_type: DocType
) -> list[Chunk]:
    """Cut a case document into one chunk per page (or several for a long page).

    Pages with no text, such as an OCR page that returned nothing, are skipped.

    Args:
        document: The parsed document.
        case_id: The case it belongs to, such as "C018".
        doc_id: The document's ID, such as "C018-D08".
        doc_type: Its inferred type.

    Returns:
        Chunks in page order.
    """
    label = doc_type.replace("_", " ")
    chunks: list[Chunk] = []
    joined = _JoinedText(document)
    for page in document.pages:
        start = joined.page_start(page.number)
        parts = _split(joined, _Span(start, start + len(page.text)))
        for number, part in enumerate(parts, 1):
            trimmed = _trim(joined, part)
            if trimmed is None:
                continue
            body = joined.text[trimmed.start : trimmed.end]
            suffix = f", part {number} of {len(parts)}" if len(parts) > 1 else ""
            header = f"Case {case_id}, document {doc_id} ({label}), page {page.number}{suffix}"
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=f"{header}\n\n{body}",
                    metadata={
                        "kind": "case",
                        "case_id": case_id,
                        "doc_id": doc_id,
                        "doc_type": doc_type,
                        "page_start": page.number,
                        "page_end": page.number,
                        "source": page.source,
                        "part": number,
                        "parts": len(parts),
                    },
                )
            )
    return chunks


def _locate_clauses(
    joined: _JoinedText, clauses: Sequence[ClauseEntry]
) -> dict[str, int]:
    """Find where each clause starts: the first match of its anchor that starts on its page.

    Matching ignores case, curly quotes and line wrapping, like
    ``evals.corpus check-clauses``. Page and anchor are matched together
    because some anchors appear more than once in a wording.
    """
    searchable, origin = _searchable(joined.text)
    starts: dict[str, int] = {}
    taken: dict[int, str] = {}
    for clause in clauses:
        anchor = " ".join(clause.anchor.translate(_QUOTES).casefold().split())
        page_from = bisect_left(origin, joined.page_start(clause.page))
        page_to = bisect_left(origin, joined.page_start(clause.page + 1))
        found = searchable.find(anchor, page_from)
        if found == -1 or found >= page_to:
            raise CatalogueMismatchError(
                f"{clause.id}: anchor {clause.anchor!r} not found on page {clause.page}"
            )
        start = _with_label(joined.text, origin[found])
        # A clause and its first sub-clause can share an anchor ("4.1.1 i. Room
        # rent..."). Any other pair starting at the same place is a catalogue error.
        other = taken.get(start)
        if other and not _nested(other, clause.id):
            raise CatalogueMismatchError(
                f"{clause.id} and {other} start at the same place"
            )
        taken[start] = clause.id
        starts[clause.id] = start
    return starts


def _with_label(text: str, start: int) -> int:
    """Move a clause start back to its printed label, if one comes just before it.

    The label can sit before the anchor on its line ("4.1.1 Room rent") or
    alone on the line above ("7.5" then "Maternity..."). Starting at the label
    keeps the clause number with its clause instead of at the end of the
    previous chunk.
    """
    line_start = text.rfind("\n", 0, start) + 1
    if line_start < start and not _LABEL_PREFIX.fullmatch(text, line_start, start):
        return start
    if line_start > 0:
        above = text.rfind("\n", 0, line_start - 1) + 1
        if _LABEL_PREFIX.fullmatch(text, above, line_start - 1):
            return above
    return line_start


def _nested(first: str, second: str) -> bool:
    """True when one clause ID sits below the other in the clause path."""
    return second.startswith(f"{first}.") or first.startswith(f"{second}.")


def _searchable(text: str) -> tuple[str, list[int]]:
    """Casefold, straighten quotes and collapse whitespace, keeping each character's source offset."""
    chars: list[str] = []
    origin: list[int] = []
    pending_space = False
    for index, char in enumerate(text.translate(_QUOTES)):
        if char.isspace():
            pending_space = bool(chars)
            continue
        if pending_space:
            chars.append(" ")
            origin.append(index)
            pending_space = False
        for folded in char.casefold():
            chars.append(folded)
            origin.append(index)
    return "".join(chars), origin


def _split(joined: _JoinedText, span: _Span) -> list[_Span]:
    """Split a span at line breaks into parts of at most MAX_CHUNK_CHARS."""
    if span.end - span.start <= MAX_CHUNK_CHARS:
        return [span]
    parts: list[_Span] = []
    start = span.start
    while span.end - start > MAX_CHUNK_CHARS:
        limit = start + MAX_CHUNK_CHARS
        cut = joined.text.rfind("\n", start + 1, limit)
        if cut == -1:
            # One line longer than the limit: cut at its last space instead.
            cut = joined.text.rfind(" ", start + 1, limit)
        if cut == -1:
            cut = limit
        parts.append(_Span(start, cut))
        start = cut
    parts.append(_Span(start, span.end))
    return parts


def _trim(joined: _JoinedText, span: _Span) -> _Span | None:
    """The span without leading and trailing whitespace, or None if it is blank."""
    segment = joined.text[span.start : span.end]
    stripped = segment.strip()
    if not stripped:
        return None
    start = span.start + len(segment) - len(segment.lstrip())
    return _Span(start, start + len(stripped))


def _ancestors(clause_id: str, by_id: dict[str, ClauseEntry]) -> list[str]:
    """Catalogued clauses above this one, outermost first (health:v1:9 for health:v1:9.1.1)."""
    head, _, path = clause_id.rpartition(":")
    pieces = path.split(".")
    candidates = (f"{head}:{'.'.join(pieces[:n])}" for n in range(1, len(pieces)))
    return [candidate for candidate in candidates if candidate in by_id]


def _definition_patterns(
    clauses: Sequence[ClauseEntry],
) -> list[tuple[str, re.Pattern[str]]]:
    """Patterns for each catalogued definition's term, as used in policy text.

    Policy wordings capitalise a defined term ("Hospital", "Break in Policy"),
    so the first letter must be a capital; the rest ignores case and wrapping.
    """
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for clause in clauses:
        match = _DEFINITION_TITLE.match(clause.title)
        if not match:
            continue
        first, *rest = match.group("term").split()
        words = [re.escape(first[1:]), *(re.escape(word) for word in rest)]
        pattern = (
            rf"(?<!\w){re.escape(first[0].upper())}(?i:{r'\s+'.join(words)})(?!\w)"
        )
        patterns.append((clause.id, re.compile(pattern)))
    return patterns


def _as_number(day: date) -> int:
    """A date as a YYYYMMDD number."""
    return day.year * 10000 + day.month * 100 + day.day
