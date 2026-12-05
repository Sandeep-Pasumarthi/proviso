"""Policy wording grounding and identifier stripping for planned and rewritten queries.

Allows policy search queries to reference clause labels and codes that appear in
the governing policy wording(s) even when absent from the case file, while
stripping unverified identifiers instead of discarding otherwise useful queries.
Wording text and query strings are never logged.
"""

from __future__ import annotations

import functools
import json
import logging
import re
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from proviso_core.agent.state import GoverningWording
from proviso_core.retrieval import CLAUSE_KEYWORDS_PATTERN, is_clause_reference

logger = logging.getLogger(__name__)

CLAUSES_FILE: Final = "clauses.json"
TEXT_SUBDIR: Final = "text"

_LEADING_CLAUSE_KEYWORD_RE: Final = re.compile(
    rf"^{CLAUSE_KEYWORDS_PATTERN}\s+",
    re.IGNORECASE,
)
_PAREN_GROUP_RE: Final = re.compile(r"\(([^()]+)\)")
_MULTI_DOT_RE: Final = re.compile(r"\.+")
_WHITESPACE_RE: Final = re.compile(r"\s+")
# PDF extraction splits codes at line ends ("Code- Excl04"); join around "-" and "/".
_SPACED_JOINER_RE: Final = re.compile(r"\s*([-/])\s*")
_EMPTY_PARENS_RE: Final = re.compile(r"\(\s*\)")
_DANGLING_SPACED_PUNCT_RE: Final = re.compile(r"\s+[,;:]")
_REPEATED_PUNCT_RE: Final = re.compile(r"([,;:])[,;:]+")
_REPEATED_DASH_RE: Final = re.compile(r"-\s+-")
_OPEN_PAREN_PUNCT_RE: Final = re.compile(r"\(\s*[,;:\-]+\s*")
_CLOSE_PAREN_PUNCT_RE: Final = re.compile(r"\s*[,;:\-]+\s*\)")
_SPACE_BEFORE_CLOSE_PAREN_RE: Final = re.compile(r"\s+\)")
_SPACE_AFTER_OPEN_PAREN_RE: Final = re.compile(r"\(\s+")


@dataclass(frozen=True, slots=True)
class _LoadedWording:
    """Cached clause labels and normalised plain text for one wording version."""

    labels: frozenset[str]
    text: str


def _normalize_text(text: str) -> str:
    """Casefold, collapse whitespace and drop spaces around ``-`` and ``/``."""
    return _SPACED_JOINER_RE.sub(r"\1", " ".join(text.casefold().split()))


def _contains_whole_token(normalized_text: str, normalized_needle: str) -> bool:
    """Return True if ``normalized_needle`` appears outside a longer alphanumeric run."""
    if not normalized_text or not normalized_needle:
        return False
    pattern = rf"(?<![^\W_]){re.escape(normalized_needle)}(?![^\W_])"
    return re.search(pattern, normalized_text) is not None


def _extract_clause_label(term: str) -> str:
    """Extract the normalised clause label from a clause reference string.

    Strips any leading clause keyword, casefolds, converts parenthesised
    sub-labels ``(x)`` into ``.x`` segments, and removes leading dots.
    """
    without_keyword = _LEADING_CLAUSE_KEYWORD_RE.sub("", term.strip())
    dotted = _PAREN_GROUP_RE.sub(r".\1", without_keyword.casefold())
    return _MULTI_DOT_RE.sub(".", dotted).lstrip(".")


def _expand_catalogue_labels(raw_labels: Iterable[str]) -> frozenset[str]:
    """Build matchable labels: exact labels plus single alphabetic-prefix strips."""
    expanded: set[str] = set()
    for raw in raw_labels:
        folded = raw.casefold()
        if not folded:
            continue
        expanded.add(folded)
        first, sep, rest = folded.partition(".")
        if sep and first.isalpha() and rest:
            expanded.add(rest)
    return frozenset(expanded)


class WordingCatalogue:
    """Clause labels and text of each policy wording version, loaded once from ``policies_dir``."""

    def __init__(self, policies_dir: Path) -> None:
        """Initialise a lazy policy wording catalogue rooted at ``policies_dir``.

        Args:
            policies_dir: Directory containing ``clauses.json`` and ``text/``.
        """
        self._policies_dir = policies_dir
        self._lock = threading.Lock()
        self._catalogue_by_wording: dict[tuple[str, str], frozenset[str]] | None = None
        self._wordings: dict[tuple[str, str], _LoadedWording] = {}

    def _load_catalogue_locked(self) -> dict[tuple[str, str], frozenset[str]]:
        """Read ``clauses.json`` once (caller holds ``self._lock``)."""
        if self._catalogue_by_wording is not None:
            return self._catalogue_by_wording

        clauses_path = self._policies_dir / CLAUSES_FILE
        grouped: dict[tuple[str, str], list[str]] = {}
        try:
            raw = clauses_path.read_text(encoding="utf-8")
            payload = json.loads(raw)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "policy clause catalogue unavailable",
                extra={
                    "policies_dir": str(self._policies_dir),
                    "error_type": type(exc).__name__,
                },
            )
            self._catalogue_by_wording = {}
            return self._catalogue_by_wording

        clauses = payload.get("clauses") if isinstance(payload, dict) else None
        if not isinstance(clauses, list):
            logger.warning(
                "policy clause catalogue has unexpected format",
                extra={"policies_dir": str(self._policies_dir)},
            )
            self._catalogue_by_wording = {}
            return self._catalogue_by_wording

        for entry in clauses:
            if not isinstance(entry, dict):
                continue
            clause_id = entry.get("id")
            if not isinstance(clause_id, str):
                continue
            parts = clause_id.split(":", 2)
            if len(parts) != 3 or not all(parts):
                continue
            product, version, label = parts
            grouped.setdefault((product, version), []).append(label)

        self._catalogue_by_wording = {
            key: _expand_catalogue_labels(labels) for key, labels in grouped.items()
        }
        return self._catalogue_by_wording

    def _load_wording(self, product: str, version: str) -> _LoadedWording:
        """Lazily load and cache labels and normalised text for ``(product, version)``."""
        key = (product, version)
        with self._lock:
            cached = self._wordings.get(key)
            if cached is not None:
                return cached

            catalogue = self._load_catalogue_locked()
            labels = catalogue.get(key)
            if labels is None:
                logger.warning(
                    "wording absent from clause catalogue",
                    extra={"product": product, "version": version},
                )
                labels = frozenset()

            text_path = self._policies_dir / TEXT_SUBDIR / f"{product}-{version}.txt"
            try:
                raw_text = text_path.read_text(encoding="utf-8")
                normalized_text = _normalize_text(raw_text)
            except OSError:
                logger.warning(
                    "wording text file missing",
                    extra={"product": product, "version": version},
                )
                normalized_text = ""

            loaded = _LoadedWording(labels=labels, text=normalized_text)
            self._wordings[key] = loaded
            return loaded

    def is_grounded(self, term: str, wordings: Sequence[GoverningWording]) -> bool:
        """Return whether ``term`` is grounded in any of ``wordings``.

        A term is grounded in a wording when either:
        - The normalised term appears in the wording's normalised text as a
          whole token (not inside a longer alphanumeric run); or
        - ``term`` is a clause reference (:func:`is_clause_reference`) whose
          extracted label matches a catalogue label for that wording (exact or
          with one leading alphabetic segment removed) or appears as a whole
          token in the wording text.

        Args:
            term: Identifier string extracted from a policy query.
            wordings: Governing policy wordings in force for the case.

        Returns:
            ``True`` if grounded in at least one wording; ``False`` when
            ``wordings`` is empty or ``term`` is ungrounded.
        """
        if not wordings:
            return False

        normalized_term = _normalize_text(term)
        if not normalized_term:
            return False

        clause_ref = is_clause_reference(term)
        label = _extract_clause_label(term) if clause_ref else ""

        for wording in wordings:
            loaded = self._load_wording(wording.product, wording.version)
            if _contains_whole_token(loaded.text, normalized_term):
                return True
            if clause_ref and label:
                if label in loaded.labels:
                    return True
                if _contains_whole_token(loaded.text, label):
                    return True

        return False


@functools.lru_cache(maxsize=4)
def get_wording_catalogue(policies_dir: Path) -> WordingCatalogue:
    """Return a cached :class:`WordingCatalogue` for ``policies_dir``.

    Args:
        policies_dir: Directory containing policy ``clauses.json`` and ``text/``.

    Returns:
        Cached :class:`WordingCatalogue` instance.
    """
    return WordingCatalogue(policies_dir)


def strip_identifiers(query: str, terms: Iterable[str]) -> str:
    """Remove exact identifier substrings from ``query`` and tidy leftover punctuation.

    Removes every exact, case-sensitive occurrence of each term in ``terms``,
    then collapses whitespace and removes punctuation left dangling (such as
    ``" ,"``, ``";;"``, empty ``"()"`` and leading/trailing ``,;:-`` or
    unmatched parentheses).

    Args:
        query: Original search query string.
        terms: Identifier substrings to remove verbatim.

    Returns:
        Tidied query string (possibly empty if nothing meaningful remained).
    """
    unique_terms = sorted(
        {term for term in terms if term},
        key=len,
        reverse=True,
    )
    text = query
    for term in unique_terms:
        text = text.replace(term, "")

    while True:
        prev = text
        text = _WHITESPACE_RE.sub(" ", text).strip()
        text = _OPEN_PAREN_PUNCT_RE.sub("(", text)
        text = _CLOSE_PAREN_PUNCT_RE.sub(")", text)
        text = _EMPTY_PARENS_RE.sub(" ", text)
        text = _DANGLING_SPACED_PUNCT_RE.sub("", text)
        text = _REPEATED_PUNCT_RE.sub(r"\1", text)
        text = _REPEATED_DASH_RE.sub("-", text)
        text = _SPACE_BEFORE_CLOSE_PAREN_RE.sub(")", text)
        text = _SPACE_AFTER_OPEN_PAREN_RE.sub("(", text)
        text = text.lstrip(" ,;:-)").rstrip(" ,;:-(")
        if text.startswith("(") and text.count("(") > text.count(")"):
            text = text[1:]
        if text.endswith(")") and text.count(")") > text.count("("):
            text = text[:-1]
        text = _WHITESPACE_RE.sub(" ", text).strip()
        if text == prev:
            break

    return text
