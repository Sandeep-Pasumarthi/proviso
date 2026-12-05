"""Pure text, prompt-block and SOP helpers shared by agent nodes.

Case document chunks are untrusted evidence, never instructions. Rendering them
into explicit ``<case_document>`` blocks neutralises any embedded closing tag
so document content cannot break out of its block.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from proviso_core.agent.state import CaseChunk

# Character-based token estimate used for case-mode routing and digest sizing.
CHARS_PER_TOKEN: Final = 4

_CLOSING_TAG_RE: Final = re.compile(r"</case_document>", re.IGNORECASE)
_NEUTRALISED_CLOSING_TAG: Final = "</case_document_>"


def estimate_tokens(text: str) -> int:
    """Return a rough character-based token estimate for ``text``.

    Uses ``ceil(len(text) / CHARS_PER_TOKEN)``. This is an estimate for routing
    and budget sizing, not an exact model tokenizer count.

    Args:
        text: Input string to estimate.

    Returns:
        Non-negative estimated token count (``0`` for the empty string).
    """
    if not text:
        return 0
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def render_case_blocks(chunks: Sequence[CaseChunk]) -> str:
    """Render case chunks in order as delimited ``<case_document>`` XML-like blocks.

    Neutralises only embedded ``</case_document>`` closing tags inside chunk
    text (replacing them with ``</case_document_>``) so a document cannot close
    its own evidence block, while leaving other angle brackets untouched.

    Args:
        chunks: Case chunks in the order they should be presented to the model.

    Returns:
        Blocks separated by blank lines, or ``""`` if ``chunks`` is empty.
    """
    blocks: list[str] = []
    for chunk in chunks:
        doc_type = chunk.doc_type if chunk.doc_type is not None else "unknown"
        pages = (
            f"{chunk.page_start}"
            if chunk.page_start == chunk.page_end
            else f"{chunk.page_start}-{chunk.page_end}"
        )
        safe_text = _CLOSING_TAG_RE.sub(_NEUTRALISED_CLOSING_TAG, chunk.text)
        blocks.append(
            f'<case_document chunk_id="{chunk.id}" doc_id="{chunk.doc_id}" '
            f'doc_type="{doc_type}" pages="{pages}">\n'
            f"{safe_text}\n"
            "</case_document>"
        )
    return "\n\n".join(blocks)


def normalise_ws(text: str) -> str:
    """Collapse runs of whitespace to single spaces, strip ends, and casefold.

    Args:
        text: Input text.

    Returns:
        Whitespace-normalised, casefolded string.
    """
    return " ".join(text.casefold().split())


@functools.lru_cache(maxsize=32)
def _read_sop_file(path: Path) -> str:
    """Read and cache a resolved SOP markdown file as UTF-8 text."""
    return path.read_text(encoding="utf-8")


def load_sop(sops_dir: Path, name: str) -> str:
    """Load and cache an SOP markdown file from ``sops_dir``.

    Args:
        sops_dir: Directory holding the SOP markdown files.
        name: Plain filename inside ``sops_dir`` (e.g. ``"complaint-handling.md"``).

    Returns:
        UTF-8 text of the SOP file.

    Raises:
        ValueError: If ``name`` is empty or contains path separators / traversal.
        FileNotFoundError: If the SOP file does not exist in ``sops_dir``.
    """
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"invalid SOP filename {name!r}")
    path = (sops_dir / name).resolve()
    return _read_sop_file(path)
