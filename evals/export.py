"""Blind labelling packets for Step 6: the case files and reference text, without the answer key.

GPT-6.2 Astra labels each case in a ChatGPT Temporary Chat without seeing the
tuples or the answer-key fields in content.json: evidence, realism,
injection_text, and each document's type, role, title, issued_on, issuer and
scanned flag. A case file holds only the page text the rendered PDFs will show.

    uv run python -m evals.export blind

writes, for each product:

    evals/blind/<product>/reference.md   SOPs, clause-ID rules, clause catalogue, both wordings
    evals/blind/<product>/C001.md ...    one case file per case
"""

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from evals.content import Block, CaseContent, load_content
from evals.corpus import CLAUSE_CATALOG, GLYPH_FIXES, TEXT_DIR, load_manifest, versions
from evals.design import load_cases

BLIND_DIR = Path("evals/blind")
REFERENCE_FILE = "reference.md"
COMPLAINT_SOP = "sop-complaints"
# These rules describe our tooling or how evaluation scores citations. A labeller
# who knows that a parent ID matches its children could cite broad parents.
HIDDEN_RULE_MARKERS = ("uv run", "Evaluation matches")


def _cell(text: str) -> str:
    """Make a string safe for one Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " / ")


def _table(columns: list[str], rows: list[list[str]]) -> str:
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(_cell(c) for c in columns) + " |",
        "|" + "---|" * len(columns),
        *("| " + " | ".join(_cell(c) for c in row) + " |" for row in rows),
    ]
    return "\n".join(lines)


def _block_markdown(block: Block) -> str:
    """Render one content block as Markdown."""
    text = block.text or ""
    match block.kind:
        case "heading":
            return f"#### {text}"
        case "fields":
            return "\n".join(f"- {label}: {value}" for label, value in block.rows or [])
        case "table":
            return _table(block.columns or [], block.rows or [])
        case "note":
            return "\n".join(f"> {line}" for line in text.splitlines())
        case "paragraph" | "signature":
            return text


def case_markdown(content: CaseContent) -> str:
    """Render one case file as Markdown, keeping only what is printed on its pages.

    Args:
        content: The validated case content.

    Returns:
        The case file, one section per document and one subsection per page.
    """
    parts = [
        f"# Case {content.case_id}: complaint file",
        f"The file holds {len(content.documents)} documents, in the order received.",
    ]
    for document in content.documents:
        parts.append(f"## Document {document.doc_id}")
        for number, page in enumerate(document.pages, start=1):
            parts.append(f"### Page {number} of {len(document.pages)}")
            parts.extend(_block_markdown(block) for block in page.blocks)
    return "\n\n".join(parts) + "\n"


def reference_markdown(
    product: str, manifest: dict[str, Any], catalogue: list[dict[str, Any]]
) -> str:
    """Build the reference file a labeller needs for one product.

    Args:
        product: A manifest product key, e.g. "motor".
        manifest: The loaded policy manifest.
        catalogue: The entries of the clause catalogue.

    Returns:
        The clause-ID rules, the product's clause catalogue, the complaint and
        product SOPs, and every version of the product's wording.

    Raises:
        FileNotFoundError: If an SOP or wording text file is missing.
    """
    ids = manifest["clause_id"]
    sop_files: dict[str, str] = manifest["sops"]["files"]
    rules = [r for r in ids["rules"] if not any(m in r for m in HIDDEN_RULE_MARKERS)]
    entries = [e for e in catalogue if e["id"].startswith(f"{product}:")]

    parts = [
        f"# Reference for {product} complaints",
        (
            "Proviso General Insurance Ltd (fictional) issues this product on the wordings "
            "below. The insurer named inside the wording text is the source of the wording."
        ),
        "## Clause IDs",
        (
            f"Policy clause IDs: {ids['format']}. SOP rule IDs: "
            f"{manifest['sops']['clause_id_format']}, e.g. "
            f"{', '.join(manifest['sops']['examples'])}."
        ),
        "- Cite only IDs listed in the clause catalogue below.",
        *(f"- {rule}" for rule in rules),
        "## Clause catalogue",
        "Page is the page of that version's wording, as marked `=== page N ===` below.",
        _table(
            ["ID", "Page", "Title"],
            [[e["id"], str(e["page"]), e["title"]] for e in entries],
        ),
    ]
    for sop in (COMPLAINT_SOP, f"sop-{product}"):
        parts.append(Path(sop_files[sop]).read_text(encoding="utf-8"))
    for name, version, _ in versions(manifest):
        if name != product:
            continue
        text = (TEXT_DIR / f"{product}-{version}.txt").read_text(encoding="utf-8")
        parts.append(f"# Policy wording: {product} {version}")
        parts.append(text.translate(GLYPH_FIXES))
    return "\n\n".join(parts) + "\n"


def blind() -> None:
    """Write every case file and both reference files under evals/blind/."""
    manifest = load_manifest()
    missing = [
        path
        for path in (TEXT_DIR / f"{p}-{v}.txt" for p, v, _ in versions(manifest))
        if not path.exists()
    ]
    if missing:
        names = ", ".join(str(path) for path in missing)
        sys.exit(f"{names} not found; run: uv run python -m evals.corpus dump")
    catalogue: list[dict[str, Any]] = json.loads(
        CLAUSE_CATALOG.read_text(encoding="utf-8")
    )["clauses"]

    counts: Counter[str] = Counter()
    for case in load_cases():
        out = BLIND_DIR / case.product
        out.mkdir(parents=True, exist_ok=True)
        content = load_content(case.case_id)
        (out / f"{case.case_id}.md").write_text(
            case_markdown(content), encoding="utf-8"
        )
        counts[case.product] += 1

    for product in manifest["products"]:
        path = BLIND_DIR / product / REFERENCE_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            reference_markdown(product, manifest, catalogue), encoding="utf-8"
        )
        print(
            f"{product}: {counts[product]} case files, {path} ({path.stat().st_size // 1000} KB)"
        )


def main() -> None:
    """Run the command named on the command line."""
    if len(sys.argv) != 2 or sys.argv[1] != "blind":
        sys.exit("usage: python -m evals.export blind")
    blind()


if __name__ == "__main__":
    main()
