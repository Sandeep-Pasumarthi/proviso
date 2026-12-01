"""Replace the source insurers' identity in policy wordings with fictional Proviso.

The wordings are real public documents used as the policy text of a fictional
insurer. Every name, registration number and contact detail of the real
insurer is replaced before indexing, so the agent never cites SBI General or
ICICI Lombard and the policy text agrees with the case documents, which name
"Proviso General Insurance Ltd (fictional)".

The patterns are specific to the four source wordings. A wording from another
insurer needs its names added here.
"""

import re
from typing import Final

PROVISO_NAME: Final = "Proviso General Insurance Ltd (fictional)"

_RULES: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    # Full legal names first, so the brand rule below can't leave
    # "Insurance Company Limited" behind.
    (
        re.compile(
            r"\b(?:SBI General|ICICI Lombard(?: General| GIC)?)"
            r"(?: Insurance)?(?: Company| Co\.)?(?: Limited| Ltd\.?)?",
            re.IGNORECASE,
        ),
        PROVISO_NAME,
    ),
    (re.compile(r"\b(?:SBI|ICICI)\b"), "Proviso"),
    # Product and add-on UINs: SBIHLIP20180V011920,
    # IRDAN115RP0017V01200102/A0368V01200910.
    (
        re.compile(
            r"\b(?:[A-Z]{3}HL[IG]P\d{5}V\d{6}|IRDAN\d{3}[A-Z]{2}\d{4}V\d{8})"
            r"(?:/A\d{4}V\d{8})?\b"
        ),
        "[UIN]",
    ),
    # Corporate Identity Number: U66000MH2009PLC190546.
    (re.compile(r"\b[LU]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6}\b"), "[CIN]"),
    # IRDAI registration number: "IRDAI Reg No: 144", "IRDA Reg. No. 115".
    (
        re.compile(
            r"\b(IRDAI?\s+Reg(?:n|istration)?\.?\s*No\.?:?)\s*\d+", re.IGNORECASE
        ),
        r"\1 [number]",
    ),
    # Websites and email addresses on the insurers' domains.
    (
        re.compile(
            r"[\w.:/@-]*(?:sbigeneral\.in|icicilombard\.com)[\w/.-]*", re.IGNORECASE
        ),
        "[insurer website or email]",
    ),
    # Toll-free numbers: 1800-22-1111, 18001021111, 1800 2666.
    (re.compile(r"\b1800(?:[ -]?\d){4,8}\b"), "[insurer phone]"),
)


def mask_insurer(text: str) -> str:
    """Replace real insurer names and identifiers with fictional placeholders.

    Args:
        text: Policy wording text.

    Returns:
        The text with every rule applied in order.
    """
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text
