"""Where the facts that pick the governing wording come from (D23).

``extract_facts`` reads what the case documents *say* about the policy. A ``PolicyLookup`` then
resolves the facts the run will use. Today the documents are the only source
(``DocumentPolicyLookup``). In production a policy-admin-system lookup by policy number becomes the
source of truth and the document facts become a cross-check, with any mismatch recorded as a
conflict.
"""

from __future__ import annotations

from typing import Protocol

from proviso_core.agent.state import PolicyFacts


class PolicyLookup(Protocol):
    """Resolves the policy facts for a run."""

    async def lookup(self, *, case_id: str, stated: PolicyFacts) -> PolicyFacts:
        """Return the policy facts the run should use.

        Args:
            case_id: Case being investigated.
            stated: Policy facts as stated in the case documents, quotes already verified.

        Returns:
            Resolved facts. ``wordings`` holds the governing wordings when product and period start
            are known; otherwise it is empty and ``missing`` names what is absent. Disagreements
            between sources go in ``conflicts``; never pick one silently.
        """
        ...
