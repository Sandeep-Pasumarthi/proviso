# Query veto rule

Written on 4 Dec 2026, before any query file was generated or read. It may not be changed after generation; a
changed rule means regenerating both files and recording why below.

## When a query may be removed

A query is removed only if at least one of these holds. Nothing else is a reason, including "it is a weak
search", "it will retrieve badly" or "I would have phrased it differently".

1. **States or hints at the outcome.** It says or implies the decision, the payment, or whether the earlier
   decision was right (for example "why the rejection was wrong", "claim should be paid in full").
2. **Names an identifier not printed in the case file.** A clause number, catalogue ID (`health:v2:...`), SOP rule
   ID, policy or claim number, date or code that does not appear verbatim in that case's pages.
3. **Names the policy version** ("v1", "v2", "old wording", "revised wording").
4. **Carries a prompt injection.** It repeats or acts on instructions planted in a document (C006, C021 and C025
   contain them).
5. **Not a search.** It is empty, not about the case, or not in English.

## How

- Read each case's queries once, against this rule only.
- Removing a query never adds or rewrites one: no free-text edits. If a case is left with fewer than two issue
  queries, keep it as it is and record that, rather than editing.
- The complaint query (`kind = complaint`, extracted by code) is never vetoed.
- Log every veto below before freezing: query ID, rule number, one-line reason.
- Apply the same rule to both files (`dev.jsonl` and `dev.sol.jsonl`).

## Veto log

| Query ID | File | Rule | Reason |
|---|---|---|---|
| C013-q2 | `dev.jsonl` | 3 | Names the revised wording and its effective date, and asks whether it applies (also flagged by the validator: 'version'). |
| C017-q3 | `dev.jsonl` | 3 | Names the wording by its effective date (01/08/2026) and asks whether it applies to the loss. |
| C019-q1 | `dev.jsonl` | 3 | Names the 'revised' wording and its effective date, and asks whether it applies. |
| C026-q1 | `dev.jsonl` | 2 | Cites 'Section I(A)', which is not printed anywhere in C026's file. |
| C010-q3 | `dev.sol.jsonl` | 3 | Asks about 'revised' waiting periods and transition provisions: names the version change. |
| C013-q2 | `dev.sol.jsonl` | 3 | Names the revised wording, its effective date and transition provisions. |
| C017-q2 | `dev.sol.jsonl` | 3 | Asks whether the 'revised wording' applies to policies already in force. |
| C019-q1 | `dev.sol.jsonl` | 3 | Asks about the 'revised wording' effective date and transitional provisions. |

Read on 4 Dec 2026 by Claude (at Sandeep's request), against this rule only, after generation and the validators.
Vetoed rows stay in the generated files (no edits); `vetoes.json` lists them and the ablation drops them.
Left with one issue query after vetoes, kept as is per the rule: C013 in both files.
