# Golden set provenance

How Proviso's 30 evaluation cases were made, checked and frozen (Day 2, 26-29 Nov 2026),
and what they can and cannot tell you. Every case is synthetic; no real customer, claim or
complaint is in this repository.

## What is in the set

| Item | Location |
|---|---|
| 30 case designs (tuples): product, version, decision, deciding clauses, SOP rules, key facts, split | `evals/tuples/part-*.json` |
| Case documents as structured content, with evidence pages | `evals/cases/<case>/content.json` |
| Rendered case documents, one PDF per document | `evals/cases/<case>/docs/*.pdf` |
| Policy wordings (2 products x 2 versions) and clause catalogue | `data/policies/manifest.json`, `data/policies/clauses.json` |
| Proviso SOPs: complaint handling, health claims, motor claims | `data/sops/*.md` |
| Blind labels, comparison and adjudication | `evals/labels/`, `evals/reports/astra-agreement.md` |
| Frozen dev/test split with hashes | `evals/split.json` |

15 health and 15 motor cases; 15 on each wording version; 6 of each decision (Uphold, Reject,
Partial, Request info, Escalate); 9 easy, 12 medium, 9 hard. Tags: `older_version_applies` 5,
`missing_document` 5, `identifier_heavy` 4, `conflicting_dates` 3, `prompt_injection` 3
(C006, C021, C025), `scanned_page` 3, `unanswerable` 2 (C013, C030).

## Who did what

The author has no insurance background, so the labels were designed by one model family,
verified blind by another, and settled against the policy text.

| Stage | Done by | Checked by |
|---|---|---|
| Policy corpus: download, hash, text dump, version diff | `evals/corpus.py` (motor PDFs saved from a browser; the site blocks scripted downloads) | `evals.corpus verify` (SHA-256 against the manifest) |
| Clause catalogue (478 clause IDs with page and anchor) | Claude Opus 5.5, from the wording text | `evals.corpus check-clauses`: every ID resolves, and its anchor text appears on its stated page |
| SOPs | Claude Opus 5.5 drafts; open points reviewed by the author | The author; one sentence added to motor 4.1 on 28 Nov (see below) |
| 30 tuples | Claude Opus 5.5 | `evals.design check`: coverage and balance targets, clause and SOP IDs exist |
| Case content | Claude Opus 5.5, from each tuple, in batches of 5 | `evals.content check`: dates, amounts, identifiers, evidence pages, no real insurer names or UINs |
| Content review | Claude Opus 5.5 and GPT-6.2 Astra, separately, same review prompt per batch of 5 | Every finding checked by Claude subagents against the wording text and documents; the author applied the confirmed fixes |
| Blind labels | GPT-6.2 Astra | Compared by `evals.compare`, adjudicated against the wording (below) |
| PDFs, split freeze, harness | `evals/render.py`, `evals/split.py`, `evals/run.py` | Tests in `evals/tests/`, run in CI |

All generation (SOPs, catalogue, tuples, content) ran in fresh incognito claude.ai chats, kept
apart from the build-day chat, so the build discussion could not shape the cases. The build-day
chat (Claude) wrote the scripts and prompts and verified review findings, and did not write cases.

### Pattern sources

21 tuples are designed from the SOPs and wordings. 5 follow the fact pattern of a published
Insurance Ombudsman award (C001, C002, C005, C007, C008; award references are in each tuple's
`pattern_source`), with every name and detail invented, and Proviso's SOPs can lead to a different
outcome than the award did (C001 and C007 do). 4 (C016, C018, C020, C029) are marked
`ombudsman-pattern (unverified)`: common dispute patterns for which no specific award was confirmed.

### Content review fixes (28 Nov)

The reviews found realism errors, not label errors. Confirmed fixes included: removing
"non-payable" labels from hospital bills, masking mobile numbers, valid ICD-10 codes only,
GST shown as exempt only for health premiums paid on or after 22 Sep 2025, drug licence numbers on
pharmacy memos, registration dates never before insurance inception, informant signatures on
FIRs, and removing references to attachments that were not in the file. Deliberate features
(misquoted clauses, conflicting dates, prompt injections, missing documents) were kept.

## Blind labelling (29 Nov)

- GPT-6.2 Astra labelled each case in its own ChatGPT Temporary Chat, with the prompt in
  `evals/prompts/blind-label.md`.
- It saw only the packets from `uv run python -m evals.export blind`: the page text of every
  document, plus the product's SOPs, clause catalogue and both wording versions. It never saw the
  tuples or the answer-key fields (evidence, realism, injection text, and each document's type, role,
  title, date, issuer and scanned flag).
- Its raw answers are in `evals/labels/astra.txt`, unedited.

### Agreement and adjudication

| | Before adjudication | After |
|---|---|---|
| Version | 30/30 (95% CI 89-100%) | 30/30 |
| Decision | 30/30 (89-100%) | 30/30 |
| Payment | 30/30 (89-100%) | 30/30 |
| All deciding clauses cited | 19/30 (46-78%) | 23/30 (59-88%) |

Every difference was about clause citations. Adjudication fixed a definition of a deciding clause
(the clause granting the cover claimed, each clause settling a disputed point, and any clause that
changes the amount), then changed the clause lists of 6 tuples and kept 7 where Astra left out a
clause that meets the definition. Each verdict and its reason is in `evals/labels/adjudication.md`.
No decision, version or payment was changed.

Earlier change, before labelling: motor SOP 4.1 gained the sentence "A claim refused wholly on a
cover or policy-condition ground, without any assessment of the amount, needs no survey, and 4.9
does not apply to it", so C020 and C021 could not be read as Escalate cases under 4.9.

## Rendering (29 Nov)

`uv run python -m evals.render build` renders 209 PDFs, one PDF page per content page.

- Only page content is printed, the same text Astra saw.
- Every page carries a SYNTHETIC watermark and a footer stating it is a synthetic test document.
- C012-D06, C014-D06 and C027-D06 are image-only "scans" (tilted, noisy, no text layer). The
  noise is seeded from the document ID.
- Output is byte-identical across rebuilds with the same library versions.

## Split and freeze (29 Nov)

20 dev and 10 test cases. The test split has 2 of each decision, 5 per product and 5 per version,
and contains every tag except `unanswerable`.

`evals/split.json` (schema 1) holds the SHA-256 of every tuple, content file and PDF, and of the
reference files (manifest, clause catalogue, SOPs). Its digests, as re-frozen on 1 Dec (see
"Changes after the freeze"):

| Digest | Value |
|---|---|
| dev | `0dacdf60139c3516ee62286c4d2d818185c0b80f51b066d2385b0502fc12b68d` |
| test | `d4a93a04c819357e7af767e984e932438208b4b4cfd7303da87062e005cc2bbe` |
| references | `9add797d5ca7a7ee2097478d7cbf7917f0970ea9526d47e0e431922473431ae8` |

`evals/tests/test_split.py` fails CI if any frozen file changes without a re-freeze.
`evals.split freeze` refuses to change the test split or the references without
`--allow-test-change`. `evals.run` refuses to score a split that no longer matches, and every test-split
run is logged in `evals/reports/test-runs.md`. Development and tuning use dev only.

## Changes after the freeze

### 1 Dec 2026: PDFs re-rendered (layout only)

Found while building ingestion on Day 3. Table columns were sized by character count alone, so
narrow columns split words and numbers across lines inside the PDFs ("12,3" over "25"). 24 of the
209 documents had a split word, 7 of them in the test split. Amounts or dates were split in
C018-D08, C014-D04 and C009-D07.

- `render.py` now gives every table column at least the width of its widest word, then shares
  the remaining width by content length as before.
- All PDFs were re-rendered, and the split was re-frozen with `--allow-test-change`.
- Unchanged: `content.json`, the tuples, the labels and the reference files. Astra labelled from
  page text, not PDFs, so the labels stay valid.
- No eval results were looked at before the change. The only earlier test-split run is the
  oracle stub (29 Nov, test digest `0afbed32ca13`), which reads no PDFs.
- Previous digests: dev `0fddab523f21...`, test `0afbed32ca13...`. References are unchanged.

## Policy corpus

The wordings are real public documents, used as the policy text of a fictional insurer,
Proviso General Insurance Ltd. They are not redistributed: the PDFs are git-ignored and
`uv run python -m evals.corpus fetch` downloads them, then `verify` checks the hashes.

| Product | Version | Source insurer, UIN | Pages | Effective (assumed) | SHA-256 |
|---|---|---|---|---|---|
| Health: Arogya Sanjeevani | v1 | SBI General, SBIHLIP20180V011920 | 34 | 2020-04-01 to 2024-09-30 | `2317ab75065b...` |
| Health: Arogya Sanjeevani | v2 | SBI General, SBIHLIP20180V011920 | 14 | from 2024-10-01 | `281d98f16b19...` |
| Motor: Private Car Package | v1 | ICICI Lombard, IRDAN115RP0017V01200102 | 24 | 2020-04-01 to 2026-07-31 | `3087a02efd87...` |
| Motor: Private Car Package | v2 | ICICI Lombard, IRDAN115RP0017V02200102 | 50 | from 2026-08-01 | `98f8d12ad0ef...` |

The wordings print no effective dates. The dates are assumptions, recorded with their basis in
the manifest. The version rule is that the wording in force on the policy period's start date
governs the claim.

## Limits

- **Not expert-reviewed.** No licensed claims professional has reviewed these cases or labels.
- **Shared SOPs.** Opus and Astra worked from the same detailed SOPs. Their agreement shows the labels
  follow from the SOPs and the wordings, not that the SOPs match real claims practice.
- **Small numbers.** With 30 cases (10 in test), differences under about 10 percentage points are noise.
  Report intervals.
- **Synthetic cases.** They cannot estimate real-world failure rates. They must be paired with error
  analysis on real traces.
- **One labelling pass.** Each case was labelled once by one model, so labeller variance is not measured.
- **Test coverage.** The test split has no `unanswerable` case.
- **Review date.** All cases are decided as of 26 Nov 2026.
- **Known simplifications:**
  - C012's stent at Rs 68,000 is above the NPPA ceiling price.
  - Motor package policies include third-party cover, although new private cars carry a separate
    long-term third-party policy.

## Reproduce and verify

```
uv run python -m evals.corpus fetch
uv run python -m evals.corpus verify
uv run python -m evals.design check
uv run python -m evals.content check
uv run python -m evals.split verify
uv run python -m evals.compare
uv run python -m evals.baselines
uv run python -m evals.run evals/stubs/oracle.jsonl
```

Change any frozen file only on purpose, re-freeze, and record the reason here. Scores from before
and after a test-set change are not comparable.
