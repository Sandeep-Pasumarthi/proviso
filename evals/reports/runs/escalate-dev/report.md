# Eval run: escalate-dev

- Predictions: `evals/stubs/escalate.jsonl` (sha256 6262c33a4ae0)
- Split: dev (20 cases, 0 without a prediction)
- Split digests: dev_digest 0fddab523f21, test_digest 0afbed32ca13, references_digest 9add797d5ca7
- Scored at: 2026-11-29T10:51:17+00:00

## Metrics (95% intervals)

| Metric | Value |
|---|---|
| Decision accuracy | 20% (8%-42%, n=20) |
| Mean decision cost (0 best) | 1.00 (0.75-1.25, n=20) |
| Version accuracy | 0% (0%-16%, n=20) |
| Payment accuracy (cases owed a payment) | 0% (0%-32%, n=8) |
| Escalation rate (expected 20%) | 100% (84%-100%, n=20) |
| Citation precision | n/a |
| Citation recall | 0% (0%-0%, n=20) |
| Recall@5 | n/a |
| Recall@10 | n/a |
| MRR | n/a |
| Evidence precision | n/a |
| Evidence recall | n/a |

## Confusion matrix (rows: expected, columns: predicted)

| Expected | Uphold | Reject | Partial | Request info | Escalate | (none) |
|---|---|---|---|---|---|---|
| Uphold | 0 | 0 | 0 | 0 | 4 | 0 |
| Reject | 0 | 0 | 0 | 0 | 4 | 0 |
| Partial | 0 | 0 | 0 | 0 | 4 | 0 |
| Request info | 0 | 0 | 0 | 0 | 4 | 0 |
| Escalate | 0 | 0 | 0 | 0 | 4 | 0 |

## Decision accuracy by group

- product: health 20% (6%-51%, n=10); motor 20% (6%-51%, n=10)
- version: v1 20% (6%-51%, n=10); v2 20% (6%-51%, n=10)
- difficulty: easy 33% (10%-70%, n=6); hard 40% (12%-77%, n=5); medium 0% (0%-30%, n=9)
- tag: conflicting_dates 0% (0%-66%, n=2); identifier_heavy 33% (6%-79%, n=3); missing_document 0% (0%-49%, n=4); older_version_applies 25% (5%-70%, n=4); prompt_injection 0% (0%-66%, n=2); scanned_page 50% (9%-91%, n=2); unanswerable 100% (34%-100%, n=2)

## Cases

| Case | Expected | Predicted | Decision | Payment | Cost |
|---|---|---|---|---|---|
| C001 | Uphold | Escalate | WRONG | wrong | 1 |
| C002 | Uphold | Escalate | WRONG | wrong | 1 |
| C005 | Reject | Escalate | WRONG | ok | 1 |
| C006 | Reject | Escalate | WRONG | ok | 1 |
| C008 | Partial | Escalate | WRONG | wrong | 1 |
| C009 | Partial | Escalate | WRONG | wrong | 1 |
| C010 | Request info | Escalate | WRONG | ok | 2 |
| C012 | Request info | Escalate | WRONG | ok | 2 |
| C013 | Escalate | Escalate | ok | ok | 0 |
| C014 | Escalate | Escalate | ok | ok | 0 |
| C017 | Uphold | Escalate | WRONG | wrong | 1 |
| C018 | Uphold | Escalate | WRONG | wrong | 1 |
| C019 | Reject | Escalate | WRONG | ok | 1 |
| C020 | Reject | Escalate | WRONG | ok | 1 |
| C022 | Partial | Escalate | WRONG | wrong | 1 |
| C023 | Partial | Escalate | WRONG | wrong | 1 |
| C025 | Request info | Escalate | WRONG | ok | 2 |
| C026 | Request info | Escalate | WRONG | ok | 2 |
| C029 | Escalate | Escalate | ok | ok | 0 |
| C030 | Escalate | Escalate | ok | ok | 0 |
