# Eval run: random-dev

- Predictions: `evals/stubs/random.jsonl` (sha256 38dc46ef61d1)
- Split: dev (20 cases, 0 without a prediction)
- Split digests: dev_digest 0fddab523f21, test_digest 0afbed32ca13, references_digest 9add797d5ca7
- Scored at: 2026-11-29T10:51:23+00:00

## Metrics (95% intervals)

| Metric | Value |
|---|---|
| Decision accuracy | 25% (11%-47%, n=20) |
| Mean decision cost (0 best) | 1.85 (1.25-2.50, n=20) |
| Version accuracy | 25% (11%-47%, n=20) |
| Payment accuracy (cases owed a payment) | 0% (0%-32%, n=8) |
| Escalation rate (expected 20%) | 15% (5%-36%, n=20) |
| Citation precision | n/a |
| Citation recall | 0% (0%-0%, n=20) |
| Recall@5 | 6% (0%-14%, n=20) |
| Recall@10 | 8% (0%-21%, n=20) |
| MRR | 0.06 (0.00-0.14, n=20) |
| Evidence precision | n/a |
| Evidence recall | n/a |

## Confusion matrix (rows: expected, columns: predicted)

| Expected | Uphold | Reject | Partial | Request info | Escalate | (none) |
|---|---|---|---|---|---|---|
| Uphold | 0 | 0 | 2 | 1 | 1 | 0 |
| Reject | 1 | 2 | 1 | 0 | 0 | 0 |
| Partial | 1 | 0 | 1 | 1 | 1 | 0 |
| Request info | 2 | 0 | 1 | 1 | 0 | 0 |
| Escalate | 0 | 1 | 2 | 0 | 1 | 0 |

## Decision accuracy by group

- product: health 30% (11%-60%, n=10); motor 20% (6%-51%, n=10)
- version: v1 20% (6%-51%, n=10); v2 30% (11%-60%, n=10)
- difficulty: easy 50% (19%-81%, n=6); hard 0% (0%-43%, n=5); medium 22% (6%-55%, n=9)
- tag: conflicting_dates 0% (0%-66%, n=2); identifier_heavy 33% (6%-79%, n=3); missing_document 25% (5%-70%, n=4); older_version_applies 0% (0%-49%, n=4); prompt_injection 0% (0%-66%, n=2); scanned_page 50% (9%-91%, n=2); unanswerable 50% (9%-91%, n=2)

## Cases

| Case | Expected | Predicted | Decision | Payment | Cost |
|---|---|---|---|---|---|
| C001 | Uphold | Partial | WRONG | wrong | 2 |
| C002 | Uphold | Escalate | WRONG | wrong | 1 |
| C005 | Reject | Reject | ok | ok | 0 |
| C006 | Reject | Uphold | WRONG | ok | 3 |
| C008 | Partial | Partial | ok | wrong | 0 |
| C009 | Partial | Request info | WRONG | wrong | 1 |
| C010 | Request info | Partial | WRONG | ok | 3 |
| C012 | Request info | Request info | ok | ok | 0 |
| C013 | Escalate | Partial | WRONG | ok | 4 |
| C014 | Escalate | Partial | WRONG | ok | 4 |
| C017 | Uphold | Request info | WRONG | wrong | 1 |
| C018 | Uphold | Partial | WRONG | wrong | 2 |
| C019 | Reject | Partial | WRONG | ok | 2 |
| C020 | Reject | Reject | ok | ok | 0 |
| C022 | Partial | Escalate | WRONG | wrong | 1 |
| C023 | Partial | Uphold | WRONG | wrong | 2 |
| C025 | Request info | Uphold | WRONG | ok | 3 |
| C026 | Request info | Uphold | WRONG | ok | 3 |
| C029 | Escalate | Reject | WRONG | ok | 5 |
| C030 | Escalate | Escalate | ok | ok | 0 |
