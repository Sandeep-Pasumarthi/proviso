# Adjudication of Astra's blind labels (Step 7)

Astra (GPT-6.2) labelled all 30 cases blind, one ChatGPT Temporary Chat per case, from
`evals/blind/` and `evals/prompts/blind-label.md`. `uv run python -m evals.compare`
compared its labels with the designed tuples. Report: `evals/reports/astra-agreement.md`.

Before adjudication, Astra agreed with the designed labels on version, decision and
payment in 30/30 cases (95% CI 89-100%). It cited every deciding clause in 19/30. Every
difference was about clause citations. Each was settled against the policy wording text,
on 29 Nov 2026.

## What counts as a deciding clause

A deciding clause is one of these:

- the clause that grants the cover being claimed;
- the clause that settles each disputed point;
- a clause that changes the amount payable.

A condition the file already satisfies and nobody disputes is not a deciding clause.
Examples are a waiting period that has been served, or notice given on time.

## Designed labels changed (6 cases)

| Case | Change | Reason |
|---|---|---|
| C008 | removed health:v2:6.3.i | The 24-month waiting period was served and is not disputed. health:v2:4.3 both grants cataract cover and sets the per-eye cap. Astra's extra citations were not added: health:v2:4.1.1.i only refers to the 4.3 sub-limit, and health:v2:4.7 does not change the figure, because the Rs 40,000 cap applies after the non-payables are removed. |
| C012 | removed health:v1:9.2.3; removed the same ID from the rationale | 9.2.3 condones late notice or submission, and nothing in this case was late. The rule against cutting a claim for a missing document is sop-health:v1:7.1. |
| C013 | removed health:v1:9.4.i | The only disputed point is which date sets the bank rate (health:v1:9.4.ii). The interest period is agreed, and the Company paid interest for it. |
| C018 | replaced motor:v2:cis.8 with motor:v2:imt.22 | IMT 22 is the clause that applies the compulsory deductible; the CIS row only prints the amount. The other motor cases cite imt.22 for an undisputed deductible, and so did Astra. |
| C025 | removed motor:v1:cond.1 | The FIR was immediate, and notice is not disputed. The case turns on the missing police final report. |
| C028 | removed motor:v2:cond.iii.b | The decision is Escalate because there was no licensed survey (motor:v2:ch6.4). The rationale says the handler must not recompute the deductions, so cond.iii.b decides nothing. |

## Designed labels kept (7 cases)

In these cases Astra left out a clause that meets the definition above.

| Case | Clause Astra did not cite | Reason the designed label stands |
|---|---|---|
| C012 | health:v1:4.1 | It grants the hospitalisation cover that the stent cost falls under. |
| C018 | motor:v2:cond.iii.b | It sets how a partial loss is paid: repair cost less depreciation. Astra cited the same partial-loss clause in C023 (cond.iii.b) and C024 (cond.3.b). Astra's extra citation, motor:v2:ded, also applies the deductible; it is accepted but not required. |
| C020 | motor:v2:s1a.ii | It grants the theft cover being claimed. Astra cited the theft cover clause in C016, C017 and C025. |
| C022 | motor:v1:cond.3.b | It sets how a partial loss is paid, and the dispute is about that payment's depreciation. |
| C026 | motor:v2:s1a.ii, motor:v2:s1b | The case turns on which of these two sections applies. Astra's own reason names both sections, but it cited no clause. |
| C029 | motor:v1:imt.22 | Astra cited motor:v1:ded instead; both apply the deductible, and the designed labels use imt.22 throughout. Astra's motor:v1:s1.1 (fire) also fits, since the car caught fire after the impact. It is accepted but not required, because s1.6 already grants the cover. |
| C030 | motor:v2:s1a.ii | The case turns on whether this clause covers parts stolen without the car. Astra's reason quotes the clause, but it cited none. |

## After adjudication

Version, decision and payment: 30/30. All deciding clauses cited: 23/30 (95% CI 59-88%).
The 7 cases left are the ones kept above.

## Limits

- Both models worked from the same detailed SOPs. Agreement shows that the labels follow
  from the SOPs and the wordings. It does not show that the SOPs match real claims practice.
- No licensed claims professional has reviewed these labels.
- With 30 cases, the result supports decision agreement of about 89% or more, not 100%.
