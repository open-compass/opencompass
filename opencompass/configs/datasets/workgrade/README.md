# Workgrade · Changing Instructions

A model receives 15 fictional work orders. For each one it has to find the
record in force on the decision date, compute a quantity and choose an action.
The [study](https://workgrade.org/research/) changes what the model sees in
five ways. It shows one applicable record, the full history, the history in
reverse order, revised dates or exceptions to an approval. Each condition is
one text prompt with the same 15 jobs. There are 75 decisions in a complete run.

## Two examples

A shop needs 24 valve assemblies. Each takes four gaskets under the applicable
approval. It already has 57 gaskets, so it needs 39 more. Bags hold ten.
The answer for `gap04` under full history is `["B",4,"local"]`. Ordering
three bags would leave the shop nine gaskets short.

A $1,290 invoice has a $345 payment and a $220 credit. A later $50 entry is
a draft. The balance is $725, below the $800 threshold for a phone call.
For `fin01` the full-history answer is `["B",725,"email"]`. A change to the
effective dates makes a different credit apply and changes the action to a call.

## Run

```sh
python run.py --models hf_opt_125m --datasets workgrade_rawprompt_gen --dry-run
```

Use a configured chat model and remove `--dry-run` for inference. Give the
model enough context and output space for all 15 orders. Do not supply tools
or the answer key. The loader checks the SHA-256 of
[the pinned input](https://huggingface.co/datasets/Cryptojim/workgrade-record-changes/blob/350780ca784ee570de9dfac23ac74f133c89f823/data/prompts.jsonl).
It accepts the file under `data/workgrade/prompts.jsonl` in the OpenCompass
cache or downloads it from the Hub. The configuration accepts an explicit
local file path for offline use.

`work_order_accuracy` is the percentage of work orders with all three fields
correct. A wrong field loses that order. A malformed response or an unknown
order ID loses all 15. The evaluator distinguishes a missing response from
a returned, unparseable response. Report any failed calls separately and
check whether the inference backend substituted empty strings.

## Published examples

These are calculations from the [original returned calls](https://huggingface.co/datasets/Cryptojim/workgrade-record-changes/viewer/calls/test)
at high reasoning effort. The table uses only the first attempt at each of
the five distinct prompts. The original study also repeated the full-history
prompt twice. These are historical model results. OpenCompass was used to
replay the grading.

| Setup | Correct decisions | Work order accuracy |
| --- | ---: | ---: |
| GPT-5.6 Luna | 73/75 | 97.33% |
| Claude Opus 5.5 | 75/75 | 100.00% |
| Gemini 4 Neon | 75/75 | 100.00% |

Fifteen repeated jobs can expose specific mistakes. They do not establish an
error rate for a business. These model settings and prompts differ from the
separate Workgrade four-suite score.

## Citation

Workgrade Benchmarks by Utlyze. [Changing instructions](https://github.com/WorkgradeAI/workgrade-benchmarks/tree/main/studies/record-changes),
December 2026. The input data is available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [technical
report](https://github.com/WorkgradeAI/workgrade-benchmarks/tree/report-2026-12-v1.0/reports/2026-12)
compares 435 decisions across the two record orders.
