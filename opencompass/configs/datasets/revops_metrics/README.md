# RevOps Metrics

147 questions that ask a model to calculate one sales or revenue metric from one or two small tables. The rule is stated in every question, so there is one right number. All companies, accounts, deals and reps are made up.

It measures calculation from a stated rule. It does not measure RevOps judgement, such as choosing a definition, spotting bad data or deciding what to do about a number.

Dataset: https://github.com/davidcelekli/revops-metrics-bench-data (Apache-2.0)

| Metric | Config key | Items | Asked as |
| --- | --- | --- | --- |
| Net revenue retention | `nrr` | 21 | percentage, one decimal |
| Gross revenue retention | `grr` | 21 | percentage, one decimal |
| ARR bridge (ending ARR, net new ARR or one line) | `arr_bridge` | 21 | whole USD |
| Pipeline coverage | `pipeline_coverage` | 21 | ratio, two decimals |
| Weighted forecast | `weighted_forecast` | 21 | whole USD |
| Win rate (by count or by amount) | `win_rate` | 21 | percentage, one decimal |
| Quota attainment | `quota_attainment` | 21 | percentage, one decimal |

Each metric has 7 easy, 7 medium and 7 hard items.

## Get the data

Put `revops_metrics_v1.jsonl` from the dataset page in `data/revops_metrics/`, or in `$COMPASS_DATA_CACHE/data/revops_metrics/` if you use that variable.

## Run

```bash
python run.py --models hf_llama3_1_8b_instruct --datasets revops_metrics_gen
```

## Example

This item shows the format. It is not part of the dataset.

> The table lists every account of a software company, in USD.
>
> | Account | ARR on 1 January 2025 | ARR on 31 December 2025 |
> | --- | --- | --- |
> | A01 | 100,000 | 130,000 |
> | A02 | 50,000 | 0 |
> | A03 | 0 | 40,000 |
>
> Net revenue retention (NRR) = the ARR on 31 December of the accounts that had ARR on 1 January / the ARR of the same accounts on 1 January.
>
> What is the NRR for 2025? Give the answer as a percentage rounded to one decimal.

Right answer: 86.7, from 130,000 / 150,000. Wrong answer stored with the item: 113.3, from counting the new account A03.

## Scoring

The evaluator reads only the `Final answer:` line. The number may have thousands separators, a percent sign or a currency sign, and may be bold or in `\boxed{}`. It must be within half of the last digit asked for: 0.05 for a percentage, 0.005 for a ratio and 0.5 for an amount. A reply scores 0 if it

- has no such line, for example an empty reply or a refusal, or gives the number only in the working;
- has anything but one number on that line, has two such lines that disagree, or has another number after it (labels such as A05 or Q3 are fine);
- gives a percentage as a fraction, such as 0.867 for 86.7, or an amount as 1.2M.

Each stored wrong answer lies more than twice the tolerance from the right answer, so no reply can match both. The loader checks this for every item and stops with an error naming the item if one is too close.

| Result | Meaning |
| --- | --- |
| `accuracy` | Share of right answers |
| `accuracy/<metric>`, `accuracy/<difficulty>` | The same for one group: 21 items per metric, 49 per difficulty |
| `trap_rate` | Share of replies that are wrong and equal a stored wrong answer, which comes from ignoring one stated rule. A right reply never counts here |
| `no_answer_rate` | Share of replies without a readable final answer |

With 21 items per metric, one item moves a metric score by 4.8 points, so small differences between models mean little.

## Results

No model has been run on this dataset yet. Fixed strategies that need no model score as follows.

| Strategy | `accuracy` |
| --- | --- |
| Always the right answer (control) | 100.0 |
| Always a stored wrong answer (all 548, scored one by one) | 0.0 |
| Always the answer of the previous question | 0.0 |
| The last or the largest number in the question | 0.0 |
| Empty reply | 0.0 |
| Random number in a plausible range (200 runs) | 0.1 on average, 1.4 in the best run |

## Citation

```bibtex
@misc{revops_metrics_2026,
  title  = {RevOps Metrics: calculating sales and revenue metrics from stated rules},
  author = {Celekli, David M.},
  year   = {2026},
  url    = {https://github.com/davidcelekli/revops-metrics-bench-data}
}
```
