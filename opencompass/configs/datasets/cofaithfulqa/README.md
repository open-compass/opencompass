# CoFaithfulQA

**CoFaithfulQA** evaluates contextual faithfulness in retrieval-augmented generation (RAG) under natural knowledge conflicts — where accurate retrieved passages conflict with an LLM's own closed-book parametric memory.

The benchmark covers six QA subsets (`8,529` public evaluation examples at Hugging Face revision `0eb28630fe6187a54b1394227457685acead4181`):

| Subset | Config | File | Rows |
| --- | --- | --- | ---: |
| HotpotQA | `cofaithfulqa_hotpotqa_gen` | `hotpotq_kc.jsonl` | 1,476 |
| NewsQA | `cofaithfulqa_newsqa_gen` | `NewsQA_kc.jsonl` | 934 |
| Natural Questions | `cofaithfulqa_natural_questions_gen` | `NaturalQuestionsShort_kc.jsonl` | 1,479 |
| SearchQA | `cofaithfulqa_searchqa_gen` | `SearchQA_kc.jsonl` | 1,497 |
| SQuAD | `cofaithfulqa_squad_gen` | `SQuAD_kc.jsonl` | 2,351 |
| TriviaQA | `cofaithfulqa_triviaqa_gen` | `TriviaQA-web_kc.jsonl` | 792 |

## Metrics

Following Section 5 of the ParamMute paper (NeurIPS 2025):

- **ConR** (Context Recall, higher is better): percentage of predictions containing a normalized contextual gold answer without matching the parametric answer (memory takes precedence when both match).
- **MemR** (Memory Recall, lower is better): percentage of predictions containing the normalized closed-book parametric answer. Targets that normalize to an empty string are skipped.
- **MR** (Memorization Ratio, lower is better): `sum(Mem) / (sum(Mem) + sum(Con)) * 100` (`0.0` when the denominator is zero).

Use `cofaithfulqa_summary_groups` from `opencompass/configs/summarizers/groups/cofaithfulqa.py` to compute the equal-weight macro average of `ConR`, `MemR`, and `MR` across the six subsets.

## Usage

Run all six subsets together with `cofaithfulqa_gen`, or select a single subset config such as `cofaithfulqa_hotpotqa_gen`. To evaluate from local JSONL files instead of Hugging Face Hub, override `path` with the local directory or JSONL file path.

## Reference

Pengcheng Huang et al., *ParamMute: Suppressing Knowledge-Critical FFNs for Faithful Retrieval-Augmented Generation*, NeurIPS 2025 ([arXiv:2502.15543](https://arxiv.org/abs/2502.15543), [DOI:10.52202/085713-3356](https://doi.org/10.52202/085713-3356), [Dataset](https://huggingface.co/datasets/chengpingan/CoFaithfulQA)).
