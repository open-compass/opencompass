# Understanding Outputs and Result Summaries

By default, OpenCompass stores each experiment under `<work_dir>/<timestamp>/` with the following structure:

```text
outputs/my_eval/<timestamp>/
├── configs/       # Snapshot of the effective configuration for this run
├── logs/
│   ├── infer/     # Inference task logs
│   └── eval/      # Evaluation task logs
├── manifest.jsonl # Append-only record of run artifacts
├── predictions/   # Per-sample outputs produced by the Inferencer
├── results/       # Metrics and details produced by the Evaluator
└── summary/       # Summary files produced by the Summarizer
```

Retain the effective configuration and the artifacts from every stage together. When `--reuse` is used later, OpenCompass also relies on these existing files to determine which tasks can be skipped.

## Configuration Snapshots and Logs

`configs/` contains a snapshot produced after OpenCompass parses the configuration and applies command-line overrides; it is not merely a copy of the original configuration file. When investigating differences between results, compare the model, dataset, task, and Summarizer configurations in this directory first.

Without `--debug`, each task writes its standard output and standard error to an `.out` file under `logs/infer/` or `logs/eval/`. Paths are organized by model and dataset abbreviation. With `--debug`, tasks run in the current process and logs are primarily displayed in the terminal, so corresponding per-task log files may not be created.

## Predictions: Per-sample Inference Outputs

Prediction files are written to `predictions/<model abbr>/<dataset abbr>.json`. For example:

```text
predictions/gpt-6-astra-response/demo_gsm8k.json
```

Prediction files use schema v2 and contain two top-level objects, `meta` and `predictions`; `predictions` is keyed by sample index and is the primary source for inspecting model inputs and raw outputs. A typical file has the following structure (`details` and `raw_ref` appear when the corresponding features are enabled):

```json
{
    "meta": {
        "schema_version": "2.0",
        "created_at": "2026-09-08T14:15:30+08:00",
        "finished_at": "2026-09-08T14:15:42+08:00",
        "opencompass": {"version": "..."},
        "task": {
            "type": "OpenICLInferTask",
            "inferencer": "GenInferencer",
            "partition": {"partition_index": 0, "partition_total": 1}
        },
        "model": {"abbr": "gpt-6-astra-response"},
        "dataset": {"abbr": "demo_gsm8k"},
        "config_ref": {"file": "configs/20260908_141530_1234.py", "hash": "sha256:..."},
        "stats": {
            "total": 2,
            "success": 2,
            "error": 0,
            "error_by_type": {},
            "finish_reason": {"stop": 2, "length": 0, "content_filter": 0, "error": 0, "null": 0},
            "tokens": {"input": 48, "output": 32, "reasoning": 0, "content": 32},
            "cost": null,
            "latency_ms": {"mean": 820.0, "p50": 810.0, "p95": 870.0, "max": 880.0},
            "wall_time_s": 12.3
        }
    },
    "predictions": {
        "0": {
            "idx": 0,
            "sample_uid": "...",
            "prompt_hash": "...",
            "status": "success",
            "error": null,
            "origin_prompt": [
                {"role": "user", "content": "A printing press prints 36 pages in 4 minutes. How many pages can it print in 10 minutes?"}
            ],
            "gold": "Calculation... #### 90",
            "prediction": {"content": "36 / 4 = 9 pages per minute, and 10 * 9 = 90. #### 90", "reasoning": ""},
            "finish_reason": "stop",
            "finish_reason_raw": "stop",
            "details": {
                "usage": {"response": {...}, "local": {...}},
                "cost": {"response": null, "computed": {...}},
                "timing": {"client": {...}, "server": null},
                "request_id": "..."
            },
            "raw_ref": {"file": "demo_gsm8k.raw.jsonl.zst", "offset": 123, "length": 456}
        }
    }
}
```

- `meta`: records the schema version, start/finish times, OpenCompass version, task/model/dataset information, the `config_ref` pointing to the configuration snapshot, and file-level `stats` (total samples, success/error counts, error-type distribution, `finish_reason` distribution, token counts, cost, latency, and total inference wall time).
- `origin_prompt`: the input sent to the model after processing by the dataset template and model template. Its exact structure depends on the templates and model class in use.
- `prediction`: the model response saved by the Inferencer, normally a `{"content", "reasoning"}` object, before processing by `eval_cfg.pred_postprocessor`; when read in the legacy view it is reassembled into text (`reasoning + think_tag + content`).
- `gold`: the original reference answer from the field specified by `reader_cfg.output_column`.
- `status` / `error`: `status` is `success` or `error`; when a request ultimately fails, `error` records the error type (such as `timeout`, `rate_limit`, or `context_length_exceeded`) and message.
- `finish_reason`: the normalized finish reason; `finish_reason_raw` preserves the raw value returned by the model or service.
- `details`: per-call information, including token usage `usage` (`response` from the service, `local` from the local tokenizer), `cost`, `timing`, and `request_id`. `--dump-pred-details` is enabled by default; use `--dump-pred-details False` to disable it (`details` is then `null`).
- `raw_ref`: points to the raw response store in the same directory, locating this sample's complete response object by file name, byte offset, and frame length.

### Raw Response Store and Manifest

By default, each sample's complete response object is also appended to `*.raw.jsonl.zst` next to the prediction file (requires `zstandard`; falls back to `*.raw.jsonl.gz` when unavailable). Each sample is stored as an independent compressed frame, and `raw_ref` in the prediction record gives its `offset` and `length`. Use `--raw-store off` to disable it.

`manifest.jsonl` at the working-directory root is an append-only event stream recording the artifact paths, config hashes, and related stats written by each `infer`, `eval`, and `summary` stage (a `removed` event is also recorded when `--force` backs up old files), which can be used to trace how artifacts were produced.

Depending on the task, files may also contain PPL values, rollout data, or multi-turn results (for multi-turn inference, `prediction` is a list of per-turn `{"content", "reasoning"}` dicts). Refer to the actual prediction file for its precise structure. When scores are abnormal, first verify that the sample is correct, the prompt is complete, and the response has not been truncated; then inspect the scoring stage.

## Results: Evaluation Metrics and Details

Result files are written to `results/<model abbr>/<dataset abbr>.json`. For example:

```text
results/gpt-6-astra-response/demo_gsm8k.json
```

The evaluation stage reads the prediction file and source data, processes predictions and reference answers according to `eval_cfg`, and then invokes the Evaluator to compute metrics. `--dump-eval-details` is enabled by default so that per-sample evaluation details are retained in the result.

```json
{
    "accuracy": 79.6875,
    "details": [
        {"pred": "90", "answer": "90", "correct": true},
        {"pred": "", "answer": "45", "correct": false}
    ]
}
```

Metric names, value ranges, and the structure of `details` are defined by the specific Evaluator. Comparing prediction files with these details can reveal whether an error originates in answer extraction, reference-answer processing, or scoring logic.

Result files also carry a `meta` field recording `infer_error_count`, `infer_error_rate`, `prediction_path`, `prediction_file_hash`, and `config_hash`.

## Summary: Aggregating Results

The Summarizer reads metrics from `results/` and controls their display order, metric selection, and grouped calculations. It does not score predictions again. For example:

```python
summarizer = dict(
    dataset_abbrs=[
        'All Results',
        ['demo_gsm8k', 'accuracy'],
    ],
)
```

When `summarizer.type` is omitted, the entry point automatically uses `DefaultSummarizer`. The explicit equivalent is:

```python
from opencompass.summarizers import DefaultSummarizer

summarizer = dict(
    type=DefaultSummarizer,
    dataset_abbrs=[
        'All Results',
        ['demo_gsm8k', 'accuracy'],
    ],
)
```

`dataset_abbrs` controls the rows in the summary table in list order:

- `['demo_gsm8k', 'accuracy']` explicitly selects a dataset abbreviation and metric;
- specifying only a dataset abbreviation displays its highest-priority numeric metric;
- a string such as `All Results` that does not correspond to a dataset or group is displayed as a separator row;
- if `dataset_abbrs` is omitted, all available dataset and group metrics from the current configuration are displayed by default.

If a specified dataset, metric, or result file does not exist, the corresponding cell displays `-`. `dataset_abbrs` controls presentation only; it does not produce results for datasets excluded from the experiment.

To aggregate results from multiple subsets, configure `summary_groups`. For example:

```python
summarizer = dict(
    dataset_abbrs=[
        ['demo_gsm8k', 'accuracy'],
        'reasoning-average',
    ],
    summary_groups=[
        dict(
            name='reasoning-average',
            subsets=[
                ['demo_gsm8k', 'accuracy'],
                ['another_dataset', 'accuracy'],
            ],
            transforms={
                # Assume this subset reports accuracy on a 0-1 scale;
                # convert it to a percentage before aggregation.
                'another_dataset': 'x * 100',
            },
        ),
    ],
)
```

`name` is the group name shown in the summary table, and `subsets` specifies the datasets and metrics included in the aggregation. `DefaultSummarizer` supports the following strategies:

- if no strategy is specified, it computes the arithmetic mean (macro average) under the metric name `naive_average`;
- `weights={'demo_gsm8k': 1, 'another_dataset': 2}` computes the weighted average as `Σ(w·x) / Σw` under the metric name `weighted_average`;
- `sum=True` computes the sum of subset scores;
- `std=True` computes the population standard deviation;
- `harmonic_mean=True` computes the harmonic mean and requires all scores to be greater than zero.

`transforms` applies a separate transformation to each subset score before aggregation. Each key is a subset `abbr`, and each value is an expression in which `x` represents that subset's original score. This supports percentage conversion and more complex expressions such as `'max((3 - x) / 3, 0) * 100'`. Transformations affect only the summary calculation and do not modify the original metrics in `results/`.

If any required subset or metric is missing, the entire group is marked as missing rather than being calculated from the remaining results. For large-scale evaluations, prefer maintained preset configurations under `opencompass/configs/summarizers/`.

After a run, `summary/` contains `.csv`, `.md`, and `_details.md` files (such as `summary_20260908_141530.csv` and `summary_20260908_141530_details.md`). A similar table is also printed in the terminal:

```text
dataset       version    metric    mode    gpt-6-astra-response
------------  ---------  --------  ------  --------------------
demo_gsm8k    1d7fe4     accuracy  gen                    79.69
```

- `dataset`: the dataset or group `abbr`;
- `version`: the first six characters of the prompt-configuration hash calculated from the dataset `infer_cfg`; this is not the dataset release version;
- `metric`: the metric name produced by the Evaluator;
- `mode`: `gen`, `ppl`, `ll`, or `unknown`, as determined from the Inferencer type;
- subsequent columns: model abbreviations and scores, one column per model.

`_details.md` provides a per-model detail table that adds `n` (sample count), `err` (inference errors and share), `trunc%` (truncated share), `avg_in_tok` / `avg_out_tok` (average input/output tokens), `total_infer_time_s` (total inference time), and `total_infer_cost` (total inference cost) to `score`, followed by the raw results of each dataset (`raw results`). These columns show `-` when the prediction file has no v2 `meta` statistics.
