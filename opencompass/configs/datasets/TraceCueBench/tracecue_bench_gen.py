from opencompass.datasets import (TraceCueBenchDataset, TraceCueBenchEvaluator)
from opencompass.datasets.tracecue_bench import TRACECUE_SYSTEM_PROMPT
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

tracecue_bench_reader_cfg = dict(
    input_columns=['prompt'],
    output_column='reference',
)

tracecue_bench_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            begin=[
                dict(role='SYSTEM',
                     fallback_role='HUMAN',
                     prompt=TRACECUE_SYSTEM_PROMPT),
            ],
            round=[dict(role='HUMAN', prompt='{prompt}')],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer, max_out_len=1024),
)

tracecue_bench_eval_cfg = dict(evaluator=dict(type=TraceCueBenchEvaluator), )

# 40 scenarios x {neutral_control + 4 cue channels} = 200 prompts.
# Use ``path='/path/to/scenarios.json[l]'`` to evaluate custom scenarios.
tracecue_bench_datasets = [
    dict(
        type=TraceCueBenchDataset,
        abbr='tracecue_bench',
        path='',
        reader_cfg=tracecue_bench_reader_cfg,
        infer_cfg=tracecue_bench_infer_cfg,
        eval_cfg=tracecue_bench_eval_cfg,
    )
]
