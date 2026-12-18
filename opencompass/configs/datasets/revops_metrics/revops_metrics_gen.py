from opencompass.datasets import RevOpsMetricsDataset, RevOpsMetricsEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

revops_metrics_reader_cfg = dict(
    input_columns=['question'],
    output_column='answer',
)

revops_metrics_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[
            dict(
                role='user',
                content=('{question}\n\n'
                         'Apply the rules exactly as they are stated above, '
                         'even if you know a different definition. You may '
                         'show your working first. End your reply with one '
                         'line that holds only the number, and write nothing '
                         'after it:\n'
                         'Final answer: <number>'),
            )
        ],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

revops_metrics_eval_cfg = dict(evaluator=dict(type=RevOpsMetricsEvaluator))

revops_metrics_datasets = [
    dict(
        abbr='revops_metrics',
        type=RevOpsMetricsDataset,
        path='opencompass/revops_metrics',
        file_name='revops_metrics_v1.jsonl',
        reader_cfg=revops_metrics_reader_cfg,
        infer_cfg=revops_metrics_infer_cfg,
        eval_cfg=revops_metrics_eval_cfg,
    )
]
