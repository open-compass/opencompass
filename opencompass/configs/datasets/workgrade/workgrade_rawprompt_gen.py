from opencompass.datasets.workgrade import WorkgradeDataset, WorkgradeEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

workgrade_reader_cfg = dict(
    input_columns=['prompt'], output_column='expected_json')

workgrade_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[dict(role='user', content='{prompt}')]),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer))

workgrade_eval_cfg = dict(
    evaluator=dict(type=WorkgradeEvaluator), pred_role='BOT')

workgrade_datasets = [
    dict(
        abbr='Workgrade-record-changes',
        type=WorkgradeDataset,
        path='Cryptojim/workgrade-record-changes',
        reader_cfg=workgrade_reader_cfg,
        infer_cfg=workgrade_infer_cfg,
        eval_cfg=workgrade_eval_cfg)
]
