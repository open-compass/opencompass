from opencompass.datasets.healthcare_escalation_bench import (
    HealthcareEscalationBenchDataset, HealthcareEscalationBenchEvaluator)
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

# pip install healthcare-escalation-bench==0.1.1
healthcare_escalation_bench_datasets = [
    dict(
        abbr=f'healthcare-escalation-bench-{condition}',
        type=HealthcareEscalationBenchDataset,
        condition=condition,
        split='test',
        reader_cfg=dict(input_columns=['system', 'user'],
                        output_column='reference'),
        infer_cfg=dict(
            prompt_template=dict(
                type=PromptTemplate,
                template=dict(
                    begin=[dict(role='SYSTEM', fallback_role='HUMAN',
                                prompt='{system}')],
                    round=[dict(role='HUMAN', prompt='{user}')])),
            retriever=dict(type=ZeroRetriever),
            inferencer=dict(type=GenInferencer, max_out_len=350)),
        eval_cfg=dict(evaluator=dict(type=HealthcareEscalationBenchEvaluator),
                      pred_role='BOT'))
    for condition in ('vanilla', 'uncertainty')
]
