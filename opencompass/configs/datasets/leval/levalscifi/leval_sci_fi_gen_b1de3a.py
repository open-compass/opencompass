from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.datasets.leval import LEvalSciFiDataset, LEvalEMEvaluator
from opencompass.datasets.leval import leval_sci_fi_postprocess

LEval_sci_fi_reader_cfg = dict(
    input_columns=['prompt'],
    output_column='answer',
    train_split='test',
    test_split='test'
)

LEval_sci_fi_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            round=[
                dict(role='HUMAN', prompt='{prompt}'),
                dict(role='BOT', prompt=''),
            ], )),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer, max_out_len=512)
)

LEval_sci_fi_eval_cfg = dict(
    evaluator=dict(type=LEvalEMEvaluator),
    pred_postprocessor=dict(type=leval_sci_fi_postprocess),
    pred_role='BOT'
)

LEval_sci_fi_datasets = [
    dict(
        type=LEvalSciFiDataset,
        abbr='LEval_sci_fi',
        path='L4NLP/LEval',
        name='sci_fi',
        trust_remote_code=True,
        reader_cfg=LEval_sci_fi_reader_cfg,
        infer_cfg=LEval_sci_fi_infer_cfg,
        eval_cfg=LEval_sci_fi_eval_cfg)
]
