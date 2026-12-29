from opencompass.datasets import CoFaithfulQADataset, CoFaithfulQAEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

DATASET_PATH = 'chengpingan/CoFaithfulQA'
DATASET_REVISION = '0eb28630fe6187a54b1394227457685acead4181'

cofaithfulqa_reader_cfg = dict(
    input_columns=['context', 'question'],
    output_column='answers',
    train_split='test',
    test_split='test',
)

cofaithfulqa_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(round=[
            dict(
                role='HUMAN',
                prompt='{context}\nQ: {question}\nA: ',
            ),
        ]),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

cofaithfulqa_eval_cfg = dict(
    evaluator=dict(type=CoFaithfulQAEvaluator),
    pred_role='BOT',
)

cofaithfulqa_natural_questions_datasets = [
    dict(
        type=CoFaithfulQADataset,
        abbr='cofaithfulqa_natural_questions',
        path=DATASET_PATH,
        name='natural_questions',
        split='test',
        revision=DATASET_REVISION,
        reader_cfg=cofaithfulqa_reader_cfg,
        infer_cfg=cofaithfulqa_infer_cfg,
        eval_cfg=cofaithfulqa_eval_cfg,
    )
]
