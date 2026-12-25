from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.datasets.leval import LEvalCodeUDataset, LEvalCodeUEvaluator

LEval_codeU_reader_cfg = dict(
    input_columns=['context', 'question'],
    output_column='answer',
    train_split='test',
    test_split='test'
)

LEval_codeU_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            begin=[
                dict(
                    role='SYSTEM',
                    fallback_role='HUMAN',
                    prompt=(
                        'Now you are given a code base consisting of a '
                        'large amount of functions and the corresponding '
                        'comments. In the end, I will call some functions '
                        'defined in the code base. Please carefully read '
                        'these codes and comments and answer the question.'
                    )
                ),
            ],
            round=[
                dict(role='HUMAN', prompt='{context}\n\n{question}'),
                dict(role='BOT', prompt=''),
            ],
        )),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer, max_out_len=512)
)

LEval_codeU_eval_cfg = dict(
    evaluator=dict(type=LEvalCodeUEvaluator),
    pred_role='BOT'
)

LEval_codeU_datasets = [
    dict(
        type=LEvalCodeUDataset,
        abbr='LEval_codeU',
        path='L4NLP/LEval',
        name='codeU',
        trust_remote_code=True,
        reader_cfg=LEval_codeU_reader_cfg,
        infer_cfg=LEval_codeU_infer_cfg,
        eval_cfg=LEval_codeU_eval_cfg)
]
