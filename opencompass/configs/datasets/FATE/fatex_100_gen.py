# flake8: noqa: E501, W291  (prompt literal keeps upstream trailing spaces)
from opencompass.datasets import FateXDataset, FateXEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

FATEX_PROMPT = """You are an expert in Lean 4 and Mathematics. Please finish the following proof in Lean4 code. 
        Do not change the original statement. Copy the final statement to prove exactly. 
        Please include the complete header (including imports and namespaces) so that your code can 
        pass the Lean4 compiler. Please solve the statement step by step and provide your complete 
        Lean4 code between ```lean4 and ``` after careful reasoning. 
    The statement for you to complete is: 

    ```lean4
        {formal_statement}
    ```"""

fatex_reader_cfg = dict(
    input_columns=['formal_statement'],
    output_column='problem_id',
)

fatex_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[dict(role='user', content=FATEX_PROMPT)],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

fatex_eval_cfg = dict(
    evaluator=dict(type=FateXEvaluator),
    pred_role='BOT',
)

fatex_datasets = [
    dict(
        type=FateXDataset,
        abbr='fatex',
        path='opencompass/FATE-X',
        reader_cfg=fatex_reader_cfg,
        infer_cfg=fatex_infer_cfg,
        eval_cfg=fatex_eval_cfg,
    )
]
