# flake8: noqa: E501, W291  (prompt literal keeps upstream trailing spaces)
from opencompass.datasets import FateHDataset, FateHEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

FATEH_PROMPT = """You are an expert in Lean 4 and Mathematics. Please finish the following proof in Lean4 code. 
        Do not change the original statement. Copy the final statement to prove exactly. 
        Please include the complete header (including imports and namespaces) so that your code can 
        pass the Lean4 compiler. Please solve the statement step by step and provide your complete 
        Lean4 code between ```lean4 and ``` after careful reasoning. 
    The statement for you to complete is: 

    ```lean4
        {formal_statement}
    ```"""

fateh_reader_cfg = dict(
    input_columns=['formal_statement'],
    output_column='problem_id',
)

fateh_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[dict(role='user', content=FATEH_PROMPT)],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

fateh_eval_cfg = dict(
    evaluator=dict(type=FateHEvaluator),
    pred_role='BOT',
)

fateh_datasets = [
    dict(
        type=FateHDataset,
        abbr='fateh',
        path='opencompass/FATE-H',
        reader_cfg=fateh_reader_cfg,
        infer_cfg=fateh_infer_cfg,
        eval_cfg=fateh_eval_cfg,
    )
]
