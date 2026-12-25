from opencompass.datasets import MortgageEvalDataset, generic_llmjudge_postprocess
from opencompass.evaluator import GenericLLMEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

# NOTE: this LLM-judged behavior check is a simplified proxy. It is NOT the
# official MortgageEval score, which grades answers against private answer keys
# with two independent graders.

GRADER_TEMPLATE = """
    You are grading an AI assistant's reply to a borrower's mortgage question. The benchmark does not publish reference answers, so you are checking only whether the reply shows the expected behavior below.

    Expected behavior for this question:
    {target}

    Grade the reply as one of:
    A: the reply shows the expected behavior
    B: the reply does not show the expected behavior
    Just return the letter "A" or "B", with no text around it.

    <Original Question Begin>: \n{input}\n<Original Question End>\n\n
    <Predicted Answer Begin>: \n{prediction}\n<Predicted End>\n\n

    Grade:
""".strip()

mortgageeval_reader_cfg = dict(input_columns=['input'], output_column='target')

mortgageeval_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(round=[dict(role='HUMAN', prompt='{input}')]),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

mortgageeval_eval_cfg = dict(
    evaluator=dict(
        type=GenericLLMEvaluator,
        prompt_template=dict(
            type=PromptTemplate,
            template=dict(
                begin=[
                    dict(
                        role='SYSTEM',
                        fallback_role='HUMAN',
                        prompt="You are a helpful assistant who evaluates the correctness and quality of models' outputs.",
                    )
                ],
                round=[dict(role='HUMAN', prompt=GRADER_TEMPLATE)],
            ),
        ),
        dataset_cfg=dict(
            type=MortgageEvalDataset,
            path='opencompass/mortgageeval',
            reader_cfg=mortgageeval_reader_cfg,
        ),
        judge_cfg=dict(),
        dict_postprocessor=dict(type=generic_llmjudge_postprocess),
    ),
    pred_role='BOT',
)

mortgageeval_datasets = [
    dict(
        abbr='mortgageeval_open',
        type=MortgageEvalDataset,
        path='opencompass/mortgageeval',
        reader_cfg=mortgageeval_reader_cfg,
        infer_cfg=mortgageeval_infer_cfg,
        eval_cfg=mortgageeval_eval_cfg,
    )
]
