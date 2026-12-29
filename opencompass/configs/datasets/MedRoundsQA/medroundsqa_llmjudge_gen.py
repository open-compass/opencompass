from opencompass.datasets import (MedRoundsQADataset,
                                  medroundsqa_llmjudge_postprocess)
from opencompass.evaluator import GenericLLMEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

medroundsqa_reader_cfg = dict(input_columns=['record'], output_column='answer')

# Single-turn prompt of the reference run_single_turn.py, verbatim.
QUERY_TEMPLATE = ('You are a medical doctor. Review the clinical record and '
                  'return only the\nsingle most likely diagnosis, without '
                  'explanation.\n\nClinical record:\n{record}')

# Judge prompt of the reference medroundsqa/prompts.py (paper Appendix J.1),
# verbatim except the placeholders: question -> record,
# model_answer -> prediction, ground_truth -> answer.
GRADER_TEMPLATE = """You are an expert medical evaluation judge.

Determine whether the model's proposed diagnosis is clinically equivalent to the
ground-truth diagnosis for this case.

Clinical record (reference diagnosis removed):
{record}

Model answer:
{prediction}

Ground-truth diagnosis:
{answer}

Mark correct for clear synonyms, standard abbreviations, or equivalent specificity
when the core diagnosis is the same. Mark incorrect for a different condition, a
symptom alone, an answer too vague to identify the diagnosis, a negated/rule-out
diagnosis, or an uncommitted differential. If multiple diagnoses are given, mark
correct only when the ground truth is clearly selected as primary.

Respond with exactly: correct or incorrect"""

medroundsqa_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[{'role': 'user', 'content': QUERY_TEMPLATE}],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer),
)

# The paper judges with gpt-4o-2024-08-06 at temperature 0.
medroundsqa_eval_cfg = dict(
    evaluator=dict(
        type=GenericLLMEvaluator,
        prompt_template=dict(
            type=RawPromptTemplate,
            messages=[{'role': 'user', 'content': GRADER_TEMPLATE}],
        ),
        dataset_cfg=dict(
            type=MedRoundsQADataset,
            path='youssefkhalil320/MedRoundsQA',
            reader_cfg=medroundsqa_reader_cfg,
        ),
        judge_cfg=dict(),
        dict_postprocessor=dict(type=medroundsqa_llmjudge_postprocess),
    ), )

medroundsqa_datasets = [
    dict(
        type=MedRoundsQADataset,
        abbr='medroundsqa',
        path='youssefkhalil320/MedRoundsQA',
        reader_cfg=medroundsqa_reader_cfg,
        infer_cfg=medroundsqa_infer_cfg,
        eval_cfg=medroundsqa_eval_cfg,
    )
]
