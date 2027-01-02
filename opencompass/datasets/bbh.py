import json
import os.path as osp
import re
from os import environ

from datasets import Dataset

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import (ICL_EVALUATORS, LOAD_DATASET,
                                  TEXT_POSTPROCESSORS)
from opencompass.utils import get_data_path

from .base import BaseDataset


@LOAD_DATASET.register_module()
class BBHDataset(BaseDataset):

    @staticmethod
    def load(path: str, name: str):
        path = get_data_path(path)
        if environ.get('DATASET_SOURCE') == 'ModelScope':
            from modelscope import MsDataset
            dataset = MsDataset.load(path, subset_name=name, split='test')
        else:
            with open(osp.join(path, f'{name}.json'), 'r') as f:
                data = json.load(f)['examples']
            dataset = Dataset.from_list(data)
        return dataset


@TEXT_POSTPROCESSORS.register_module('bbh-mcq')
def bbh_mcq_postprocess(text: str) -> str:
    # A model may continue the few-shot prompt with another question.
    text = re.split(r'\n[ \t]*Q:', text.strip(), maxsplit=1)[0]
    # A bare choice can introduce a justification. Leave prose such as
    # "A Beautiful Mind (C)" to the parenthesized option search below.
    # Ignore hypothetical/conditional clauses like "If the answer is A, ...".
    matches = re.findall(
        r'(?i:(?P<cond>\b(?:even\s+if|what\s+if|in\s+case|given\s+that'
        r'|if|unless|whether|whenever|when|suppose|supposing'
        r'|assuming|imagine|provided)\s+(?:the\s+)?answer\s+(?:is|was))'
        r'|(?P<ans>answer\s+is))\b\s*(?::\s*)?(?:\*\*)?\(?([A-Z])\b'
        r'(?=[ \t]*(?:$|[^\w \t]|(?i:because|since)\b))', text)
    choices = [choice for cond, _, choice in matches if not cond]
    if choices:
        return choices[-1]

    # Stop at the next "answer is " so later prose cannot override it.
    ans_parts = text.split('answer is ', 2)
    ans = (ans_parts[1] if len(ans_parts) > 1 else ans_parts[0]).strip()
    match = re.search(r'\(([A-Z])\)*', ans)
    if match:
        return match.group(1)
    match = re.search(r'([A-Z])', ans)
    if match:
        return match.group(1)
    return ans


@TEXT_POSTPROCESSORS.register_module('bbh-freeform')
def bbh_freeform_postprocess(text: str) -> str:
    ans = text
    ans_line = re.split(r'answer is\s*:?\s*', ans, flags=re.IGNORECASE)
    if len(ans_line) != 1:
        ans = ans_line[-1].strip()
    ans = ans.split('\n')[0].strip()

    if ans.endswith('.'):
        ans = ans[:-1].strip()

    match = re.search(r'\*\*(.*?)\*\*', ans)
    if match:
        ans = match.group(1).strip()

    match = re.match(r'^(yes|no)\b', ans, flags=re.IGNORECASE)
    if match:
        return match.group(1).capitalize()

    match = re.match(r'^(true|false)\b', ans, flags=re.IGNORECASE)
    if match:
        return match.group(1).capitalize()

    if not re.search(r'\d\s*,\s*\d', ans):
        ans = re.sub(r'\s*,\s*', ' ', ans)
    ans = re.sub(r'\s+', ' ', ans).strip()

    return ans


@ICL_EVALUATORS.register_module()
class BBHEvaluator(BaseEvaluator):

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different '
                'length'
            }

        predictions = [bbh_freeform_postprocess(pred) for pred in predictions]
        references = [bbh_freeform_postprocess(ref) for ref in references]

        details = []
        cnt = 0
        for pred, ref in zip(predictions, references):
            detail = {'pred': pred, 'answer': ref, 'correct': False}
            if pred.casefold() == ref.casefold():
                cnt += 1
                detail['correct'] = True
            details.append(detail)

        score = cnt / len(predictions) * 100

        return {'score': score, 'details': details}


@ICL_EVALUATORS.register_module()
class BBHEvaluator_mcq(BaseEvaluator):

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different '
                'length'
            }
        details = []
        cnt = 0
        for pred, ref in zip(predictions, references):
            detail = {'pred': pred, 'answer': ref, 'correct': False}
            if pred == ref:
                cnt += 1
                detail['correct'] = True
            details.append(detail)

        score = cnt / len(predictions) * 100

        return {'score': score, 'details': details}
