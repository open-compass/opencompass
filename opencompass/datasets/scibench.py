import json
import math
import os.path as osp
import re

from datasets import Dataset

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import (ICL_EVALUATORS, LOAD_DATASET,
                                  TEXT_POSTPROCESSORS)
from opencompass.utils import get_data_path

from .base import BaseDataset


@LOAD_DATASET.register_module()
class ScibenchDataset(BaseDataset):

    @staticmethod
    def load(path: str, name: str):
        path = get_data_path(path, local_mode=True)
        train_data = []

        filename = osp.join(path, f'{name}.json')
        with open(filename, 'r') as infile:
            raw_data = json.load(infile)

        for entry in raw_data:
            train_data.append({
                'question': entry['problem_text'].strip(),
                'answer': entry['answer_number'].strip()
            })

        dataset = Dataset.from_list(train_data)
        return dataset


@TEXT_POSTPROCESSORS.register_module('scibench')
def scibench_postprocess(text: str) -> str:
    ans = text
    ans_line = ans.split('answer is')
    if len(ans_line) != 1:
        ans = ans_line[1].strip()

    match = re.search(r'\\boxed\{(.+?)\}', ans)
    if match:
        extracted_content = match.group(1)
        return extracted_content

    output = re.sub(r'(\d),(\d)', r'\1\2', ans)
    # Keep exponent notation such as 1.2e-3 as one number.
    numbers = re.findall(r'-?\d*\.?\d+(?:[eE][-+]?\d+)?', output)
    if numbers:
        return numbers[-1]

    return ans


def _to_float(text: str) -> float:
    return float(str(text).replace(',', '').replace('\u2212', '-').strip())


def scibench_equiv(prediction: str, answer: str, rel_tol: float = 0.05):
    """Whether a predicted number matches a SciBench answer.

    Follows ``equiv`` in the official SciBench evaluation code
    (``eval/eval_zero.py``): the prediction, or its first whitespace
    separated token, must be within a relative tolerance of 5% of the
    answer.
    """
    try:
        target = _to_float(answer)
    except ValueError:
        return False
    prediction = str(prediction).strip()
    for candidate in [prediction] + prediction.split()[:1]:
        try:
            if math.isclose(_to_float(candidate), target, rel_tol=rel_tol):
                return True
        except ValueError:
            continue
    return False


@ICL_EVALUATORS.register_module()
class ScibenchEvaluator(BaseEvaluator):
    """SciBench evaluator with the 5% relative tolerance of the official
    evaluation code."""

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different '
                'length'
            }
        details = []
        correct = 0
        for pred, ref in zip(predictions, references):
            is_correct = scibench_equiv(pred, ref)
            correct += is_correct
            details.append({
                'pred': pred,
                'answer': ref,
                'correct': is_correct
            })
        return {
            'accuracy': 100 * correct / len(predictions),
            'details': details
        }
