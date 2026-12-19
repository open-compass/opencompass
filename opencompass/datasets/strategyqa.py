import json
import re
from os import environ

from datasets import Dataset

from opencompass.registry import LOAD_DATASET, TEXT_POSTPROCESSORS
from opencompass.utils import get_data_path

from .base import BaseDataset

# A verdict counts only at the end of its phrase: `no.` is a verdict, while
# `no longer clear` is not. Besides sentence punctuation, a closing bracket,
# quote or backtick, a slash, a dash or a `because` clause can follow the
# verdict: `yes (because ...)`, `yes [because ...]`, `` `yes` ``,
# `yes - because ...`, `yes — because ...`.
_VERDICT_SEPARATOR = r"[.,!?;:/)\]}\"'`*(\[]|[-–—]|because\b|$"
_VERDICT_END = r'(?=\s*(?:' + _VERDICT_SEPARATOR + r'|\n))'
# The marker-less fallback must not read a wrapped line as a phrase end:
# `There is no\ndoubt.` is one sentence, while a blank line ends it.
_VERDICT_END_FALLBACK = (r'(?=\s*(?:' + _VERDICT_SEPARATOR +
                         r'|\n\s*(?:\n|$)))')
# "answer is not yes" is a negative verdict, so the marker carries the
# negation instead of being a separate early return.
_ANSWER_MARKER = re.compile(
    r'answer\s+is\s*(not\s+)?[:,]?\s*(yes|no)' + _VERDICT_END, re.IGNORECASE)


@TEXT_POSTPROCESSORS.register_module('strategyqa')
def strategyqa_pred_postprocess(text: str) -> str:
    # An explicit "answer is yes/no" is the verdict, and the last one wins: a
    # model that corrects itself ends with the answer it wants. Without a
    # marker, the first yes or no in the output is, since later ones sit in the
    # reasoning.
    markers = list(_ANSWER_MARKER.finditer(text))
    if markers:
        marker = markers[-1]
        verdict = marker.group(2).lower()
        if marker.group(1):
            verdict = 'no' if verdict == 'yes' else 'yes'
        return verdict
    match = re.search(r'(?<![a-z])(yes|no)' + _VERDICT_END_FALLBACK,
                      text.lower())
    if match:
        return match.group(1)
    return ''


@TEXT_POSTPROCESSORS.register_module('strategyqa_dataset')
def strategyqa_dataset_postprocess(text: str) -> str:
    return 'yes' if str(text) == 'True' else 'no'


@LOAD_DATASET.register_module()
class StrategyQADataset(BaseDataset):

    @staticmethod
    def load(path):
        path = get_data_path(path)

        if environ.get('DATASET_SOURCE') == 'ModelScope':
            from modelscope import MsDataset
            dataset = MsDataset.load(path, split='train')
        else:
            with open(path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            dataset = Dataset.from_list(dataset)
        return dataset
