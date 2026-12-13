"""Workgrade's five public changing-instructions prompts."""

import hashlib
import json
import os
import re
from pathlib import Path

from datasets import Dataset
from huggingface_hub import hf_hub_download

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import LOAD_DATASET
from opencompass.utils.datasets_info import DATASETS_MAPPING

from .base import BaseDataset

DATASET_ID = 'Cryptojim/workgrade-record-changes'
REVISION = '350780ca784ee570de9dfac23ac74f133c89f823'
DIGEST = 'b925c5c0bbb48f55b3311307e89cac159be4284c637eb5b5fc49c8e3c516ae09'


def _source(path):
    if path == DATASET_ID:
        entry = DATASETS_MAPPING[DATASET_ID]
        cached = Path(os.getenv('COMPASS_DATA_CACHE', '')) / entry['local']
        if cached.is_file():
            return cached
        return Path(
            hf_hub_download(repo_type='dataset',
                            repo_id=entry['hf_id'],
                            filename='data/prompts.jsonl',
                            revision=REVISION))
    return Path(path)


@LOAD_DATASET.register_module()
class WorkgradeDataset(BaseDataset):
    """Each example contains the same 15 jobs under one record condition."""

    @staticmethod
    def load(path, **kwargs):
        data = _source(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != DIGEST:
            raise ValueError('Unexpected Workgrade prompts.jsonl digest')
        return Dataset.from_list(
            [json.loads(line) for line in data.splitlines()])


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Repeated object key')
    return result


def _constant(text):
    raise ValueError('Invalid JSON constant ' + text)


def _orders(text, key):
    """Parse a single object, optionally wrapped in a Markdown code block."""
    text = text.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text,
                          re.IGNORECASE | re.DOTALL)
    try:
        answer = json.loads(fenced.group(1) if fenced else text,
                            object_pairs_hook=_unique,
                            parse_constant=_constant)
    except (ValueError, RecursionError):
        return {}
    if not isinstance(answer, dict) or not answer.keys() <= key.keys():
        return {}
    return answer


class WorkgradeEvaluator(BaseEvaluator):
    """Report correct work orders as a percentage of all graded orders."""

    def score(self, predictions, references):
        if not references or len(predictions) != len(references):
            raise ValueError('Expected one response per Workgrade prompt')
        details = []
        hits = total = 0
        for text, reference in zip(predictions, references):
            if not isinstance(text, str):
                raise ValueError('No returned response for a Workgrade prompt')
            key = json.loads(reference)
            answer = _orders(text, key)
            grades = {}
            for job, expected in key.items():
                row = answer.get(job)
                # Python equates true and 1. Quantities cannot be booleans.
                grades[job] = (row == expected
                               and not isinstance(row[1], bool))
            hits += sum(grades.values())
            total += len(grades)
            details.append(dict(pred=text, gold=key, by_job=grades))
        return dict(work_order_accuracy=100.0 * hits / total, details=details)
