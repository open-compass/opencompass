import json
import os
import re

from datasets import Dataset

from opencompass.registry import DICT_POSTPROCESSORS, LOAD_DATASET

from .base import BaseDataset
from .generic import get_final_results

__all__ = ['MedRoundsQADataset', 'medroundsqa_llmjudge_postprocess']

DEFAULT_REPO_ID = 'youssefkhalil320/MedRoundsQA'
DEFAULT_REVISION = '2b9b65e7a027cfb5ba67da4787dd6d0f38ffaac8'
DATA_FILE = 'data/medroundsqa_merged_1387_gpt-4o.json'


@LOAD_DATASET.register_module()
class MedRoundsQADataset(BaseDataset):
    """MedRoundsQA single-turn diagnosis from structured clinical records.

    The released JSON is read as is: ``datasets.load_dataset`` infers a JSON
    feature for the mixed-type record fields and decodes strings such as
    ``"55"`` to numbers, which would change the prompt text.
    """

    @staticmethod
    def load(path: str = DEFAULT_REPO_ID,
             revision: str = DEFAULT_REVISION,
             **kwargs):
        if os.path.isfile(path):
            data_file = path
        elif os.path.isdir(path):
            data_file = os.path.join(path, DATA_FILE)
        else:
            from huggingface_hub import hf_hub_download
            data_file = hf_hub_download(repo_id=path,
                                        repo_type='dataset',
                                        filename=DATA_FILE,
                                        revision=revision)
        with open(data_file, encoding='utf-8') as f:
            rows = json.load(f)
        items = []
        for row in rows:
            record = dict(row['record'])
            answer = record.pop('ground_truth_diagnosis')
            items.append({
                'id': str(row['id']),
                'specialty': row['specialty'],
                'record': json.dumps(record, ensure_ascii=False),
                'answer': answer,
            })
        return Dataset.from_list(items)


def parse_medroundsqa_judgement(judgement: str) -> str:
    """Read the verdict as the reference evaluate_diagnoses.py does."""
    match = re.search(r'\b(correct|incorrect)\b', judgement.strip().lower())
    return match.group(1) if match else 'unknown'


@DICT_POSTPROCESSORS.register_module()
def medroundsqa_llmjudge_postprocess(output: dict, output_path: str) -> dict:
    judged_answers, references, responses = [], [], []
    for value in output.values():
        responses.append(value['prediction'])
        judged_answers.append(parse_medroundsqa_judgement(value['prediction']))
        references.append(value.get('gold', ''))
    results = get_final_results(judged_answers,
                                references,
                                responses,
                                true_tag='correct',
                                false_tag='incorrect')
    results['details'] = output
    return results
