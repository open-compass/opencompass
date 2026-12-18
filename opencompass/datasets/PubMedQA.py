import json
import os.path as osp

from datasets import Dataset, load_dataset

from opencompass.registry import LOAD_DATASET

from .base import BaseDataset

# Official PubMedQA test set: the 500 PubMed IDs in data/test_ground_truth.json
# of https://github.com/pubmedqa/pubmedqa (MIT License), copied unchanged.
# The other 500 labeled questions are the official training pool.
TEST_IDS_PATH = osp.join(osp.dirname(__file__),
                         'PubMedQA_test_ground_truth.json')


def load_test_ids():
    """Return the PubMed IDs (strings) of the official test questions."""
    with open(TEST_IDS_PATH, encoding='utf-8') as f:
        return set(json.load(f))


@LOAD_DATASET.register_module()
class PubMedQADataset(BaseDataset):

    @staticmethod
    def load_single(path):
        test_ids = load_test_ids()
        dataset = []
        ds = load_dataset(path, 'pqa_labeled')
        for data in ds['train']:
            if str(data['pubid']) not in test_ids:
                continue
            # Use only the abstract text. `context` also holds the two
            # annotators' answers (`reasoning_required_pred`,
            # `reasoning_free_pred`) and MeSH terms.
            abstract = ' '.join(data['context']['contexts'])
            data['question'] = (f'CONTEXTS: {abstract}\n'
                                f"QUESTION: {data['question']}")
            choices = 'A. yes\nB. no\nC. maybe'
            data['choices'] = choices
            if data['final_decision'] == 'yes':
                data['label'] = 'A. yes'
            elif data['final_decision'] == 'no':
                data['label'] = 'B. no'
            else:
                data['label'] = 'C. maybe'

            dataset.append(data)

        return Dataset.from_list(dataset)

    @staticmethod
    def load(path):
        dataset = PubMedQADataset.load_single(path)
        return dataset
