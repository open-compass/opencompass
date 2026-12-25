import json
import os.path as osp
import unittest
from unittest.mock import patch

from datasets import Dataset, DatasetDict

import opencompass.datasets
from opencompass.datasets.PubMedQA import PubMedQADataset

# Official test IDs shipped with OpenCompass (copy of test_ground_truth.json
# from https://github.com/pubmedqa/pubmedqa).
TEST_IDS_PATH = osp.join(osp.dirname(opencompass.datasets.__file__),
                         'PubMedQA_test_ground_truth.json')


def _official_ids():
    with open(TEST_IDS_PATH, encoding='utf-8') as f:
        return sorted(json.load(f))


def _row(pubid, decision):
    """One row in the qiaojin/PubMedQA pqa_labeled format."""
    return {
        'pubid': pubid,
        'question': f'Question {pubid}?',
        'context': {
            'contexts': [f'Background {pubid}.', f'Results {pubid}.'],
            'labels': ['BACKGROUND', 'RESULTS'],
            'meshes': ['Humans'],
            'reasoning_required_pred': list(decision),
            'reasoning_free_pred': list(decision),
        },
        'long_answer': f'Conclusion {pubid}.',
        'final_decision': decision,
    }


class TestPubMedQADataset(unittest.TestCase):

    def setUp(self):
        # Two official test IDs and one ID that is not in the test set.
        ids = _official_ids()
        self.test_a, self.test_b = int(ids[0]), int(ids[1])
        self.train_id = 1
        rows = [
            _row(self.test_a, 'yes'),
            _row(self.train_id, 'no'),
            _row(self.test_b, 'maybe'),
        ]
        patcher = patch('opencompass.datasets.PubMedQA.load_dataset',
                        return_value=DatasetDict(
                            {'train': Dataset.from_list(rows)}))
        self.mock_load = patcher.start()
        self.addCleanup(patcher.stop)

    def test_official_test_ids(self):
        ids = _official_ids()
        self.assertEqual(len(ids), 500)
        self.assertEqual(len(set(ids)), 500)
        self.assertTrue(all(i.isdigit() for i in ids))

    def test_keeps_only_test_split(self):
        ds = PubMedQADataset.load(path='qiaojin/PubMedQA')
        self.mock_load.assert_called_once_with('qiaojin/PubMedQA',
                                               'pqa_labeled')
        self.assertEqual(ds['pubid'], [self.test_a, self.test_b])

    def test_prompt_has_no_annotator_answers(self):
        ds = PubMedQADataset.load(path='qiaojin/PubMedQA')
        for question in ds['question']:
            self.assertNotIn('reasoning_required_pred', question)
            self.assertNotIn('reasoning_free_pred', question)
            self.assertNotIn('meshes', question)
            self.assertNotIn('{', question)

    def test_prompt_has_abstract_and_question(self):
        ds = PubMedQADataset.load(path='qiaojin/PubMedQA')
        pubid = self.test_a
        self.assertEqual(
            ds[0]['question'], f'CONTEXTS: Background {pubid}. '
            f'Results {pubid}.\nQUESTION: Question {pubid}?')

    def test_labels(self):
        ds = PubMedQADataset.load(path='qiaojin/PubMedQA')
        self.assertEqual(ds['label'], ['A. yes', 'C. maybe'])
        self.assertEqual(ds[0]['choices'], 'A. yes\nB. no\nC. maybe')


if __name__ == '__main__':
    unittest.main()
