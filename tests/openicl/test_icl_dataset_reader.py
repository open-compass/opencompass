import unittest

from datasets import Dataset, DatasetDict

from opencompass.openicl import DatasetReader


class TestDatasetReaderSplits(unittest.TestCase):

    def test_swapped_splits_use_original_rows(self):
        source = DatasetDict(train=Dataset.from_dict({'text': ['held out']}),
                             test=Dataset.from_dict({'text': ['example']}))
        reader = DatasetReader(source,
                               input_columns='text',
                               output_column=None,
                               train_split='test',
                               test_split='train')

        self.assertEqual(reader.dataset['train']['text'], ['example'])
        self.assertEqual(reader.dataset['test']['text'], ['held out'])

    def test_ranges_on_a_shared_split_are_independent(self):
        source = Dataset.from_dict({'text': ['a', 'b', 'c', 'd']})
        reader = DatasetReader(source,
                               input_columns='text',
                               output_column=None,
                               train_range='[:2]',
                               test_split='train',
                               test_range='[2:]')

        self.assertEqual(reader.dataset['train']['text'], ['a', 'b'])
        self.assertEqual(reader.dataset['test']['text'], ['c', 'd'])
