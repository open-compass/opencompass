import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tools


class FakeDataset:

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, column):
        return [row[column] for row in self.rows]

    def map(self, function):
        return FakeDataset([function(dict(row)) for row in self.rows])


class TestCaseAnalyzer(unittest.TestCase):

    def setUp(self):
        tool_attributes = patch.dict(tools.__dict__)
        tool_attributes.start()
        self.addCleanup(tool_attributes.stop)
        self.modules = patch.dict(
            sys.modules, {
                'mmengine': SimpleNamespace(load=self._load_json),
                'mmengine.config': SimpleNamespace(Config=dict,
                                                  ConfigDict=dict),
                'mmengine.utils':
                SimpleNamespace(mkdir_or_exist=lambda path: os.makedirs(
                    path, exist_ok=True)),
                'tqdm': SimpleNamespace(tqdm=lambda items: items),
                'opencompass.registry': SimpleNamespace(
                    TEXT_POSTPROCESSORS={'strip': str.strip}),
                'opencompass.utils': SimpleNamespace(
                    build_dataset_from_cfg=None,
                    get_infer_output_path=None),
            })
        self.modules.start()
        self.addCleanup(self.modules.stop)
        from tools import case_analyzer
        self.case_analyzer = case_analyzer

    @staticmethod
    def _load_json(filename):
        with open(filename, encoding='utf-8') as stream:
            return json.load(stream)

    def _run(self, eval_cfg, dataset, reader_cfg=None):
        with tempfile.TemporaryDirectory() as tmp_dir:
            def output_path(model_cfg, dataset_cfg, directory):
                return str(Path(directory) / 'cases.json')

            predictions = Path(tmp_dir) / 'predictions' / 'cases.json'
            predictions.parent.mkdir()
            predictions.write_text(
                json.dumps({
                    '0': {
                        'prediction': 'A',
                        'origin_prompt': 'Question',
                    }
                }),
                encoding='utf-8')
            cfg = {
                'model': {},
                'dataset': {
                    'eval_cfg': eval_cfg,
                    'reader_cfg': reader_cfg or {},
                },
                'work_dir': tmp_dir,
            }
            with patch.object(self.case_analyzer,
                              'build_dataset_from_cfg',
                              return_value=dataset), \
                    patch.object(self.case_analyzer,
                                 'get_infer_output_path',
                                 side_effect=output_path):
                self.case_analyzer.BadcaseShower(cfg).run()

            all_cases = self._load_json(
                Path(tmp_dir) / 'case_analysis' / 'all' / 'cases.json')
            bad_cases = self._load_json(
                Path(tmp_dir) / 'case_analysis' / 'bad' / 'cases.json')
            self.assertEqual(all_cases, bad_cases)
            self.assertEqual(all_cases[0]['prediction'], 'A')
            return all_cases[0]['reference']

    def test_uses_inference_test_split(self):
        dataset = SimpleNamespace(
            dataset=FakeDataset([{'reference': 'unused'}]),
            test=FakeDataset([{'reference': 'gold'}]))
        reference = self._run({'ds_column': 'reference'}, dataset)
        self.assertEqual(reference, 'gold')

    def test_resolves_original_split(self):
        dataset = SimpleNamespace(
            dataset={'validation': FakeDataset([{'answer': 'gold'}])},
            test=FakeDataset([{'answer': 'unused'}]))
        reference = self._run({
            'ds_split': 'validation',
            'ds_column': 'answer',
        }, dataset)
        self.assertEqual(reference, 'gold')

    def test_missing_split_uses_inference_test_split(self):
        dataset = SimpleNamespace(
            dataset=FakeDataset([{'answer': 'unused'}]),
            test=FakeDataset([{'answer': 'gold'}]))
        reference = self._run({
            'ds_split': 'validation',
            'ds_column': 'answer',
        }, dataset)
        self.assertEqual(reference, 'gold')

    def test_missing_reference_column_still_raises(self):
        dataset = SimpleNamespace(
            dataset=FakeDataset([{'answer': 'unused'}]),
            test=FakeDataset([{'answer': 'gold'}]))
        with self.assertRaises(KeyError):
            self._run({
                'ds_split': 'validation',
                'ds_column': 'missing',
            }, dataset)

    def test_none_column_uses_reader_output_column(self):
        dataset = SimpleNamespace(test=FakeDataset([{'answer': 'gold'}]))
        reference = self._run({'ds_column': None}, dataset,
                              {'output_column': 'answer'})
        self.assertEqual(reference, 'gold')

    def test_missing_column_without_reader_output_does_not_crash(self):
        dataset = SimpleNamespace(test=FakeDataset([{'question': 'Question'}]))
        reference = self._run({}, dataset)
        self.assertEqual(reference, 'None')

    def test_postprocesses_reference_column(self):
        for split in (None, 'validation'):
            with self.subTest(split=split):
                test_set = FakeDataset([{'eval_infos': ' gold '}])
                dataset = SimpleNamespace(
                    dataset={'validation': test_set}, test=test_set)
                reference = self._run({
                    'ds_split': split,
                    'ds_column': 'eval_infos',
                    'dataset_postprocessor': {'type': 'strip'},
                }, dataset)
                self.assertEqual(reference, 'gold')
                self.assertEqual(test_set['eval_infos'], [' gold '])

    def test_postprocessor_without_reference_column_does_not_crash(self):
        dataset = SimpleNamespace(test=FakeDataset([{'question': 'Question'}]))
        reference = self._run({
            'dataset_postprocessor': {'type': 'strip'},
        }, dataset)
        self.assertEqual(reference, 'None')


if __name__ == '__main__':
    unittest.main()
