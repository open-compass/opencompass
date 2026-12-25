import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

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
                'mmengine':
                SimpleNamespace(load=self._load_json),
                'mmengine.config':
                SimpleNamespace(Config=dict, ConfigDict=dict),
                'mmengine.utils':
                SimpleNamespace(mkdir_or_exist=lambda path: os.makedirs(
                    path, exist_ok=True)),
                'tqdm':
                SimpleNamespace(tqdm=lambda items: items),
                'opencompass.registry':
                SimpleNamespace(TEXT_POSTPROCESSORS={'strip': str.strip}),
                'opencompass.utils':
                SimpleNamespace(build_dataset_from_cfg=None,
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
            predictions.write_text(json.dumps(
                {'0': {
                    'prediction': 'A',
                    'origin_prompt': 'Question',
                }}),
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
        dataset = SimpleNamespace(dataset=FakeDataset([{
            'reference': 'unused'
        }]),
                                  test=FakeDataset([{
                                      'reference': 'gold'
                                  }]))
        reference = self._run({'ds_column': 'reference'}, dataset)
        self.assertEqual(reference, 'gold')

    def test_resolves_original_split(self):
        dataset = SimpleNamespace(
            dataset={'validation': FakeDataset([{
                'answer': 'gold'
            }])},
            test=FakeDataset([{
                'answer': 'unused'
            }]))
        reference = self._run(
            {
                'ds_split': 'validation',
                'ds_column': 'answer',
            }, dataset)
        self.assertEqual(reference, 'gold')

    def test_missing_split_uses_inference_test_split(self):
        dataset = SimpleNamespace(dataset=FakeDataset([{
            'answer': 'unused'
        }]),
                                  test=FakeDataset([{
                                      'answer': 'gold'
                                  }]))
        reference = self._run(
            {
                'ds_split': 'validation',
                'ds_column': 'answer',
            }, dataset)
        self.assertEqual(reference, 'gold')

    def test_missing_reference_column_still_raises(self):
        dataset = SimpleNamespace(dataset=FakeDataset([{
            'answer': 'unused'
        }]),
                                  test=FakeDataset([{
                                      'answer': 'gold'
                                  }]))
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
                dataset = SimpleNamespace(dataset={'validation': test_set},
                                          test=test_set)
                reference = self._run(
                    {
                        'ds_split': split,
                        'ds_column': 'eval_infos',
                        'dataset_postprocessor': {
                            'type': 'strip'
                        },
                    }, dataset)
                self.assertEqual(reference, 'gold')
                self.assertEqual(test_set['eval_infos'], [' gold '])

    def test_postprocessor_without_reference_column_does_not_crash(self):
        dataset = SimpleNamespace(test=FakeDataset([{'question': 'Question'}]))
        reference = self._run({
            'dataset_postprocessor': {
                'type': 'strip'
            },
        }, dataset)
        self.assertEqual(reference, 'None')


    def test_ppl_branch_with_integer_prediction(self):
        dataset = SimpleNamespace(dataset=FakeDataset([{
            'label': 0
        }, {
            'label': 1
        }]),
                                  test=FakeDataset([{
                                      'label': 0
                                  }, {
                                      'label': 1
                                  }]))
        predictions = {
            '0': {
                'prediction': 0,
                'in-context examples': '',
                'label: 0': {
                    'testing input': 'prompt for label 0',
                    'PPL': 1.5
                },
                'label: 1': {
                    'testing input': 'prompt for label 1',
                    'PPL': 2.5
                },
            },
            '1': {
                'prediction': 0,
                'in-context examples': '',
                'label: 0': {
                    'testing input': 'prompt for label 0',
                    'PPL': 1.5
                },
                'label: 1': {
                    'testing input': 'prompt for label 1',
                    'PPL': 2.5
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:

            def output_path(model_cfg, dataset_cfg, directory):
                return str(Path(directory) / 'cases.json')

            prediction_path = Path(tmp_dir) / 'predictions' / 'cases.json'
            prediction_path.parent.mkdir()
            prediction_path.write_text(json.dumps(predictions),
                                       encoding='utf-8')
            cfg = {
                'model': {},
                'dataset': {
                    'eval_cfg': {},
                    'reader_cfg': {
                        'output_column': 'label'
                    },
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

        self.assertEqual(len(all_cases), 2)
        self.assertEqual(len(bad_cases), 1)
        self.assertEqual(all_cases[0]['prediction'], '0')
        self.assertEqual(all_cases[0]['reference'], '0')
        self.assertEqual(all_cases[1]['prediction'], '0')
        self.assertEqual(all_cases[1]['reference'], '1')
        self.assertEqual(bad_cases[0]['reference'], '1')
        self.assertEqual(all_cases[0]['prediction_prompt'],
                         'prompt for label 0')
        self.assertEqual(all_cases[1]['reference_prompt'],
                         'prompt for label 1')
        self.assertEqual(all_cases[0]['prediction_PPL'], 1.5)
        self.assertEqual(all_cases[1]['reference_PPL'], 2.5)


class TestCaseAnalyzerWithRealDataset(unittest.TestCase):
    """Integration coverage for ``BadcaseShower`` against the real stack.

    ``TestCaseAnalyzer`` above drives ``tools/case_analyzer.py`` with
    ``FakeDataset`` doubles that only mimic ``datasets.Dataset`` and
    ``datasets.DatasetDict``. Those are unit tests: they pin the control
    flow of the tool down, but they cannot show that the tool works with
    the objects a real dataset loader actually produces -- which is
    exactly what issue #1419 was about.

    This class closes that gap. It builds real ``BaseDataset`` subclasses
    (``CMMLUDataset`` and ``CustomDataset``) on top of real ``datasets``
    objects, keeps the real ``reader_cfg`` of those datasets and runs the
    unmodified ``BadcaseShower.run()`` over them.

    Nothing is downloaded and no model is executed: the datasets are tiny
    CSV/JSONL files written to a temporary directory and the predictions are
    a temporary JSON file, so the test is fully offline.
    """

    # ``CMMLUDataset.load`` reads seven columns and drops the first one, so
    # the rows below mirror the upstream CMMLU CSV release. The dev and the
    # test split use different answers on purpose: a test that mixes the
    # two splits up has to fail.
    DEV_ROWS = [
        ('dev-1', 'dev question one', 'dev alpha comes first.',
         'dev bravo comes second.', 'dev charlie comes third.',
         'dev delta comes fourth.', 'D'),
        ('dev-2', 'dev question two', 'dev alpha comes first.',
         'dev bravo comes second.', 'dev charlie comes third.',
         'dev delta comes fourth.', 'A'),
        ('dev-3', 'dev question three', 'dev alpha comes first.',
         'dev bravo comes second.', 'dev charlie comes third.',
         'dev delta comes fourth.', 'B'),
    ]
    TEST_ROWS = [
        ('test-1', 'test question one', 'alpha comes first.',
         'bravo comes second.', 'charlie comes third.', 'delta comes fourth.',
         'A'),
        ('test-2', 'test question two', 'alpha comes first.',
         'bravo comes second.', 'charlie comes third.', 'delta comes fourth.',
         'B'),
        ('test-3', 'test question three', 'alpha comes first.',
         'bravo comes second.', 'charlie comes third.', 'delta comes fourth.',
         'C'),
    ]

    # ``CustomDataset`` reads JSONL and returns a plain ``Dataset`` instead
    # of a ``DatasetDict``, which is the second shape the tool has to cope
    # with.
    CUSTOM_ROWS = [
        {
            'question': 'custom question one',
            'answer': 'X'
        },
        {
            'question': 'custom question two',
            'answer': 'Y'
        },
    ]

    # The reader configuration of the CMMLU datasets, copied from
    # ``opencompass/configs/datasets/cmmlu/cmmlu_0shot_cot_gen_305931.py``.
    # ``train_split='dev'`` is what makes the reader map the ``dev`` split
    # of the DatasetDict onto its own ``train`` split.
    CMMLU_READER_CFG = {
        'input_columns': ['question', 'A', 'B', 'C', 'D'],
        'output_column': 'answer',
        'train_split': 'dev',
        'test_split': 'test',
    }

    @classmethod
    def setUpClass(cls):
        # The integration tests need the real third party stack: real
        # ``datasets`` objects, the real mmengine loader and the real
        # ``opencompass`` dataset classes. Skip the whole class when the
        # optional runtime dependencies are missing, so that this file
        # still collects in a minimal environment.
        datasets = pytest.importorskip('datasets')
        pytest.importorskip('mmengine')
        pytest.importorskip('torch')
        pytest.importorskip('transformers')
        cls.Dataset = datasets.Dataset
        cls.DatasetDict = datasets.DatasetDict
        cls.case_analyzer = pytest.importorskip('tools.case_analyzer')
        cls.CMMLUDataset = pytest.importorskip(
            'opencompass.datasets.cmmlu').CMMLUDataset
        cls.CustomDataset = pytest.importorskip(
            'opencompass.datasets.custom').CustomDataset

    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.work_dir = Path(self._tmp_dir.name)

        self.cmmlu_root = self._write_cmmlu_csvs(self.work_dir / 'cmmlu', {
            'dev': self.DEV_ROWS,
            'test': self.TEST_ROWS,
        })
        self.custom_path = self._write_jsonl(self.work_dir / 'custom.jsonl',
                                             self.CUSTOM_ROWS)

    @staticmethod
    def _write_cmmlu_csvs(root, rows_by_split):
        """Write the ``dev``/``test`` CSV files ``CMMLUDataset.load`` reads.

        ``CMMLUDataset.load`` expects ``<path>/<split>/<name>.csv`` with
        seven columns, the first of which is an id that the loader drops.
        """
        root = Path(root)
        for split, rows in rows_by_split.items():
            split_dir = root / split
            split_dir.mkdir(parents=True, exist_ok=True)
            with open(split_dir / 'tiny_subject.csv',
                      'w',
                      encoding='utf-8',
                      newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ['_id', 'question', 'A', 'B', 'C', 'D', 'answer'])
                writer.writerows(rows)
        return str(root)

    @staticmethod
    def _write_jsonl(path, rows):
        """Write the JSONL file ``CustomDataset.load`` reads."""
        with open(path, 'w', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')
        return str(path)

    def _cmmlu_dataset_cfg(self, eval_cfg):
        """A dataset config backed by a real ``CMMLUDataset`` instance.

        ``CMMLUDataset.load`` returns a ``DatasetDict``, so
        ``BaseDataset.dataset`` is a ``DatasetDict`` and the splits can be
        addressed by name.
        """
        return {
            'type': self.CMMLUDataset,
            'abbr': 'cmmlu_tiny',
            'path': self.cmmlu_root,
            'name': 'tiny_subject',
            'reader_cfg': dict(self.CMMLU_READER_CFG),
            'eval_cfg': dict(eval_cfg),
        }

    def _custom_dataset_cfg(self, eval_cfg):
        """A dataset config backed by a real ``CustomDataset`` instance.

        ``CustomDataset.load`` returns a plain ``Dataset``, so
        ``BaseDataset.dataset`` has no splits at all.
        """
        return {
            'type': self.CustomDataset,
            'abbr': 'custom_tiny',
            'path': self.custom_path,
            'reader_cfg': {
                'input_columns': ['question'],
                'output_column': 'answer',
            },
            'eval_cfg': dict(eval_cfg),
        }

    @staticmethod
    def _predictions(predictions):
        """Build the prediction file that the inference task would write."""
        return {
            str(index): {
                'prediction': prediction,
                'origin_prompt': f'prompt {index}',
            }
            for index, prediction in enumerate(predictions)
        }

    def _run_analyzer(self, dataset_cfg, predictions):
        """Run the unmodified analyzer and collect what it produced.

        Returns the parsed ``case_analysis/all`` and ``case_analysis/bad``
        outputs together with everything the tool printed, so that the
        tests can assert on the fallback message as well.
        """
        model_cfg = {'abbr': 'tiny-model'}
        predictions_path = self.case_analyzer.get_infer_output_path(
            model_cfg, dataset_cfg, str(self.work_dir / 'predictions'))
        Path(predictions_path).parent.mkdir(parents=True, exist_ok=True)
        with open(predictions_path, 'w', encoding='utf-8') as stream:
            json.dump(self._predictions(predictions), stream)

        cfg = {
            'model': model_cfg,
            'dataset': dataset_cfg,
            'work_dir': str(self.work_dir),
        }
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.case_analyzer.BadcaseShower(cfg).run()

        all_cases = self._read_cases(dataset_cfg, model_cfg, 'all')
        bad_cases = self._read_cases(dataset_cfg, model_cfg, 'bad')
        return all_cases, bad_cases, stdout.getvalue()

    def _read_cases(self, dataset_cfg, model_cfg, kind):
        path = self.case_analyzer.get_infer_output_path(
            model_cfg, dataset_cfg,
            str(self.work_dir / f'case_analysis/{kind}'))
        with open(path, encoding='utf-8') as stream:
            return json.load(stream)

    def test_cmmlu_loader_produces_a_dataset_dict(self):
        """The premise of issue #1419: the loader returns a DatasetDict.

        ``BaseDataset`` is not subscriptable, so the tool has to go through
        ``BaseDataset.dataset`` and ``BaseDataset.test`` to reach the
        references. Both of them are real ``datasets`` objects here.
        """
        dataset_cfg = self._cmmlu_dataset_cfg({})
        dataset = self.case_analyzer.build_dataset_from_cfg(dataset_cfg)

        self.assertIsInstance(dataset.dataset, self.DatasetDict)
        self.assertIsInstance(dataset.dataset['dev'], self.Dataset)
        self.assertIsInstance(dataset.dataset['test'], self.Dataset)
        self.assertEqual(len(dataset.dataset['dev']), len(self.DEV_ROWS))
        self.assertEqual(len(dataset.dataset['test']), len(self.TEST_ROWS))
        # The reader maps the original 'dev' split onto its own 'train'
        # split, but keeps 'dev' addressable in the DatasetDict.
        self.assertEqual(dataset.dataset['train']['answer'],
                         dataset.dataset['dev']['answer'])
        self.assertEqual(dataset.dataset['dev']['answer'], ['D', 'A', 'B'])
        # This is the TypeError that issue #1419 reported.
        with self.assertRaises(TypeError):
            dataset['answer']

    def test_default_split_reads_the_evaluation_split(self):
        """Without ``ds_split`` the references come from ``.test``.

        ``.test`` is the reader's evaluation split, i.e. the split the
        predictions were produced on, so pairing them row by row is
        meaningful.
        """
        dataset_cfg = self._cmmlu_dataset_cfg({})
        dataset = self.case_analyzer.build_dataset_from_cfg(dataset_cfg)
        cases, bad_cases, stdout = self._run_analyzer(dataset_cfg,
                                                      ['B', 'C', 'A'])

        self.assertEqual([case['reference'] for case in cases],
                         dataset.test['answer'])
        self.assertEqual([case['reference'] for case in cases],
                         ['A', 'B', 'C'])
        self.assertEqual(bad_cases, cases)
        self.assertNotIn('falling back', stdout)

    def test_explicit_split_reads_the_requested_split(self):
        """``ds_split`` selects the matching split of the DatasetDict."""
        dataset_cfg = self._cmmlu_dataset_cfg({'ds_split': 'dev'})
        dataset = self.case_analyzer.build_dataset_from_cfg(dataset_cfg)
        cases, _, stdout = self._run_analyzer(dataset_cfg, ['B', 'C', 'A'])

        self.assertEqual([case['reference'] for case in cases],
                         dataset.dataset['dev']['answer'])
        self.assertEqual([case['reference'] for case in cases],
                         ['D', 'A', 'B'])
        self.assertNotIn('falling back', stdout)

    def test_missing_split_falls_back_to_the_evaluation_split(self):
        """An unknown split falls back to the evaluation split."""
        dataset_cfg = self._cmmlu_dataset_cfg({'ds_split': 'validation'})
        cases, _, stdout = self._run_analyzer(dataset_cfg, ['B', 'C', 'A'])

        self.assertEqual([case['reference'] for case in cases],
                         ['A', 'B', 'C'])
        self.assertIn('split validation not found in the dataset', stdout)

    def test_output_column_defaults_to_the_reader_output_column(self):
        """``ds_column`` is optional, the reader's output column is used.

        The reader's ``output_column`` is the reference column of the
        dataset, so it is the column the references have to be read from
        when ``eval_cfg`` does not name one.
        """
        dataset_cfg = self._cmmlu_dataset_cfg({})
        dataset = self.case_analyzer.build_dataset_from_cfg(dataset_cfg)
        cases, _, _ = self._run_analyzer(dataset_cfg, ['B', 'C', 'A'])

        self.assertEqual(dataset.reader.output_column, 'answer')
        self.assertEqual([case['reference'] for case in cases],
                         dataset.test[dataset.reader.output_column])
        self.assertEqual([case['reference'] for case in cases],
                         ['A', 'B', 'C'])

    def test_explicit_output_column_overrides_the_reader_one(self):
        """An explicit ``ds_column`` wins over the reader's output column."""
        dataset_cfg = self._cmmlu_dataset_cfg({'ds_column': 'A'})
        cases, _, _ = self._run_analyzer(dataset_cfg, ['B', 'C', 'A'])

        self.assertEqual([case['reference'] for case in cases], [
            'alpha comes first.',
            'alpha comes first.',
            'alpha comes first.',
        ])

    def test_predictions_are_paired_with_references_in_row_order(self):
        """Every prediction keeps the reference of the same dataset row.

        The predictions are a rotation of the references, so a reference
        list that is off by one position produces a different pairing.
        """
        dataset_cfg = self._cmmlu_dataset_cfg({})
        cases, _, _ = self._run_analyzer(dataset_cfg, ['B', 'C', 'A'])

        self.assertEqual(cases, [
            {
                'origin_prompt': 'prompt 0',
                'prediction': 'B',
                'reference': 'A',
            },
            {
                'origin_prompt': 'prompt 1',
                'prediction': 'C',
                'reference': 'B',
            },
            {
                'origin_prompt': 'prompt 2',
                'prediction': 'A',
                'reference': 'C',
            },
        ])

    def test_plain_dataset_loader_falls_back_to_the_evaluation_split(self):
        """A loader that returns a plain Dataset has no splits at all.

        ``BaseDataset.dataset`` is then a ``datasets.Dataset`` and
        ``dataset.dataset[split]`` is a *column* lookup, which raises
        ``KeyError`` for every name that is not a column. The tool has to
        survive that and fall back to the evaluation split.
        """
        dataset_cfg = self._custom_dataset_cfg({'ds_split': 'validation'})
        dataset = self.case_analyzer.build_dataset_from_cfg(dataset_cfg)

        self.assertIsInstance(dataset.dataset, self.Dataset)
        self.assertNotIsInstance(dataset.dataset, self.DatasetDict)
        self.assertEqual(dataset.dataset['answer'], ['X', 'Y'])
        with self.assertRaises(KeyError):
            dataset.dataset['validation']

        cases, _, stdout = self._run_analyzer(dataset_cfg, ['Y', 'X'])

        self.assertEqual([case['reference'] for case in cases], ['X', 'Y'])
        self.assertIn('split validation not found in the dataset', stdout)

    def test_dataset_postprocessor_is_applied_to_the_real_dataset(self):
        """``dataset.map`` runs against a real ``datasets.Dataset``.

        The unit test above can only use a fake ``map``; here the
        postprocessor has to survive the real ``datasets`` machinery and
        the processed reference is the one that ends up in the output.
        """
        dataset_cfg = self._cmmlu_dataset_cfg({
            'ds_column': 'A',
            'dataset_postprocessor': {
                'type': 'general'
            },
        })
        cases, _, _ = self._run_analyzer(dataset_cfg, ['B', 'C', 'A'])

        self.assertEqual([case['reference'] for case in cases], [
            'alpha comes first',
            'alpha comes first',
            'alpha comes first',
        ])


if __name__ == '__main__':
    unittest.main()
