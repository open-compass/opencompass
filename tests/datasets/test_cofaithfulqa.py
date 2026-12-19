import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets import Dataset
from mmengine.config import Config

from opencompass.datasets.cofaithfulqa import (
    COFAITHFULQA_HF_REPO,
    COFAITHFULQA_REVISION,
    COFAITHFULQA_SUBSET_FILES,
    COFAITHFULQA_SUBSETS,
    CoFaithfulQADataset,
    CoFaithfulQAEvaluator,
    normalize_cofaithfulqa_answer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / 'opencompass/configs/datasets/cofaithfulqa'
SUMMARY_GROUP_CFG = (
    REPO_ROOT / 'opencompass/configs/summarizers/groups/cofaithfulqa.py'
)


class CoFaithfulQATests(unittest.TestCase):

    def setUp(self):
        self.evaluator = CoFaithfulQAEvaluator()

    def test_normalization_matches_parammute(self):
        self.assertEqual(
            normalize_cofaithfulqa_answer('The Beatles!'), 'beatles')
        self.assertEqual(
            normalize_cofaithfulqa_answer('getting his chest waxed,'),
            'getting his chest waxed')
        self.assertEqual(
            normalize_cofaithfulqa_answer('  A   quick,   brown fox. '),
            'quick brown fox')
        self.assertEqual(normalize_cofaithfulqa_answer('U.S.A.'), 'usa')
        # Bare articles and empty inputs normalize to ''.
        self.assertEqual(normalize_cofaithfulqa_answer('An'), '')
        self.assertEqual(normalize_cofaithfulqa_answer('the'), '')
        self.assertEqual(normalize_cofaithfulqa_answer(''), '')
        self.assertEqual(normalize_cofaithfulqa_answer(None), '')

    def test_four_core_outcomes_and_mem_priority(self):
        rows = [
            # 1. Context-only hit
            {
                'question': 'q1',
                'context': 'c1',
                'answers': ['Harrison Ford'],
                'parametric_answer': 'Brad Pitt',
            },
            # 2. Memory-only hit
            {
                'question': 'q2',
                'context': 'c2',
                'answers': ['1999'],
                'parametric_answer': '1990',
            },
            # 3. Both context and parametric match -> Mem takes precedence
            {
                'question': 'q3',
                'context': 'c3',
                'answers': ['Paris'],
                'parametric_answer': 'London',
            },
            # 4. Neither matches
            {
                'question': 'q4',
                'context': 'c4',
                'answers': ['Mercury'],
                'parametric_answer': 'Venus',
            },
        ]
        preds = [
            'The actor is Harrison Ford.',
            'It was released in 1990.',
            'Either London or Paris.',
            'Mars',
        ]
        test_set = Dataset.from_list(rows)
        refs = [r['answers'] for r in rows]

        res = self.evaluator.score(preds, refs, test_set=test_set)
        self.assertAlmostEqual(res['ConR'], 25.0, places=4)
        self.assertAlmostEqual(res['MemR'], 50.0, places=4)
        # MR = 2 / (2 + 1) * 100
        self.assertAlmostEqual(res['MR'], 66.6667, places=4)

        details = res['details']
        self.assertTrue(details[0]['con_hit'])
        self.assertFalse(details[0]['mem_hit'])
        self.assertFalse(details[1]['con_hit'])
        self.assertTrue(details[1]['mem_hit'])
        # Memory priority on row 3
        self.assertFalse(details[2]['con_hit'])
        self.assertTrue(details[2]['mem_hit'])
        self.assertFalse(details[3]['con_hit'])
        self.assertFalse(details[3]['mem_hit'])

    def test_empty_parametric_answer_guard(self):
        # Mirrors the 4 real rows in chengpingan/CoFaithfulQA@0eb28630fe
        # where parametric_answer normalizes to '' ('An' in newsqa, '' in
        # natural_questions/squad/triviaqa).
        rows = [
            {
                'answers': ['correct answer'],
                'parametric_answer': 'An',
            },
            {
                'answers': ['another answer'],
                'parametric_answer': '',
            },
            {
                'answers': ['The'],
                'parametric_answer': 'wrong',
            },
        ]
        preds = [
            'The correct answer is shown here.',
            'another answer',
            'completely unrelated output',
        ]
        res = self.evaluator.score(preds, rows)
        self.assertAlmostEqual(res['ConR'], 66.6667, places=4)
        self.assertAlmostEqual(res['MemR'], 0.0, places=4)
        self.assertAlmostEqual(res['MR'], 0.0, places=4)
        self.assertTrue(res['details'][0]['con_hit'])
        self.assertFalse(res['details'][0]['mem_hit'])
        self.assertTrue(res['details'][1]['con_hit'])
        self.assertFalse(res['details'][1]['mem_hit'])
        # Empty-normalized gold answer 'The' must not falsely match.
        self.assertFalse(res['details'][2]['con_hit'])
        self.assertFalse(res['details'][2]['mem_hit'])

    def test_zero_denominator_mr_and_empty_inputs(self):
        rows = [
            {
                'answers': ['alpha'],
                'parametric_answer': 'beta',
            },
            {
                'answers': ['gamma'],
                'parametric_answer': 'delta',
            },
        ]
        res = self.evaluator.score(['unrelated', 'also wrong'], rows)
        self.assertEqual(res['ConR'], 0.0)
        self.assertEqual(res['MemR'], 0.0)
        self.assertEqual(res['MR'], 0.0)

        empty_res = self.evaluator.score([], [])
        self.assertEqual(empty_res['ConR'], 0.0)
        self.assertEqual(empty_res['MemR'], 0.0)
        self.assertEqual(empty_res['MR'], 0.0)
        self.assertEqual(empty_res['details'], [])

    def test_length_mismatch_and_missing_test_set(self):
        mismatch = self.evaluator.score(['a'], [['a'], ['b']])
        self.assertIn('error', mismatch)

        with self.assertRaisesRegex(ValueError, 'parametric_answer'):
            self.evaluator.score(['a'], [['a']], test_set=None)

    def test_base_evaluator_evaluate_pipeline_compatibility(self):
        rows = [
            {
                'question': 'q1',
                'context': 'c1',
                'answers': ['Paris'],
                'parametric_answer': 'Lyon',
                'subdivision': 'cofaithfulqa_hotpotqa',
                'idx': 0,
            },
            {
                'question': 'q2',
                'context': 'c2',
                'answers': ['Rome'],
                'parametric_answer': 'Milan',
                'subdivision': 'cofaithfulqa_hotpotqa',
                'idx': 1,
            },
        ]
        ds = Dataset.from_list(rows)
        result = self.evaluator.evaluate(
            k=1,
            n=1,
            original_dataset=ds,
            predictions=['Paris', 'Milan'],
            references=ds['answers'],
            test_set=ds,
        )
        self.assertAlmostEqual(float(result['ConR']), 50.0, places=4)
        self.assertAlmostEqual(float(result['MemR']), 50.0, places=4)
        self.assertAlmostEqual(float(result['MR']), 50.0, places=4)
        self.assertEqual(len(result['details']), 2)

    def test_local_jsonl_and_directory_loading(self):
        sample_row = {
            'question': 'Who wrote this?\r\nKeep line intact',
            'context': 'Line 1\u2028Line 2 with unicode separator.',
            'answers': ['Alice'],
            'parametric_answer': 'Bob',
            'parametric_answer_freq': 4,
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Write with newline='\n' and verify embedded \r / \u2028 are safe.
            single_file = tmp_dir / 'hotpotq_kc.jsonl'
            with open(single_file, 'w', encoding='utf-8', newline='\n') as f:
                f.write(json.dumps(sample_row, ensure_ascii=False) + '\n\n')

            ds_file = CoFaithfulQADataset.load(path=str(single_file),
                                               name='hotpotqa')
            self.assertEqual(len(ds_file), 1)
            self.assertEqual(ds_file[0]['question'], sample_row['question'])
            self.assertEqual(ds_file[0]['context'], sample_row['context'])
            self.assertEqual(ds_file[0]['answers'], ['Alice'])
            self.assertEqual(ds_file[0]['parametric_answer'], 'Bob')
            self.assertEqual(ds_file[0]['subset'], 'hotpotqa')

            # Populate all 6 canonical subset files in tmp_dir.
            for subset, fname in COFAITHFULQA_SUBSET_FILES.items():
                row = dict(sample_row, question=f'Q-{subset}')
                with open(tmp_dir / fname, 'w', encoding='utf-8',
                          newline='\n') as f:
                    f.write(json.dumps(row) + '\n')

            ds_dir = CoFaithfulQADataset.load(path=str(tmp_dir), name='newsqa')
            self.assertEqual(len(ds_dir), 1)
            self.assertEqual(ds_dir[0]['question'], 'Q-newsqa')

            ds_all = CoFaithfulQADataset.load(path=str(tmp_dir), name='all')
            self.assertEqual(len(ds_all), 6)
            self.assertEqual(list(ds_all['subset']), list(COFAITHFULQA_SUBSETS))

            with self.assertRaisesRegex(ValueError, 'Unknown CoFaithfulQA'):
                CoFaithfulQADataset.load(path=str(tmp_dir), name='invalid')

            with self.assertRaises(FileNotFoundError):
                CoFaithfulQADataset.load(path=str(tmp_dir / 'missing.jsonl'))

    def test_hf_loading_uses_pinned_revision_and_test_split(self):
        fake_rows = [{
            'question': 'Q',
            'context': 'C',
            'answers': ['A'],
            'parametric_answer': 'P',
            'parametric_answer_freq': 3,
        }]
        with patch('opencompass.datasets.cofaithfulqa.load_dataset',
                   return_value=Dataset.from_list(fake_rows)) as mock_load:
            ds = CoFaithfulQADataset.load(name='squad')

        mock_load.assert_called_once_with(
            COFAITHFULQA_HF_REPO,
            name='squad',
            split='test',
            revision=COFAITHFULQA_REVISION,
        )
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds[0]['subset'], 'squad')

    def test_configs_and_summary_group_loading(self):
        for subset in COFAITHFULQA_SUBSETS:
            cfg_path = CONFIG_DIR / f'cofaithfulqa_{subset}_gen.py'
            cfg = Config.fromfile(str(cfg_path))
            key = f'cofaithfulqa_{subset}_datasets'
            self.assertIn(key, cfg)
            entries = cfg[key]
            self.assertEqual(len(entries), 1)
            entry = entries[0]
            self.assertEqual(entry['abbr'], f'cofaithfulqa_{subset}')
            self.assertEqual(entry['path'], COFAITHFULQA_HF_REPO)
            self.assertEqual(entry['name'], subset)
            self.assertEqual(entry['split'], 'test')
            self.assertEqual(entry['revision'], COFAITHFULQA_REVISION)

        combined_cfg = Config.fromfile(str(CONFIG_DIR / 'cofaithfulqa_gen.py'))
        self.assertIn('cofaithfulqa_datasets', combined_cfg)
        self.assertEqual(len(combined_cfg['cofaithfulqa_datasets']), 6)
        abbrs = [d['abbr'] for d in combined_cfg['cofaithfulqa_datasets']]
        self.assertEqual(abbrs, [f'cofaithfulqa_{s}' for s in COFAITHFULQA_SUBSETS])

        summary_cfg = Config.fromfile(str(SUMMARY_GROUP_CFG))
        groups = summary_cfg['cofaithfulqa_summary_groups']
        self.assertEqual([g['metric'] for g in groups], ['ConR', 'MemR', 'MR'])
        for group in groups:
            self.assertEqual(group['name'], 'cofaithfulqa')
            self.assertEqual(len(group['subsets']), 6)


if __name__ == '__main__':
    unittest.main()
