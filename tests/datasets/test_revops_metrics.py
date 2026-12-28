"""Unit tests for the RevOps metrics evaluator and its config.

The items below are made up for this file and their answers were worked out by
hand in the comments. They are not part of the dataset.
"""

import json
import os
import tempfile
import unittest

from datasets import Dataset
from mmengine.config import Config

from opencompass.datasets import RevOpsMetricsDataset, RevOpsMetricsEvaluator
from opencompass.datasets.revops_metrics import (check_item,
                                                 extract_final_answer)
from opencompass.registry import ICL_PROMPT_TEMPLATES
from opencompass.utils.datasets_info import DATASETS_MAPPING

CONFIG = os.path.join(
    os.path.dirname(__file__), '..', '..', 'opencompass', 'configs',
    'datasets', 'revops_metrics', 'revops_metrics_gen.py')

ITEMS = [
    # 130,000 / (100,000 + 50,000) = 86.67%.
    # Counting the new account: 170,000 / 150,000 = 113.33%.
    dict(id='a', metric='nrr', difficulty='easy', unit='percent',
         question='Retention with {braces} and 50% signs?', answer='86.7',
         traps=[dict(rule_ignored='count_new', answer='113.3')]),
    # 300,000 / (500,000 - 180,000) = 0.9375.
    # With the won deals as pipeline: 480,000 / 320,000 = 1.50.
    # With the full target: 300,000 / 500,000 = 0.60.
    dict(id='b', metric='pipeline_coverage', difficulty='hard', unit='ratio',
         question='Coverage?', answer='0.94',
         traps=[dict(rule_ignored='count_won', answer='1.50'),
                dict(rule_ignored='full_target', answer='0.60')]),
    # 1,200,000 + 90,000 - 55,500 = 1,234,500. Without churn: 1,290,000.
    dict(id='c', metric='arr_bridge', difficulty='easy', unit='money',
         question='Ending ARR?', answer='1234500',
         traps=[dict(rule_ignored='leave_out_churn', answer='1290000')]),
]



def close_item(unit, answer, trap):
    """An item whose wrong value lies near the answer."""
    return dict(id=f'close-{unit}', metric='nrr', difficulty='easy',
                unit=unit, question='?', answer=answer,
                traps=[dict(rule_ignored='close_rule', answer=trap)])


def final(answer):
    return f'Some working: 1 + 1 = 2.\nFinal answer: {answer}'


class TestExtractFinalAnswer(unittest.TestCase):

    def check(self, unit, expected, texts):
        for text in texts:
            with self.subTest(text=text):
                value = extract_final_answer(text, unit)
                self.assertEqual(None if value is None else float(value),
                                 expected)

    def test_percent_formats(self):
        self.check('percent', 12.5, [
            final('12.5'), final('12.5%'), final('12.50 %'),
            final('12.5 percent.'), final('**12.5%**'), final(r'12.5\%'),
            final('$12.5\\%$'), final(r'$\boxed{12.5\%}$'), final('NRR = 12.5%'),
            final('≈ 12.5%'), final('`12.5`'), '**Final answer:** 12.5%',
            '**Final answer**: 12.5%', 'The final answer is 12.5%.',
            'FINAL ANSWER: 12.5', '### Final answer\n\n12.5%',
            'Final answer:\n\\[\n\\boxed{12.5}\n\\]',
            'Final answer：12.5',
            final('12.5') + '\n\nI hope this helps.',
            final('12.5') + '\n\nNote: A05 is left out in Q3.',
            final('12.5') + '\nThe final answer above is rounded.',
            final('12.5% (rounded)'), 'Final answer = 12.5%',
            'Final answer 12.5', '**Final answer** is 12.5%',
        ])
        self.check('percent', -12.5, [final('-12.5%'), final('−12.5%')])
        self.check('percent', 1012.5, [final('1,012.5%')])

    def test_money_formats(self):
        self.check('money', 1234500, [
            final('1234500'), final('1,234,500'), final('$1,234,500'),
            final('$1,234,500.00'), final('1,234,500 USD'),
            final('USD 1,234,500'), final('US$1,234,500.'),
            final(r'\boxed{1{,}234{,}500}'), final(r'\$1,234,500'),
        ])

    def test_ratio_formats(self):
        self.check('ratio', 0.94, [final('0.94'), final('0.94x'),
                                   final('0.94 times'),
                                   final('0.94×')])

    def test_no_single_number(self):
        for unit in ('percent', 'money', 'ratio'):
            self.check(unit, None, [
                '', '   ', None, 12.5, ['Final answer: 12.5'], 'Final answer:',
                'Final answer: unknown',
                'I cannot calculate this from the table.',
                # The number is only in the working.
                'The ratio is 12.5.', '12.5', 'Result = \\boxed{12.5}',
                '12.5\nFinal answer: see above',
                # Several numbers.
                final('12.5 or 13.5'), final('12.5, 13.5'), final('12.5-13.5'),
                final('100 / 800 = 12.5'), final('12.5') + '\nOr 13.5.',
                final('12.5') + '\nThis is the figure for 2025.',
                'Final answer: 13.5\nFinal answer: 12.5',
                'Final answer: 12.5\nFinal answer: not sure',
                # Broken or shortened numbers.
                final('1,23'), final('12,5'), final('1.2M'), final('12.5k'),
                final('1.2.5'), final('nan'), final('inf'), final('1e3'),
                final('not 12.5'), final('١٢'),
            ])

    def test_unit_of_another_kind(self):
        self.check('money', None, [final('12.5%'), final('12.5x')])
        self.check('ratio', None, [final('94%'), final('USD 0.94')])
        self.check('percent', None, [final('12.5 USD'), final('12.5x')])

    def test_reasoning_is_not_read(self):
        self.check('percent', 12.5, [
            '<think>Final answer: 99</think>Final answer: 12.5',
            'Final answer: 99</think>\nFinal answer: 12.5',
            'Final answer: <number>\nFinal answer: 12.5',
        ])
        self.check('percent', None, [
            '<think>Final answer: 12.5', '<think>Final answer: 12.5</think>'])


class TestRevOpsMetricsEvaluator(unittest.TestCase):

    def score(self, predictions, items=ITEMS):
        return RevOpsMetricsEvaluator().score(
            predictions, [item['answer'] for item in items],
            Dataset.from_list(items))

    def one(self, item, answer):
        return self.score([final(answer)], [item])['accuracy']

    def test_right_answers(self):
        result = self.score([final('86.7%'), final('0.94'),
                             final('$1,234,500')])
        self.assertEqual(result['accuracy'], 100)
        self.assertEqual(result['trap_rate'], 0)
        self.assertEqual(result['no_answer_rate'], 0)

    def test_trap_answers_score_zero(self):
        for item in ITEMS:
            for trap in item['traps']:
                with self.subTest(item=item['id'], trap=trap):
                    result = self.score([final(trap['answer'])], [item])
                    self.assertEqual(result['accuracy'], 0)
                    self.assertEqual(result['trap_rate'], 100)
                    self.assertEqual(result['details'][0]['rule_ignored'],
                                     trap['rule_ignored'])

    def test_right_answer_is_never_a_trap(self):
        # The bands 86.65-86.75 and 86.75-86.85 meet at 86.75.
        item = close_item('percent', '86.7', '86.8')
        for answer, accuracy, trap_rate, rule in (
            ('86.75', 100, 0, None),
            ('86.8', 0, 100, 'close_rule'),
            ('86.9', 0, 0, None),
        ):
            with self.subTest(answer=answer):
                result = self.score([final(answer)], [item])
                self.assertEqual(result['accuracy'], accuracy)
                self.assertEqual(result['trap_rate'], trap_rate)
                self.assertEqual(result['details'][0]['rule_ignored'], rule)

    def test_tolerance_is_half_the_last_digit(self):
        percent, ratio, money = ITEMS
        for item, good, bad in (
            (percent, ('86.67', '86.65', '86.75'), ('86.6', '86.8', '86.76',
                                                    '87', '0.867')),
            (ratio, ('0.9375', '0.935', '0.945'), ('0.93', '0.95', '0.9', '1')),
            (money, ('1234500.4', '1234499.5'), ('1234501', '1234499',
                                                 '1234.5')),
        ):
            for answer in good:
                with self.subTest(good=answer):
                    self.assertEqual(self.one(item, answer), 100)
            for answer in bad:
                with self.subTest(bad=answer):
                    self.assertEqual(self.one(item, answer), 0)

    def test_groups_and_rates(self):
        result = self.score([final('86.7'), final('1.5'), ''])
        self.assertAlmostEqual(result['accuracy'], 100 / 3)
        self.assertAlmostEqual(result['trap_rate'], 100 / 3)
        self.assertAlmostEqual(result['no_answer_rate'], 100 / 3)
        self.assertEqual(result['accuracy/nrr'], 100)
        self.assertEqual(result['accuracy/pipeline_coverage'], 0)
        self.assertEqual(result['accuracy/arr_bridge'], 0)
        self.assertEqual(result['accuracy/easy'], 50)
        self.assertEqual(result['accuracy/hard'], 0)
        self.assertEqual([d['correct'] for d in result['details']],
                         [True, False, False])

    def test_bad_input(self):
        self.assertIn('error', self.score([final('86.7')]))
        self.assertIn('error', RevOpsMetricsEvaluator().score([], [], []))


class TestCheckItem(unittest.TestCase):

    def test_wrong_value_must_be_more_than_two_tolerances_away(self):
        for unit, answer, too_close, far_enough in (
            ('percent', '86.7', ('86.8', '86.6', '86.7'), ('86.9', '86.5')),
            ('ratio', '0.94', ('0.95', '0.93'), ('0.96', '0.92')),
            ('money', '1000', ('1001', '999'), ('1002', '998')),
        ):
            for trap in too_close:
                with self.subTest(unit=unit, too_close=trap):
                    with self.assertRaisesRegex(ValueError,
                                                f'close-{unit}'):
                        check_item(close_item(unit, answer, trap))
            for trap in far_enough:
                with self.subTest(unit=unit, far_enough=trap):
                    check_item(close_item(unit, answer, trap))

    def test_items_of_this_file_pass(self):
        for item in ITEMS:
            check_item(item)


class TestRevOpsMetricsConfig(unittest.TestCase):

    def setUp(self):
        self.cfg = Config.fromfile(CONFIG)['revops_metrics_datasets'][0]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.write(ITEMS)

    def write(self, items):
        path = os.path.join(self.folder, self.cfg['file_name'])
        with open(path, 'w', encoding='utf-8') as f:
            f.writelines(json.dumps(item) + '\n' for item in items)

    def load(self, n=1):
        return self.cfg['type'](reader_cfg=self.cfg['reader_cfg'],
                                path=self.folder,
                                file_name=self.cfg['file_name'],
                                abbr=self.cfg['abbr'], k=1, n=n)

    def test_loader_checks_each_item(self):
        self.assertIs(self.cfg['type'], RevOpsMetricsDataset)
        self.write(ITEMS + [close_item('percent', '86.7', '86.8')])
        with self.assertRaisesRegex(ValueError, 'close-percent'):
            self.load()
        self.write(ITEMS + [close_item('percent', '86.7', '86.9')])
        self.assertEqual(len(self.load().test), len(ITEMS) + 1)

    def test_path_is_registered(self):
        self.assertIn(self.cfg['path'], DATASETS_MAPPING)

    def test_prompt_holds_the_question_and_no_answer(self):
        template = ICL_PROMPT_TEMPLATES.build(
            self.cfg['infer_cfg']['prompt_template'])
        for row, item in zip(self.load().test, ITEMS):
            prompt = str(template.generate_item(row))
            self.assertIn(item['question'], prompt)
            self.assertIn('Final answer: <number>', prompt)
            for answer in [item['answer']
                           ] + [trap['answer'] for trap in item['traps']]:
                self.assertNotIn(answer, prompt)

    def test_evaluate_two_runs(self):
        data = self.load(n=2).test
        right = [final(item['answer']) for item in ITEMS]
        result = RevOpsMetricsEvaluator().evaluate(
            k=1, n=2, original_dataset=data, predictions=right + [''] * 3,
            references=data['answer'], test_set=data)
        self.assertEqual(result['accuracy (2 runs average)'], 50)
        self.assertEqual(len(result['details']), 3)


if __name__ == '__main__':
    unittest.main()
