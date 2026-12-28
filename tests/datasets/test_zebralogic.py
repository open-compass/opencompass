import json
import unittest

from opencompass.datasets.zebralogic import (ZebraLogicGridEvaluator,
                                             ZebraLogicMCEvaluator)


class TestZebraLogicGridEvaluator(unittest.TestCase):

    reference = {
        'header': ['House', 'Name', 'Drink'],
        'rows': [['1', 'Ada', 'Tea'], ['2', 'Ben', 'Milk']],
    }
    header = '| House | Name | Drink |\n| --- | --- | --- |\n'

    def check_grid(self, prediction, fraction):
        result = ZebraLogicGridEvaluator().score([prediction],
                                                 [self.reference])
        self.assertEqual(result['cell_accuracy'], fraction * 100)
        self.assertEqual(result['score'], result['cell_accuracy'])
        self.assertEqual(result['perfect_accuracy'],
                         100 if fraction == 1 else 0)
        self.assertEqual(result['details'][0]['cell_accuracy'], fraction)
        self.assertEqual(result['details'][0]['correct'], fraction == 1)

    def test_only_attributes_earn_credit(self):
        self.check_grid(self.header + '|1|Ben|Milk|\n|2|Ada|Tea|', 0)
        self.check_grid(self.header + '|1|Ada|Milk|\n|2|Ben|Tea|', 0.5)
        self.check_grid('|1|Ada|Tea|\n|2|Ben|', 0.75)

    def test_house_identifies_the_row(self):
        self.check_grid(self.header + '|1|Ada|Tea|\n|2|Ben|Milk|', 1)
        self.check_grid('|2|BEN|Milk|\n|1| Ada |tea|', 1)
        self.check_grid('|2|Ada|Tea|\n|1|Ben|Milk|', 0)
        self.check_grid('|3|Ada|Tea|\n|2|Ben|Milk|', 0.5)
        self.check_grid('| |Ada|Tea|\n|2|Ben|Milk|', 0.5)
        self.check_grid('|1|Ada|Tea|\n|1|Ben|Milk|', 0)
        self.check_grid('|Ada|Tea|\n|Ben|Milk|', 0)

    def test_inventory_is_not_a_solution(self):
        self.check_grid('Ada, Ben; Tea, Milk', 0)
        self.check_grid('Houses 1 and 2; Ada, Ben; Tea, Milk', 0)
        self.check_grid(self.header + '|1|Ada|Tea|\nBen, Milk', 0)
        self.check_grid('|1|Ada|Tea|\n|2|Ben|Milk|\n|2|Ada|Tea|', 0)
        self.check_grid('', 0)

    def test_no_attributes_is_not_perfect(self):
        ref = {'header': ['House'], 'rows': [['1'], ['2']]}
        result = ZebraLogicGridEvaluator().score(['|1|\n|2|'], [ref])
        self.assertEqual(result['score'], 0)
        self.assertEqual(result['perfect_accuracy'], 0)
        self.assertFalse(result['details'][0]['correct'])

    def test_pool_attributes_across_different_sizes(self):
        larger = {
            'header': ['House', 'Name', 'Drink', 'Color'],
            'rows': [['1', 'Ada', 'Tea', 'Red'], ['2', 'Ben', 'Milk', 'Blue']],
        }
        result = ZebraLogicGridEvaluator().score([
            '|1|Ada|Tea|\n|2|Ben|Milk|', '|1|Ben|Milk|Blue|\n|2|Ada|Tea|Red|'
        ], [self.reference, json.dumps(larger)])
        self.assertEqual(result['score'], 40)
        self.assertEqual(result['cell_accuracy'], 40)
        self.assertEqual(result['perfect_accuracy'], 50)
        self.assertEqual([d['cell_accuracy'] for d in result['details']],
                         [1, 0])

    def test_multiple_choice(self):
        result = ZebraLogicMCEvaluator().score(['The answer is: A', '(C)'],
                                               ['A', 'B'])
        self.assertEqual(result['score'], 50)
