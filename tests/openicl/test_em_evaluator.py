import unittest

from opencompass.openicl.icl_evaluator import EMEvaluator


class TestEMEvaluator(unittest.TestCase):

    def test_single_and_multiple_references(self):
        result = EMEvaluator().score(
            ['New York', 'Y', 'NYC'],
            ['The New York', 'New York', ['New York', 'NYC']])

        self.assertAlmostEqual(result['score'], 200 / 3)
        first, partial, alias = result['details']
        self.assertTrue(first['correct'])
        self.assertCountEqual(first['answer'], ['The New York', 'New York'])
        self.assertFalse(partial['correct'])
        self.assertTrue(alias['correct'])
