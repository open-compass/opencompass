import random
import unittest
from unittest import mock

import numpy as np

from opencompass.openicl.icl_evaluator import icl_hf_evaluator
from opencompass.openicl.icl_evaluator.icl_hf_evaluator import AccEvaluator


class _FakeMetric:

    def compute(self, predictions, references):
        # consume randomness like a metric with bootstrap sampling would
        random.random()
        np.random.rand()
        correct = sum(p == r for p, r in zip(predictions, references))
        return {'accuracy': correct / len(predictions)}


class TestHuggingfaceEvaluatorRandomState(unittest.TestCase):

    caller_seed = 12345

    def _seed_caller(self):
        random.seed(self.caller_seed)
        np.random.seed(self.caller_seed)

    def _expected_draws(self):
        random.seed(self.caller_seed)
        np.random.seed(self.caller_seed)
        return random.random(), np.random.rand()

    def _assert_caller_state_restored(self, expected):
        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.rand(), expected[1])

    def test_length_mismatch_restores_random_state(self):
        expected = self._expected_draws()
        self._seed_caller()

        result = AccEvaluator().score(['A', 'B', 'C'], ['A', 'B'])

        self.assertIn('error', result)
        self._assert_caller_state_restored(expected)

    def test_metric_error_restores_random_state(self):
        expected = self._expected_draws()
        self._seed_caller()

        with mock.patch.object(icl_hf_evaluator.evaluate,
                               'load',
                               side_effect=RuntimeError('load failed')):
            with self.assertRaises(RuntimeError):
                AccEvaluator().score(['A'], ['A'])

        self._assert_caller_state_restored(expected)

    def test_success_restores_random_state(self):
        expected = self._expected_draws()
        self._seed_caller()

        with mock.patch.object(icl_hf_evaluator.evaluate,
                               'load',
                               return_value=_FakeMetric()):
            result = AccEvaluator().score(['A', 'B'], ['A', 'C'])

        self.assertEqual(result['accuracy'], 50.0)
        self._assert_caller_state_restored(expected)


if __name__ == '__main__':
    unittest.main()
