import random
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from opencompass.openicl.icl_evaluator.icl_hf_evaluator import \
    HuggingfaceEvaluator


class TestHuggingfaceEvaluator(unittest.TestCase):

    def setUp(self):
        self.original_python_state = random.getstate()
        self.original_numpy_state = np.random.get_state()
        random.seed(12345)
        np.random.seed(12345)
        self.expected_python_state = random.getstate()
        self.expected_numpy_state = np.random.get_state()

    def tearDown(self):
        random.setstate(self.original_python_state)
        np.random.set_state(self.original_numpy_state)

    def assertRandomStatesPreserved(self):
        self.assertEqual(random.getstate(), self.expected_python_state)
        actual_numpy_state = np.random.get_state()
        self.assertEqual(actual_numpy_state[0], self.expected_numpy_state[0])
        np.testing.assert_array_equal(actual_numpy_state[1],
                                      self.expected_numpy_state[1])
        self.assertEqual(actual_numpy_state[2:], self.expected_numpy_state[2:])

    def test_length_mismatch_preserves_random_states(self):
        evaluator = HuggingfaceEvaluator(metric='accuracy')

        result = evaluator.score(['A'], ['A', 'B'])

        self.assertIn('error', result)
        self.assertRandomStatesPreserved()

    def test_metric_error_preserves_random_states(self):
        evaluator = HuggingfaceEvaluator(metric='accuracy')
        metric = MagicMock()
        metric.compute.side_effect = RuntimeError('metric failed')

        with patch(
                'opencompass.openicl.icl_evaluator.'
                'icl_hf_evaluator.evaluate.load',
                return_value=metric):
            with self.assertRaisesRegex(RuntimeError, 'metric failed'):
                evaluator.score(['A'], ['A'])

        self.assertRandomStatesPreserved()

    def test_success_preserves_random_states_and_result(self):
        evaluator = HuggingfaceEvaluator(metric='accuracy')
        metric = MagicMock()
        metric.compute.return_value = {'accuracy': 1.0}

        with patch(
                'opencompass.openicl.icl_evaluator.'
                'icl_hf_evaluator.evaluate.load',
                return_value=metric):
            result = evaluator.score(['A'], ['A'])

        self.assertEqual(result, {'accuracy': 1.0})
        self.assertRandomStatesPreserved()


if __name__ == '__main__':
    unittest.main()
