import unittest

from opencompass.datasets.livecodebench.pass_k_utils import (
    compute_metrics_from_results, extract_instance_results)


class TestLiveCodeBenchPassK(unittest.TestCase):

    def test_empty_generation_is_a_failed_attempt(self):
        results = {7: [[], [True, True], [-1]]}
        metrics = compute_metrics_from_results(results, k_list=[1, 2, 3])

        self.assertAlmostEqual(metrics['pass@1'], 100 / 3)
        self.assertAlmostEqual(metrics['details']['pass@2'][7], 200 / 3)
        self.assertEqual(metrics['pass@3'], 100)

    def test_instance_grades_require_at_least_one_test(self):
        results = {7: [[], [True, True], [True, False], [-1], [-2]]}
        self.assertEqual(extract_instance_results(results),
                         [[False, True, False, False, False]])
