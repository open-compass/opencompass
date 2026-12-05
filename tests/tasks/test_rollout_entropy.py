"""Regression tests for rollout entropy aggregation."""

import json
import unittest
from types import SimpleNamespace

from opencompass.tasks.openicl_eval import OpenICLEvalTask


class TestRolloutEntropy(unittest.TestCase):

    @staticmethod
    def _row(num_tokens, sum_neg_logprob=0.0, finish_reason='stop'):
        return {
            'rollout': {
                'num_tokens': num_tokens,
                'sum_neg_logprob': sum_neg_logprob,
                'finish_reason': finish_reason,
            }
        }

    def _aggregate(self, rows, n=1):
        task = SimpleNamespace(dataset_cfg={'n': n})
        result = OpenICLEvalTask._sum_rollout(task, rows, [{}] * len(rows),
                                             {})
        # Missing entropy is JSON null, not NaN or Infinity.
        json.dumps(result, allow_nan=False)
        return result

    def test_all_zero_tokens(self):
        result = self._aggregate([self._row(0)])
        replica = result['0_th rollout results']
        total = result['total rollout results']
        self.assertIsNone(replica['entropy_nats'])
        self.assertIsNone(total['entropy_nats'])
        self.assertEqual(total['successful_samples'], 0)
        self.assertEqual(total['replica_avg_length'], 0.0)
        self.assertEqual(total['finish_reason']['stop'], 1)

    def test_mixed_replicas(self):
        result = self._aggregate([self._row(0), self._row(4, 2.0)], n=2)
        self.assertIsNone(result['0_th rollout results']['entropy_nats'])
        self.assertEqual(result['1_th rollout results']['entropy_nats'], 0.5)
        total = result['total rollout results']
        self.assertEqual(total['entropy_nats'], 0.5)
        self.assertEqual(total['successful_samples'], 1)

    def test_valid_replicas(self):
        result = self._aggregate([self._row(2, 1.0), self._row(4, 3.0)], n=2)
        self.assertAlmostEqual(
            result['total rollout results']['entropy_nats'], 4.0 / 6.0)

    def test_empty_rollout(self):
        result = self._aggregate([])
        self.assertIsNone(result['total rollout results']['entropy_nats'])


if __name__ == '__main__':
    unittest.main()
