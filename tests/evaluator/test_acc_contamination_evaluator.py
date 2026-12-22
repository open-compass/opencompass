import math
import unittest

from opencompass.openicl.icl_evaluator import AccContaminationEvaluator


class TestAccContaminationEvaluator(unittest.TestCase):

    def test_each_contamination_status_is_scored(self):
        predictions = ['A', 'B', 'A', 'B', 'A', 'C']
        references = ['A', 'A', 'A', 'B', 'A', 'B']
        test_set = {
            'is_clean': [
                'clean', 'clean', 'input contamination',
                'input-and-label contamination',
                'input-and-label contamination', 'not labeled'
            ]
        }

        results = AccContaminationEvaluator().score(predictions, references,
                                                    test_set)

        self.assertEqual(
            results, {
                'accuracy - clean': 50.0,
                'accuracy - input contaminated': 100.0,
                'accuracy - input-and-label contaminated': 100.0,
            })

    def test_status_without_sample_is_left_out(self):
        # A dataset can hold no sample of a contamination status: with the
        # published annotations, several MMLU subjects have no contaminated
        # question. Scoring an empty group gives nan, so the group is left
        # out of the results instead.
        predictions = ['A', 'B']
        references = ['A', 'A']
        test_set = {'is_clean': ['clean', 'clean']}

        results = AccContaminationEvaluator().score(predictions, references,
                                                    test_set)

        self.assertEqual(results, {'accuracy - clean': 50.0})
        for value in results.values():
            self.assertFalse(math.isnan(value))


if __name__ == '__main__':
    unittest.main()
