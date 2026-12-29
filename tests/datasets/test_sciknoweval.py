import unittest

from opencompass.datasets.SciKnowEval import SciKnowEvalEvaluator


class TestSciKnowEvalEvaluator(unittest.TestCase):

    def test_unmatched_predictions_count_as_incorrect(self):
        predictions = ['', 'I cannot decide.', 'The answer is B.', 'C']
        references = ['A', 'B', 'B', 'A']
        test_set = {
            'prompt_mode': ['zero-shot'] * 4,
            'choices': [{
                'label': ['A', 'B', 'C']
            }] * 4,
            'answerKey': references,
        }

        result = SciKnowEvalEvaluator().score(predictions, references,
                                              test_set)

        self.assertEqual(result['accuracy'], 25.0)
        self.assertEqual([row['pred'] for row in result['details']],
                         ['', '', 'B', 'C'])
        self.assertEqual([row['correct'] for row in result['details']],
                         [False, False, True, False])
