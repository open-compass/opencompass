import json
import unittest

from opencompass.datasets.mrcr import MRCREvaluator


class TestMRCREvaluator(unittest.TestCase):

    prefix = 'a1b2c3d4'
    answer = f'{prefix}The requested passage.\n'
    reference = json.dumps(dict(prefix=prefix, answer=answer))

    def test_scores_final_answer_after_reasoning(self):
        evaluator = MRCREvaluator()
        for reasoning in ('I found the passage.</think>',
                          '<think>I found the passage.</think>\n\n'):
            with self.subTest(reasoning=reasoning):
                prediction = reasoning + self.answer
                result = evaluator.score([prediction], [self.reference])
                self.assertEqual(result['score'], 100.0)
                self.assertEqual(result['details'][0]['pred'], prediction)

    def test_checks_prefix_on_final_answer(self):
        predictions = [
            f'<think>Copy {self.answer}</think>The requested passage.',
            'I found the passage.</think>wrong123The requested passage.\n',
            f'The reference starts with {self.prefix}.</think>',
        ]
        result = MRCREvaluator().score(predictions,
                                       [self.reference] * len(predictions))
        self.assertEqual(result['score'], 0.0)
        self.assertEqual([entry['score'] for entry in result['details']],
                         [0.0, 0.0, 0.0])

    def test_preserves_plain_answer_format(self):
        answer = f'{self.prefix}The passage quotes </think> verbatim.\n'
        reference = json.dumps(dict(prefix=self.prefix, answer=answer))
        result = MRCREvaluator().score([answer, '\n' + self.answer],
                                       [reference, self.reference])
        self.assertEqual([entry['score'] for entry in result['details']],
                         [1.0, 0.0])
