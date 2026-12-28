import unittest

from opencompass.datasets.PMMEval.mlogiqa import PMMEvalMLogiQAEvaluator


class TestPMMEvalMLogiQAEvaluator(unittest.TestCase):

    def _score(self, text, ref=1, lang='en'):
        return PMMEvalMLogiQAEvaluator().score([(text, lang)], [ref])

    def test_strict_answers(self):
        self.assertEqual(self._score("{'answer': 'B'}")['accuracy'], 100)
        self.assertEqual(self._score("{'answer': 'A'}")['accuracy'], 0)

    def test_fuzzy_fallback_reads_the_response(self):
        result = self._score('**B**')
        self.assertEqual(result['accuracy'], 100)
        detail = result['details'][0]
        self.assertEqual(detail['extracted_answer'], 'B')
        self.assertEqual(detail['failed'], 1)
        self.assertEqual(detail['failed_strict'], 0)

    def test_fuzzy_fallback_wrong_option(self):
        self.assertEqual(self._score('**C**')['accuracy'], 0)

    def test_unparseable_response_does_not_abort_evaluation(self):
        result = PMMEvalMLogiQAEvaluator().score([("{'answer': 'B'}", 'en'),
                                                  ('', 'en')], [1, 1])
        self.assertEqual(result['accuracy'], 50)
        self.assertEqual(result['details'][1]['failed_strict'], 1)
        self.assertEqual(result['details'][1]['extracted_answer'], 'no answer')


if __name__ == '__main__':
    unittest.main()
