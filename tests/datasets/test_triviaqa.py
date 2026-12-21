"""Answer matching of TriviaQAEvaluator."""

import unittest

from opencompass.datasets import TriviaQAEvaluator


def _correct(prediction, answers):
    result = TriviaQAEvaluator().score([prediction], [answers])
    return result['details'][0]['correct']


class TestTriviaQAEvaluator(unittest.TestCase):

    def test_gold_answers_are_not_cut_at_a_period_or_comma(self):
        # Cut at their first period or comma, these gold answers became 'r',
        # 'u', 'st', '7' and '', which matched these predictions.
        cases = [
            ('The answer is Louis La Moore.', ['R. E. M.']),
            ('The answer is Peru.', ['U.S.A.']),
            ('The answer is Boston.', ['St. Louis']),
            ('The answer is 17.', ['7,417 square miles']),
            ('The answer is Nevermind.', ['...And Justice for All']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertFalse(_correct(prediction, answers))

    def test_answers_sharing_a_first_fragment_are_told_apart(self):
        cases = [
            ('The answer is J. K. Rowling.', ['J. R. R. Tolkien']),
            ('The answer is the U.K.', ['U.S.A.']),
            ('The answer is St. Paul.', ['St. Louis']),
            ('The answer is 3.', ['3.14']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertFalse(_correct(prediction, answers))

    def test_answers_with_periods_and_commas_still_match(self):
        cases = [
            ('The answer is St. Louis.', ['St. Louis']),
            ('The answer is R.E.M.', ['R. E. M.']),
            ('The answer is J.R.R. Tolkien.', ['J. R. R. Tolkien']),
            ('The answer is Washington, D.C.', ['Washington, D.C.']),
            ('The answer is 3.14.', ['3.14']),
            ('The answer is 7,417 square miles.', ['7,417 square miles']),
            ('The answer is A. A. Milne.', ['A.A. Milne']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertTrue(_correct(prediction, answers))

    def test_answer_has_to_be_whole_words(self):
        # Found inside another word, the gold answer is not the answer.
        cases = [
            ('The answer is Tennessee.', ['Ten']),
            ('The answer is Barcelona.', ['Bar']),
            ('The answer is Yorkshire.', ['York']),
            ('The answer is 1917.', ['17']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertFalse(_correct(prediction, answers))
        # Found as whole words in a longer answer, it still counts.
        cases = [
            ('The answer is ten.', ['Ten']),
            ('The answer is FC Barcelona.', ['Barcelona']),
            ('The answer is New York City.', ['New York']),
            ('The answer is Ten Downing Street.', ['Ten']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertTrue(_correct(prediction, answers))

    def test_answer_has_to_start_in_the_first_clause(self):
        self.assertTrue(
            _correct('The answer is Paris, the capital of France.',
                     ['Paris']))
        self.assertFalse(_correct('The answer is London, not Paris.',
                                  ['Paris']))

    def test_score_and_details(self):
        result = TriviaQAEvaluator().score(
            ['The answer is R.E.M.', 'The answer is Louis La Moore.'],
            [['R. E. M.', 'REM'], ['R. E. M.', 'REM']])
        self.assertEqual(result['score'], 50.0)
        self.assertEqual(result['details'][0], {
            'pred': 'rem',
            'answer': ['rem', 'rem'],
            'correct': True
        })
        self.assertFalse(result['details'][1]['correct'])


if __name__ == '__main__':
    unittest.main()
