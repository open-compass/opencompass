"""Numeric answers in the QA evaluators built on general_postprocess."""

import unittest

from opencompass.datasets import NQEvaluator, SQuAD20Evaluator


def _squad_correct(prediction, answers):
    return SQuAD20Evaluator().score([prediction], [answers])['score'] == 100


def _nq_correct(prediction, answers):
    result = NQEvaluator().score([prediction], [answers])
    return result['details'][0]['correct']


class TestSQuAD20NumericAnswers(unittest.TestCase):

    def test_a_different_number_is_wrong(self):
        # Cut at the decimal point or thousands separator, both sides used to
        # read '3' or '5', so these counted as correct.
        cases = [
            ('3.07', ['3.62']),
            ('5,984', ['5,792']),
            ('1,435 mm', ['1,600 mm']),
            ('0.2', ['0.52']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertFalse(_squad_correct(prediction, answers))

    def test_the_same_digits_with_another_point_or_sign_are_wrong(self):
        cases = [
            ('362', ['3.62']),
            ('36.2', ['3.62']),
            ('-3.62', ['3.62']),
            ('3.62', ['-3.62']),
            ('11.7 \u00b0C', ['\u221211.7 \u00b0C']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertFalse(_squad_correct(prediction, answers))

    def test_the_same_number_is_right(self):
        cases = [
            ('3.62', ['3.62']),
            ('The answer is 3.62.', ['3.62']),
            ('30,000', ['30,000']),
            ('30000', ['30,000']),
            ('1600 mm', ['1,600 mm']),
            ('Paris, France.', ['Paris']),
            ('-11.7 \u00b0C', ['\u221211.7 \u00b0C']),
            ('The answer is -40%.', ['-40%']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertTrue(_squad_correct(prediction, answers))


class TestNQNumericAnswers(unittest.TestCase):

    def test_a_different_number_is_wrong(self):
        # Cut at its thousands separator, '1,000' used to read '1', which
        # every prediction containing the digit 1 contains.
        cases = [
            ('15', ['1,000']),
            ('The answer is 2010.', ['1,000']),
            ('3.9 million', ['3.5 million']),
            ('The answer is 362.', ['3.62']),
            ('36.2', ['3.62']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertFalse(_nq_correct(prediction, answers))

    def test_the_same_number_is_right(self):
        cases = [
            ('1,000', ['1,000']),
            ('about 1000 people', ['1,000']),
            ('The answer is 3.5 million.', ['3.5 million']),
        ]
        for prediction, answers in cases:
            with self.subTest(prediction=prediction, answers=answers):
                self.assertTrue(_nq_correct(prediction, answers))


if __name__ == '__main__':
    unittest.main()
