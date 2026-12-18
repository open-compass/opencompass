"""Unit tests for MATH answer postprocessors."""

import unittest

from opencompass.datasets.math import (MATHEvaluator, math_postprocess,
                                       math_postprocess_v2)


class TestMathPostprocessDecimals(unittest.TestCase):
    """Decimal points must not be treated as sentence boundaries."""

    def test_keeps_decimal_in_final_answer(self):
        cases = {
            'Final Answer: The final answer is $3.5$. I hope it is correct.':
            '3.5',
            'So x=2. Final Answer: The final answer is $0.25$. I hope it is '
            'correct.':
            '0.25',
            'Final Answer: The final answer is $12.75$.':
            '12.75',
        }
        for text, expected in cases.items():
            for fn in (math_postprocess, math_postprocess_v2):
                self.assertEqual(fn(text), expected, msg=(fn.__name__, text))

    def test_keeps_leading_dot_decimal(self):
        cases = {
            'Final Answer: The final answer is $.5$. I hope it is correct.':
            '.5',
            'Final Answer: The final answer is $-.5$. I hope it is correct.':
            '-.5',
            'So x=2. The final answer is $.25$. Done.': '.25',
        }
        for text, expected in cases.items():
            for fn in (math_postprocess, math_postprocess_v2):
                self.assertEqual(fn(text), expected, msg=(fn.__name__, text))

    def test_keeps_decimal_in_fallback(self):
        self.assertEqual(math_postprocess('3.5'), '3.5')
        self.assertEqual(math_postprocess_v2('3.5. Because of this'), '3.5')

    def test_still_splits_sentences(self):
        text = 'Final Answer: The final answer is $7$. I hope it is 1.5 ok.'
        self.assertEqual(math_postprocess(text), '7')

    def test_boxed_still_preferred_in_v2(self):
        self.assertEqual(math_postprocess_v2('so \\boxed{3.5}'), '3.5')

    def test_evaluator_scores_decimal_answer(self):
        pred = math_postprocess(
            'Final Answer: The final answer is $3.5$. I hope it is correct.')
        for version in ('v1', 'v2'):
            result = MATHEvaluator(version=version).score([pred], ['3.5'])
            self.assertEqual(result['accuracy'], 100.0)


if __name__ == '__main__':
    unittest.main()
