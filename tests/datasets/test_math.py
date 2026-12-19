import unittest

from opencompass.datasets.math import (MATHEvaluator, math_postprocess,
                                       normalize_final_answer)

# (version, prediction, gold, expected)
EQUIVALENCE_CASES = [
    # answers that differ must not be scored as equal
    ('v1', 'x<3', 'x \\le 3', False),
    ('v2', 'x<3', 'x \\le 3', False),
    ('v1', 'x<=3', '3', False),
    ('v2', 'x<=3', '3', False),
    ('v1', 'x>=3', '3', False),
    ('v1', 'x!=3', '3', False),
    ('v1', '12', '1,2', False),
    ('v2', '23', '2\\cdot 3', False),
    ('v2', '5, 9', '5 \\cdot 9', False),
    ('v2', '34', '3 and 4', False),
    ('v2', '3\\mathbf{and}4', '34', False),
    ('v1', '3{,}4', '34', False),
    ('v1', '1,234,5678', '12345678', False),
    ('v1', '$100 and 200$', '100200', False),
    ('v2', '$100 and 200$', '100200', False),
    ('v1', '$100 \\text{ and } 200$', '100200', False),
    ('v2', '$100 \\text{ and } 200$', '100200', False),
    # a list is marked with ";", so it never matches the plain number
    ('v1', '$100 and 200$', '100,200', False),
    ('v2', '$100 and 200$', '100,200', False),
    ('v1', '100 and 200', '100200', False),
    # a 3-digit grouping folds inside the expression (a new match over main,
    # which keeps the comma in `(123, 456)` and returns False)
    ('v1', '12,345', '12345', True),
    ('v2', '12,345', '12345', True),
    ('v1', '123,456', '123456', True),
    ('v1', '1,234,567', '1234567', True),
    ('v1', '1,600', '1600', True),
    ('v1', '\\boxed{1,600}', '1600', True),
    ('v1', '100,200', '100200', True),
    ('v2', '100,200', '100200', True),
    ('v1', '(123, 456)', '(123456)', True),
    # same answer written differently must still match
    ('v1', '$100 and 200$', '$100 \\text{ and } 200$', True),
    ('v2', '$100 and 200$', '$100 \\text{ and } 200$', True),
    ('v1', '$100 and 200$', '100 and 200', True),
    ('v2', '$100 and 200$', '100 and 200', True),
    ('v1', '3{,}4', '3,4', True),
    ('v2', '3{,}4', '3,4', True),
    ('v1', 'x=3', '3', True),
    ('v2', 'x=3', '3', True),
    ('v1', 'x \\le 3', 'x<=3', True),
    ('v1', 'x \\leq 3', 'x<=3', True),
    ('v1', 'x \\le 3', 'x \\leq 3', True),
    ('v1', '1{,}000', '1000', True),
    ('v1', '(1{,}000)', '(1000)', True),
    ('v1', '1{,}000.5', '1000.5', True),
    ('v1', '1{,}000,000', '1000000', True),
    ('v2', '1{,}000,000', '1000000', True),
    ('v1', '1{,}000,000', '1000,000', True),
    ('v1', '1{,}000 and 2{,}000', '1000,2000', True),
    ('v2', '1{,}000 and 2{,}000', '1000,2000', True),
    ('v1', '1{,}000 and 2{,}000', '1000 and 2000', True),
    ('v1', '100,000', '100000', True),
    ('v1', '1,000,000', '1000000', True),
    ('v1', '-1,000', '-1000', True),
    ('v1', '1,000.5', '1000.5', True),
    ('v1', '0.5', '\\frac{1}{2}', True),
    ('v2', '2\\cdot 3', '2*3', True),
    ('v2', '3 and 4', '3,4', True),
    ('v1', '3 and 4', '3,4', True),
    ('v2', '\\frac{1}{2}', '\\dfrac{1}{2}', True),
]

IDEMPOTENCE_CASES = [
    '$1,000$',
    '\\boxed{1,600}',
    '$100 and 200$',
    '$100 \\text{ and } 200$',
    '100,200',
    '1000,2000',
    '1{,}000,000',
    '1{,}000 and 2{,}000',
    '1,234,5678',
    '1,000,000',
    '(123, 456)',
    '1,2',
    'x \\le 3',
    '3 and 4',
    '0.5',
]


class TestMATHEvaluatorEquivalence(unittest.TestCase):

    def test_is_equiv(self):
        evaluators = {
            'v1': MATHEvaluator(version='v1'),
            'v2': MATHEvaluator(version='v2'),
        }
        for version, pred, gold, expected in EQUIVALENCE_CASES:
            with self.subTest(version=version, pred=pred, gold=gold):
                self.assertIs(expected,
                              evaluators[version].is_equiv(pred, gold))

    def test_thousands_separators_fold_into_the_number(self):
        # A 3-digit grouping is always a thousands separator, also after the
        # LaTeX wrapping is removed, and it matches main for these answers.
        cases = [
            ('\\boxed{1,600}', '1600'),
            ('12,345', '12345'),
            ('123,456', '123456'),
            ('1,234,567', '1234567'),
            ('1{,}000,000', '1000000'),
            ('100,200', '100200'),
        ]
        for answer, expected in cases:
            with self.subTest(answer=answer):
                self.assertEqual(normalize_final_answer(answer), expected)

    def test_and_separates_list_items(self):
        # "and" becomes the explicit list marker ";", so a list is not the
        # number formed by its items.
        self.assertEqual(normalize_final_answer('$100 and 200$'), '100;200')
        self.assertEqual(normalize_final_answer('$100 \\text{ and } 200$'),
                         '100;200')
        self.assertEqual(normalize_final_answer('100 and 200'), '100;200')

    def test_list_only_matches_a_list(self):
        evaluator = MATHEvaluator(version='v1')
        self.assertTrue(evaluator.is_equiv('$100 and 200$', '100 and 200'))
        self.assertFalse(evaluator.is_equiv('$100 and 200$', '100200'))
        self.assertFalse(evaluator.is_equiv('$100 and 200$', '100,200'))

    def test_normalization_is_idempotent(self):
        for answer in IDEMPOTENCE_CASES:
            with self.subTest(answer=answer):
                once = normalize_final_answer(answer)
                self.assertEqual(once, normalize_final_answer(once))

    def test_postprocessed_and_list_is_not_the_number(self):
        pred = math_postprocess(
            'Final Answer: The final answer is $100 and 200$.')
        self.assertEqual(pred, '100;200')
        for version in ('v1', 'v2'):
            with self.subTest(version=version):
                evaluator = MATHEvaluator(version=version)
                self.assertFalse(evaluator.is_equiv(pred, '100200'))
                self.assertFalse(evaluator.is_equiv(pred, '100,200'))
                self.assertTrue(evaluator.is_equiv(pred, '100 and 200'))

    def test_comparison_in_postprocessed_answer_is_not_an_assignment(self):
        pred = math_postprocess('Final Answer: The final answer is $x\\le3$.')
        self.assertEqual(pred, 'x<=3')
        for version in ('v1', 'v2'):
            with self.subTest(version=version):
                self.assertFalse(
                    MATHEvaluator(version=version).is_equiv(pred, '3'))


if __name__ == '__main__':
    unittest.main()
