"""Unit tests for TheoremQA postprocessors."""

import unittest

from opencompass.datasets.TheoremQA.main import TheoremQA_postprocess_v4


class TestTheoremQAPostprocessV4(unittest.TestCase):

    def test_keeps_option_parentheses(self):
        # compare_answer_with_groundtruth looks for '(a)' in the answer
        self.assertEqual(TheoremQA_postprocess_v4('The answer is (a)'), '(a)')
        self.assertEqual(TheoremQA_postprocess_v4('The answer is (b).'),
                         '(b)')

    def test_strips_latex_delimiters(self):
        self.assertEqual(TheoremQA_postprocess_v4('The answer is \\(a\\)'),
                         'a')


if __name__ == '__main__':
    unittest.main()
