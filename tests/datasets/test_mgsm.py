"""Unit tests for the MGSM postprocessor and evaluator."""

import unittest

from opencompass.datasets.mgsm import MGSM_Evaluator, mgsm_postprocess


class TestMGSMPostprocess(unittest.TestCase):

    def test_takes_last_number_after_prefix(self):
        text = '2,000 + 125 = 2,125\nAnswer: 2,125'
        self.assertEqual(mgsm_postprocess(text, 'en'), '2125')

    def test_missing_prefix_returns_empty(self):
        self.assertEqual(mgsm_postprocess('The total is 18.', 'en'), '')


class TestMGSMEvaluator(unittest.TestCase):

    def test_score_ignores_commas_and_trailing_zeros(self):
        # Some references in the MGSM data use thousands separators
        # (e.g. '2,125'); trailing decimal zeros are not a different answer.
        # '180' vs '18' checks that zeros are only stripped after a '.'.
        predictions = ['2125', '18.00', '100', '17', '180']
        references = ['2,125', '18', '100', '18', '18']
        result = MGSM_Evaluator().score(predictions, references)
        self.assertEqual(
            [result['details'][str(i)]['correct'] for i in range(5)],
            [True, True, True, False, False])
        self.assertEqual(result['accuracy'], 60.0)

    def test_local_digits_match_ascii_after_postprocessing(self):
        cases = [
            ('bn', 'উত্তর: ১৮', '18'),
            ('te', 'సమాధానం: ౨,౧౨౫.౦౦', '2,125'),
            ('th', 'คำตอบ: ๑๘๐', '180'),
        ]
        for lang, text, reference in cases:
            with self.subTest(lang=lang):
                prediction = mgsm_postprocess(text, lang)
                result = MGSM_Evaluator().score([prediction], [reference])
                self.assertEqual(result['accuracy'], 100.0)
                self.assertEqual(result['details']['0']['predictions'],
                                 prediction)

    def test_local_digits_still_require_exact_values(self):
        result = MGSM_Evaluator().score(['18', '১৮০', '১.৮', '¹⁸'],
                                        ['১৮', '18', '18', '18'])
        details = result['details']
        self.assertEqual([details[str(i)]['correct'] for i in range(4)],
                         [True, False, False, False])

    def test_postprocessed_answer_matches_comma_reference(self):
        prediction = mgsm_postprocess('So she pays $2,125.\nAnswer: 2,125',
                                      'en')
        result = MGSM_Evaluator().score([prediction], ['2,125'])
        self.assertEqual(result['accuracy'], 100.0)


if __name__ == '__main__':
    unittest.main()
