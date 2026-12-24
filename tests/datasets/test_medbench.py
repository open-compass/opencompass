import unittest

from opencompass.datasets.medbench.medbench import MedBenchEvaluator


class TestMedBenchEvaluator(unittest.TestCase):

    def test_single_option_predictions_are_scored(self):
        result = MedBenchEvaluator().score(
            predictions=['答案是A', '答案是B', '答案是C'],
            references=['A', 'B', 'D'],
        )

        self.assertAlmostEqual(result['Accuracy'], 200 / 3)
        self.assertEqual([item['correct'] for item in result['details']],
                         [True, True, False])

    def test_multi_option_reference_is_split_into_letters(self):
        result = MedBenchEvaluator().score(
            predictions=['答案是A和B', '答案是A'],
            references=['AB', 'AB'],
        )

        self.assertAlmostEqual(result['Accuracy'], 50.0)
        self.assertEqual([item['correct'] for item in result['details']],
                         [True, False])

    def test_option_order_does_not_matter(self):
        result = MedBenchEvaluator().score(
            predictions=['答案是B和A'],
            references=['AB'],
        )

        self.assertAlmostEqual(result['Accuracy'], 100.0)

    def test_list_and_missing_references(self):
        result = MedBenchEvaluator().score(
            predictions=['B, A', 'A', '', '', 'N'],
            references=[['A', 'B'], ['A', 'B'], '', [], None],
        )
        self.assertEqual([item['correct'] for item in result['details']],
                         [True, False, False, False, False])

    def test_details_keep_the_raw_reference(self):
        result = MedBenchEvaluator().score(
            predictions=['答案是A'],
            references=['A'],
        )

        detail = result['details'][0]
        self.assertEqual(detail['pred'], ['A'])
        self.assertEqual(detail['answer'], 'A')
        self.assertTrue(detail['correct'])


if __name__ == '__main__':
    unittest.main()
