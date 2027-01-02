import unittest

from opencompass.datasets.bbh import (BBHEvaluator, BBHEvaluator_mcq,
                                      bbh_freeform_postprocess,
                                      bbh_mcq_postprocess)


class TestBBHFreeform(unittest.TestCase):

    def test_freeform_postprocess_extracts_short_answers(self):
        self.assertEqual(bbh_freeform_postprocess('no'), 'No')
        self.assertEqual(
            bbh_freeform_postprocess(
                'So the answer is No, because the last speaker lies.'),
            'No',
        )
        self.assertEqual(bbh_freeform_postprocess('Answer is **yes**.'), 'Yes')

    def test_freeform_postprocess_normalizes_word_sorting_commas(self):
        self.assertEqual(
            bbh_freeform_postprocess('apple, banana, cherry'),
            'apple banana cherry',
        )
        self.assertEqual(bbh_freeform_postprocess('1,000'), '1,000')

    def test_freeform_evaluator_accepts_equivalent_formats(self):
        result = BBHEvaluator().score(
            predictions=[
                'no',
                'No, because the last speaker lies.',
                'apple, banana, cherry',
            ],
            references=[
                'No',
                'No',
                'apple banana cherry',
            ],
        )

        self.assertEqual(result['score'], 100.0)
        self.assertTrue(all(item['correct'] for item in result['details']))

    def test_freeform_evaluator_rejects_wrong_word_order(self):
        result = BBHEvaluator().score(
            predictions=['apple, cherry, banana'],
            references=['apple banana cherry'],
        )

        self.assertEqual(result['score'], 0.0)
        self.assertFalse(result['details'][0]['correct'])


class TestBBHMcq(unittest.TestCase):

    def test_mcq_postprocess_reads_the_final_answer(self):
        self.assertEqual(
            bbh_mcq_postprocess('The answer is (A). Wait, that is wrong. '
                                'So the answer is (C).'),
            'C',
        )

    def test_mcq_postprocess_is_case_insensitive_and_allows_a_colon(self):
        self.assertEqual(
            bbh_mcq_postprocess('I tried (C). The Answer Is: (B)'), 'B')
        self.assertEqual(bbh_mcq_postprocess('The ANSWER IS: D'), 'D')
        self.assertEqual(bbh_mcq_postprocess('So the answer is:\n(D)'), 'D')

    def test_mcq_postprocess_ignores_later_explanations(self):
        for text in [
                'So the answer is (C). I am confident this answer is correct.',
                "So the answer is (C). The answer isn't (A) because he left.",
                'The answer is (C). Note that the answer is not (B).',
                'The answer is (C). This answer is a good fit.',
                'The answer is C. The answer is not (B).',
        ]:
            with self.subTest(text=text):
                self.assertEqual(bbh_mcq_postprocess(text), 'C')

    def test_mcq_postprocess_reads_a_revised_bare_choice(self):
        self.assertEqual(
            bbh_mcq_postprocess('The answer is (A). Correction: '
                                'the answer is **C** because (B) is false.'),
            'C',
        )

    def test_mcq_postprocess_stops_before_another_question(self):
        continuation = '\n\nQ: Next?\nA: So the answer is (A).'
        for text in [
                'So the answer is (B).',
                '(B)',
                'So the answer is A Beautiful Mind (B).',
                '\nQ: First?\nA: So the answer is (B).',
        ]:
            with self.subTest(text=text):
                self.assertEqual(bbh_mcq_postprocess(text + continuation), 'B')

    def test_mcq_postprocess_distinguishes_words_from_options(self):
        for text, expected in [
            ('So the answer is A Beautiful Mind (C).', 'C'),
            ('So the answer is I think (D).', 'D'),
            ('The answer is (B). The answer is A because (C) is false.', 'A'),
        ]:
            with self.subTest(text=text):
                self.assertEqual(bbh_mcq_postprocess(text), expected)

    def test_mcq_postprocess_fallback_stops_at_next_answer_marker(self):
        for text in [
                'So the answer is C as he left first. The answer is not (B).',
                'The answer is C and I am sure this answer is right, '
                'unlike (B).',
                'So the answer is C as he left first. The answer is not (B). '
                'The answer is also not (D).',
                '  So the answer is C as he left first. '
                'The answer is not (B).  ',
                'So the answer is (C) as he left first. '
                'The answer is not (B).',
        ]:
            with self.subTest(text=text):
                self.assertEqual(bbh_mcq_postprocess(text), 'C')

    def test_mcq_postprocess_fallback_ignores_non_matching_lead_in(self):
        for text, expected in [
            ('The answer is: not (B). The answer is C as he left first.', 'C'),
            ('I wonder what the answer is:\n'
             'The answer is A Beautiful Mind (C).', 'C'),
            ('My initial answer is: option (A). '
             'My final answer is option (C).', 'C'),
            ('Here is what the answer is: '
             'the correct answer is option (C).', 'C'),
            ('I wonder what the answer is. '
             'The answer is A Beautiful Mind (C).', 'C'),
            ("The answer isn't (A), the answer is A Beautiful Mind (C).", 'C'),
        ]:
            with self.subTest(text=text):
                self.assertEqual(bbh_mcq_postprocess(text), expected)

    def test_mcq_postprocess_ignores_hypothetical_followups(self):
        for text in [
                'So the answer is (C). If the answer is A, Bob would lie.',
                'So the answer is (C). If the answer is (A), Bob would lie.',
                'So the answer is C. If the answer is A, Bob would lie.',
                'So the answer is (C). Even if the answer is A, '
                'Bob would lie.',
                'So the answer is (C). What if the answer is A? '
                'Bob would lie.',
                'So the answer is (C). Assuming the answer is A, '
                'Bob would lie.',
                'So the answer is (C). Suppose the answer is A, '
                'then Bob would lie.',
                'So the answer is (C). Unless the answer is A, '
                'Bob tells the truth.',
                'So the answer is (C). When the answer is A, Bob lies.',
                'So the answer is (C). Whether the answer is A or B, '
                'Bob lies.',
                'If the answer is (A), Bob lies; otherwise, '
                'the answer is (C).',
                'So the answer is (C). If the answer was A, '
                'Bob would lie.',
                'So the answer is (C). If answer is A, Bob would lie.',
        ]:
            with self.subTest(text=text):
                self.assertEqual(bbh_mcq_postprocess(text), 'C')

    def test_mcq_postprocess_keeps_single_answer_behaviour(self):
        self.assertEqual(bbh_mcq_postprocess('So the answer is (A).'), 'A')
        self.assertEqual(bbh_mcq_postprocess('(A)'), 'A')
        self.assertEqual(bbh_mcq_postprocess('A'), 'A')

    def test_mcq_evaluator_scores_the_final_answer(self):
        predictions = [
            bbh_mcq_postprocess(
                'The answer is (A). On reflection the answer is (C).')
        ]
        references = [bbh_mcq_postprocess('(C)')]
        result = BBHEvaluator_mcq().score(predictions=predictions,
                                          references=references)

        self.assertEqual(result['score'], 100.0)


if __name__ == '__main__':
    unittest.main()
