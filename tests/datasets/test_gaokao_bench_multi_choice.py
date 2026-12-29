import unittest

from opencompass.datasets.GaokaoBench import GaokaoBenchEvaluator
from opencompass.datasets.kaoshi import KaoshiEvaluator


class TestMultiChoiceMarkerAtStart(unittest.TestCase):
    """The ``multi_choice`` postprocessors are meant to prefer the letters
    that follow the ``【答案】`` marker whenever the marker is present, and only
    fall back to scanning the tail of the output when it is absent.

    When the whitespace-stripped output *starts* with the marker,
    ``str.find`` returns ``0``; the ``answer_index > 0`` guard then wrongly
    treats the marker as absent and scans ``content[-10:]`` instead, dropping
    the real answer if it is not among the last 10 characters.
    """

    # Marker at index 0 after whitespace is stripped; the answer 'A' is
    # followed by explanatory text long enough to push it out of content[-10:].
    OUTPUT = '【答案】A，理由是经过仔细分析后得出的结论确实如此无误'

    def test_gaokao_bench_marker_at_start(self):
        ev = GaokaoBenchEvaluator(question_type='multi_choice')
        self.assertEqual(ev.do_predictions_postprocess(self.OUTPUT), ['A'])
        self.assertEqual(ev.score([self.OUTPUT], [['A']])['score'], 100.0)

    def test_kaoshi_marker_at_start(self):
        ev = KaoshiEvaluator(question_type='multi_choice')
        self.assertEqual(ev.do_predictions_postprocess(self.OUTPUT), ['A'])
        self.assertEqual(ev.score([self.OUTPUT], [['A']])['score'], 100.0)


class TestChoiceAnswerBoundaries(unittest.TestCase):

    def check_answer(self, question_type, output, expected, reference, score):
        for evaluator in (GaokaoBenchEvaluator, KaoshiEvaluator):
            with self.subTest(evaluator=evaluator.__name__, output=output):
                ev = evaluator(question_type=question_type)
                self.assertEqual(ev.do_predictions_postprocess(output),
                                 expected)
                result = ev.score([output], [reference])
                self.assertEqual(result['score'], score)
                if 'details' in result:
                    self.assertEqual(result['details']['0']['is_correct'],
                                     score == 100)

    def test_single_choice_ignores_rejected_option_after_answer(self):
        self.check_answer('single_choice', '【答案】: B <eoa>\n排除 A。', ['B'],
                          ['B'], 100)

    def test_multi_choice_ignores_trailing_explanation(self):
        self.check_answer('multi_choice', '【答案】 A\nD <eoa>\n排除 B。', ['AD'],
                          ['AD'], 100)

    def test_rejected_option_does_not_earn_full_credit(self):
        self.check_answer('multi_choice', '【答案】 A <eoa>\n排除 B。', ['A'], ['AB'],
                          50)

    def test_empty_answer_does_not_borrow_an_option(self):
        self.check_answer('single_choice', '【解析】考虑 A<eoe>【答案】 <eoa>', [],
                          ['A'], 0)

    def test_five_out_of_seven_ignores_reasoning(self):
        self.check_answer('five_out_of_seven',
                          '【解析】排除 A 和 B<eoe>\n【答案】 C D E F G <eoa>',
                          list('CDEFG'), list('CDEFG'), 100)

    def test_five_separate_answer_blocks_preserve_order(self):
        output = '排除 A。'.join(f'【答案】{c}<eoa>' for c in 'CDEFG')
        self.check_answer('five_out_of_seven', output, list('CDEFG'),
                          list('CDEFG'), 100)

    def test_unmarked_and_unterminated_fallbacks(self):
        self.check_answer('single_choice', 'A or B? B', ['B'], ['B'], 100)
        self.check_answer('single_choice', '【答案】 A <eoa> 改为【答案】 B', ['B'],
                          ['B'], 100)
        self.check_answer('multi_choice', 'AC', ['AC'], ['AC'], 100)
        self.check_answer('multi_choice', '【答案】 A D', ['AD'], ['AD'], 100)

    def test_separate_questions_keep_their_own_answers(self):
        output = '（1）【答案】 A <eoa>\n（2）【答案】 C <eoa>'
        for evaluator in (GaokaoBenchEvaluator, KaoshiEvaluator):
            with self.subTest(evaluator=evaluator.__name__):
                ev = evaluator(question_type='multi_question_choice')
                result = ev.score([output], [['A', 'C']])
                self.assertEqual(result['score'], 100)


if __name__ == '__main__':
    unittest.main()
