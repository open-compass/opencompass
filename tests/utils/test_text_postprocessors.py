"""Unit tests for text_postprocessors."""

import unittest
from unittest.mock import patch

from opencompass.utils import text_postprocessors as tp


class TestTextPostprocessors(unittest.TestCase):
    """Test cases for text_postprocessors."""

    def test_general_postprocess(self):
        text = 'The quick brown'
        self.assertEqual(tp.general_postprocess(text), 'quick brown')

    def test_general_postprocess_keeps_numbers_whole(self):
        # A period or comma between two digits belongs to the number.
        cases = [
            ('1,000', '1000'),
            ('3.62', '3.62'),
            ('30,000 people, mostly children.', '30000 people'),
            ('It cost $1.5 million.', 'It cost 1.5 million'),
            ('1,234,567.5', '1234567.5'),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(tp.general_postprocess(text), expected)

    def test_general_postprocess_keeps_decimal_points_and_signs(self):
        # Different numbers must not read the same.
        numbers = ['3.62', '36.2', '362', '-3.62', '1,5', '15']
        self.assertEqual(len({tp.general_postprocess(n) for n in numbers}),
                         len(numbers))
        cases = [
            ('-3.62', '-3.62'),
            ('\u22123.62', '-3.62'),
            ('\u221211.7 \u00b0C', '-11.7 C'),
            ('(-3)', '-3'),
            ('well-known', 'wellknown'),
            ('1990-2000', '19902000'),
            ('COVID-19', 'COVID19'),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(tp.general_postprocess(text), expected)

    def test_general_postprocess_cuts_at_the_end_of_a_clause(self):
        cases = [
            ('Paris, France.', 'Paris'),
            ('In 1999, the war ended.', 'In 1999'),
            ('It ended in 1999. Then', 'It ended in 1999'),
            ('first line\nsecond line', 'first line'),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(tp.general_postprocess(text), expected)

    @patch('jieba.cut')
    def test_general_cn_postprocess(self, mock_cut):
        mock_cut.return_value = ['今', '天', '天', '气', '好']
        text = '今天天气好'
        self.assertEqual(tp.general_cn_postprocess(text), '今 天 天 气 好')
        mock_cut.assert_called_with(text)

    def test_first_capital_postprocess(self):
        self.assertEqual(tp.first_capital_postprocess('abCDef'), 'C')
        self.assertEqual(tp.first_capital_postprocess('abcdef'), '')

    def test_last_capital_postprocess(self):
        self.assertEqual(tp.last_capital_postprocess('abCDef'), 'D')
        self.assertEqual(tp.last_capital_postprocess('abcdef'), '')

    def test_think_pred_postprocess(self):
        text = 'answer: B'
        pattern = r'answer:\s*([A-D])'
        self.assertEqual(tp.think_pred_postprocess(text, pattern), 'B')
        self.assertEqual(tp.think_pred_postprocess('no match', pattern),
                         'no match')

    def test_first_option_postprocess(self):
        text = '答案是 B'
        self.assertEqual(tp.first_option_postprocess(text, 'ABCD'), 'B')

    def test_first_option_postprocess_without_cushion(self):
        self.assertEqual(
            tp.first_option_postprocess('只有选项 B 是对', 'ABCD', cushion=False),
            'B')
        self.assertEqual(
            tp.first_option_postprocess('reason A because',
                                        'ABCD',
                                        cushion=False), 'A')

    def test_last_option_postprocess(self):
        text = 'A then C then B'
        self.assertEqual(tp.last_option_postprocess(text, 'ABC'), 'B')

    def test_first_number_postprocess(self):
        self.assertEqual(tp.first_number_postprocess('val=3.14; x'), 3.14)
        self.assertEqual(tp.first_number_postprocess('-42 is here'), -42.0)

    def test_multiple_select_postprocess(self):
        text = 'bA D C'
        self.assertEqual(tp.multiple_select_postprocess(text), 'ACD')

    def test_xml_tag_postprocessor(self):
        text = '<conclude>first</conclude> noise <conclude>last</conclude>'
        self.assertEqual(tp.xml_tag_postprocessor(text, '<conclude>'), 'last')

    def test_general_eval_wrapper_postprocess(self):
        text = "'The fox'"
        self.assertEqual(
            tp.general_eval_wrapper_postprocess(text, postprocess='general'),
            'fox')

    def test_match_answer_pattern(self):
        text = 'Final answer: 123'
        self.assertEqual(tp.match_answer_pattern(text, r'answer: (\d+)'),
                         '123')

    def test_extract_non_reasoning_content(self):
        text = 'This is a test.</think> How are you?'
        self.assertEqual(tp.extract_non_reasoning_content(text),
                         'How are you?')
        text = 'Start<think>reasoning</think> End'
        self.assertEqual(tp.extract_non_reasoning_content(text), 'Start End')

    def test_extract_non_reasoning_content_regex_special_tokens(self):
        text = '[THINK]2 + 2 = 4[/THINK]The answer is 4.'
        self.assertEqual(
            tp.extract_non_reasoning_content(text, '[THINK]', '[/THINK]'),
            'The answer is 4.')
        text = '<|begin_of_thought|>hmm<|end_of_thought|>Final: 4'
        self.assertEqual(
            tp.extract_non_reasoning_content(text, '<|begin_of_thought|>',
                                             '<|end_of_thought|>'), 'Final: 4')


if __name__ == '__main__':
    unittest.main()
