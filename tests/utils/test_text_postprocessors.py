"""Unit tests for text_postprocessors."""

import unittest
from pathlib import Path
from unittest.mock import patch

from mmengine.config import Config

from opencompass.utils import text_postprocessors as tp


class TestTextPostprocessors(unittest.TestCase):
    """Test cases for text_postprocessors."""

    def test_general_postprocess(self):
        text = 'The quick brown'
        self.assertEqual(tp.general_postprocess(text), 'quick brown')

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

    def test_match_answer_pattern_last(self):
        pattern = r'(?i)ANSWER\s*:\s*([A-P])'
        cases = [
            ('Initially ANSWER: A\nAfter checking:\nANSWER: C', 'A', 'C'),
            ('ANSWER: B', 'B', 'B'),
            ('reasoning\nanswer : p', 'p', 'p'),
            ('no answer', '', ''),
            ('ANSWER: A\nANSWER: A', 'A', 'A'),
            ('ANSWER: A\nANSWER: C\n', 'A', 'C'),
        ]
        for response, first, last in cases:
            with self.subTest(response=response):
                self.assertEqual(tp.match_answer_pattern(response, pattern),
                                 first)
                self.assertEqual(
                    tp.match_answer_pattern(response, pattern,
                                            match_last=True), last)

    def test_mmlu_pro_config_postprocessor(self):
        root = Path(__file__).resolve().parents[2]
        path = (root / 'opencompass/configs/datasets/mmlu_pro' /
                'mmlu_pro_0shot_cot_gen_08c1de.py')
        config = Config.fromfile(path)
        postprocessor = config.mmlu_pro_datasets[0].eval_cfg.pred_postprocessor
        processor = postprocessor.type
        kwargs = {
            key: value
            for key, value in postprocessor.items() if key != 'type'
        }
        if isinstance(processor, str):
            self.assertEqual(processor.split('.')[-1], 'match_answer_pattern')
            processor = tp.match_answer_pattern
        cases = [
            ('ANSWER: C\nRationale: My initial ANSWER: B was wrong.', 'C'),
            ('ANSWER: B\nAfter reconsideration:\nANSWER: C', 'C'),
            ('Rationale: My initial ANSWER: B was wrong.', ''),
            ('ANSWER: A\r\n  answer : p.\r\n', 'P'),
            ('answer: C because the other options are incorrect.', 'C'),
            ('ANSWER: A\nANSWER: c\n', 'C'),
            ('answer: p.\nMore explanation', 'P'),
            ('ANSWER: A\nANSWER: Paris', 'A'),
            ("ANSWER: C\nANSWER: Let's think", 'C'),
            ('ANSWER: A\nNOTANSWER: C', 'A'),
            ('ANSWER:\nD', ''),
            ('ANSWER: Q', ''),
            ('ANSWER: İ', ''),
            ('ANSWER: Pérou', ''),
            ('No answer given', ''),
        ]
        for response, expected in cases:
            with self.subTest(response=response):
                self.assertEqual(processor(response, **kwargs), expected)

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
