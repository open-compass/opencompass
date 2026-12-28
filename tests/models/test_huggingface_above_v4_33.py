"""Unit tests for HuggingFacewithChatTemplate and HuggingFaceBaseModel."""

import unittest
from unittest.mock import MagicMock, patch

from opencompass.models.huggingface_above_v4_33 import (
    HuggingFaceBaseModel, HuggingFacewithChatTemplate, _get_meta_template)
from opencompass.utils.prompt import PromptList


class TestHuggingFacewithChatTemplate(unittest.TestCase):
    """Test cases for HuggingFacewithChatTemplate."""

    @patch('transformers.AutoTokenizer')
    @patch('transformers.AutoModelForCausalLM')
    @patch(
        'opencompass.models.huggingface_above_v4_33._get_possible_max_seq_len')
    @patch('opencompass.models.huggingface_above_v4_33._get_meta_template')
    def test_initialization_basic(self, mock_get_meta_template,
                                  mock_get_max_seq_len, mock_model_class,
                                  mock_tokenizer_class):
        """Test basic initialization."""
        mock_get_max_seq_len.return_value = 2048
        mock_get_meta_template.return_value = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token = None
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        mock_model = MagicMock()
        mock_model.device = 'cpu'
        mock_model_class.from_pretrained.return_value = mock_model

        model = HuggingFacewithChatTemplate(
            path='test/model/path',
            model_kwargs=dict(device_map='cpu'),
            generation_kwargs=dict(temperature=0.7),
            max_seq_len=2048,
        )

        self.assertEqual(model.path, 'test/model/path')
        self.assertEqual(model.max_seq_len, 2048)
        self.assertEqual(model.generation_kwargs, dict(temperature=0.7))
        self.assertFalse(model.tokenizer_only)
        self.assertEqual(model.model, mock_model)

    @patch('transformers.AutoTokenizer')
    @patch(
        'opencompass.models.huggingface_above_v4_33._get_possible_max_seq_len')
    @patch('opencompass.models.huggingface_above_v4_33._get_meta_template')
    def test_initialization_tokenizer_only(self, mock_get_meta_template,
                                           mock_get_max_seq_len,
                                           mock_tokenizer_class):
        """Test initialization with tokenizer_only=True."""
        mock_get_max_seq_len.return_value = 2048
        mock_get_meta_template.return_value = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token = None
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer

        model = HuggingFacewithChatTemplate(
            path='test/model/path',
            tokenizer_only=True,
            max_seq_len=2048,
        )

        self.assertTrue(model.tokenizer_only)
        self.assertFalse(hasattr(model, 'model'))
        mock_tokenizer_class.from_pretrained.assert_called_once()

    @patch('transformers.AutoTokenizer')
    @patch('transformers.AutoModelForCausalLM')
    @patch(
        'opencompass.models.huggingface_above_v4_33._get_possible_max_seq_len')
    @patch('opencompass.models.huggingface_above_v4_33._get_meta_template')
    @patch('opencompass.models.huggingface_above_v4_33._convert_chat_messages')
    @patch('opencompass.models.huggingface_above_v4_33._get_stopping_criteria')
    def test_generate_basic(self, mock_get_stopping_criteria,
                            mock_convert_messages, mock_get_meta_template,
                            mock_get_max_seq_len, mock_model_class,
                            mock_tokenizer_class):
        """Test basic generate functionality."""
        mock_get_max_seq_len.return_value = 2048
        mock_get_meta_template.return_value = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token = None
        # Mock tensors that support .to() method
        mock_input_ids = MagicMock()
        mock_input_ids.to.return_value = mock_input_ids
        mock_input_ids.shape = [1, 3]  # batch_size=1, seq_len=3
        mock_attention_mask = MagicMock()
        mock_attention_mask.to.return_value = mock_attention_mask
        mock_token_type_ids = MagicMock()
        mock_token_type_ids.to.return_value = mock_token_type_ids
        mock_tokenizer.batch_encode_plus.return_value = {
            'input_ids': mock_input_ids,
            'token_type_ids': mock_token_type_ids,
            'attention_mask': mock_attention_mask
        }
        mock_tokenizer.apply_chat_template.return_value = 'Formatted prompt'
        mock_tokenizer.batch_decode.return_value = ['Generated response']
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        mock_model = MagicMock()
        mock_model.device = 'cpu'
        # Mock output tensor that supports slicing
        mock_output = MagicMock()
        mock_output.shape = (1, 5)
        # Support slicing: outputs[:, tokens['input_ids'].shape[1]:]
        mock_output.__getitem__.return_value = mock_output
        mock_model.generate.return_value = mock_output
        mock_model_class.from_pretrained.return_value = mock_model

        mock_convert_messages.return_value = [{
            'role': 'user',
            'content': 'Hello'
        }]
        mock_stopping_criteria = MagicMock()
        mock_get_stopping_criteria.return_value = mock_stopping_criteria

        model = HuggingFacewithChatTemplate(
            path='test/model/path',
            model_kwargs=dict(device_map='cpu'),
            generation_kwargs=dict(temperature=0.7),
            max_seq_len=2048,
        )

        results = model.generate(['Hello'], max_out_len=100)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0], 'Generated response')
        mock_model.generate.assert_called_once()
        self.assertNotIn('token_type_ids',
                         mock_model.generate.call_args.kwargs)

    @patch('transformers.AutoTokenizer')
    @patch(
        'opencompass.models.huggingface_above_v4_33._get_possible_max_seq_len')
    @patch('opencompass.models.huggingface_above_v4_33._get_meta_template')
    @patch('opencompass.models.huggingface_above_v4_33._convert_chat_messages')
    def test_get_token_len(self, mock_convert_messages, mock_get_meta_template,
                           mock_get_max_seq_len, mock_tokenizer_class):
        """Test get_token_len method."""
        mock_get_max_seq_len.return_value = 2048
        mock_get_meta_template.return_value = MagicMock()
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token = None
        mock_tokenizer.apply_chat_template.return_value = {
            'input_ids': [1, 2, 3, 4, 5]
        }
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer

        mock_convert_messages.return_value = [{
            'role': 'user',
            'content': 'Hello'
        }]

        model = HuggingFacewithChatTemplate(
            path='test/model/path',
            tokenizer_only=True,
            max_seq_len=2048,
        )

        token_len = model.get_token_len('Hello')

        self.assertEqual(token_len, 5)
        mock_convert_messages.assert_called_once_with(['Hello'])
        mock_tokenizer.apply_chat_template.assert_called_once_with(
            {'role': 'user', 'content': 'Hello'},
            add_generation_prompt=True,
            return_dict=True)
        mock_tokenizer.encode.assert_not_called()

    @patch('opencompass.models.huggingface_above_v4_33.'
           '_format_with_fast_chat_template')
    def test_get_token_len_uses_explicit_fastchat_template(self, render):
        model = HuggingFacewithChatTemplate.__new__(
            HuggingFacewithChatTemplate)
        model.fastchat_template = 'vicuna'
        model.tokenizer = MagicMock()
        model.tokenizer.apply_chat_template.side_effect = ValueError(
            'tokenizer.chat_template is not set')
        render.return_value = ['USER: Hello ASSISTANT:']
        model.tokenizer.encode.return_value = [1, 2, 3, 4]

        self.assertEqual(model.get_token_len('Hello'), 4)

        render.assert_called_once_with(
            [[{'role': 'user', 'content': 'Hello'}]], 'vicuna')
        model.tokenizer.encode.assert_called_once_with(
            'USER: Hello ASSISTANT:', add_special_tokens=True)
        model.tokenizer.apply_chat_template.assert_not_called()

    def test_fastchat_template_does_not_change_ppl_length(self):
        model = HuggingFacewithChatTemplate.__new__(
            HuggingFacewithChatTemplate)
        model.fastchat_template = 'vicuna'
        model.template_parser = _get_meta_template(None)
        model.tokenizer = MagicMock()
        model.tokenizer.apply_chat_template.return_value = {
            'input_ids': [1, 2, 3]
        }

        self.assertEqual(model.get_token_len_from_template('Hello'), 3)
        model.tokenizer.apply_chat_template.assert_called_once_with(
            [{'role': 'user', 'content': 'Hello'}],
            add_generation_prompt=True,
            return_dict=True)
        model.tokenizer.encode.assert_not_called()

    @patch('opencompass.models.huggingface_above_v4_33.'
           '_format_with_fast_chat_template')
    def test_fastchat_template_length_matches_generation(self, render):
        model = HuggingFacewithChatTemplate.__new__(
            HuggingFacewithChatTemplate)
        model.fastchat_template = 'vicuna'
        model.template_parser = _get_meta_template(None)
        model.tokenizer = MagicMock()
        model.tokenizer.apply_chat_template.side_effect = ValueError(
            'tokenizer.chat_template is not set')
        model.mode = 'none'
        model.max_seq_len = 32
        model.generation_kwargs = {}
        model.stop_words = []
        model.model = MagicMock(device='cpu')
        model.logger = MagicMock()
        model.tokenizer.pad_token_id = 0
        model.tokenizer.batch_decode.return_value = ['answer']
        render.return_value = ['USER: Hi ASSISTANT: Hello USER: Next ASSISTANT:']
        model.tokenizer.encode.return_value = list(range(8))
        input_ids = MagicMock()
        input_ids.to.return_value = input_ids
        input_ids.shape = (1, 8)
        model.tokenizer.batch_encode_plus.return_value = {
            'input_ids': input_ids
        }

        template = PromptList([
            {'section': 'ice', 'pos': 'begin'},
            {'role': 'HUMAN', 'prompt': 'Hi'},
            {'role': 'BOT', 'prompt': 'Hello'},
            {'section': 'ice', 'pos': 'end'},
            {'section': 'round', 'pos': 'begin'},
            {'role': 'HUMAN', 'prompt': 'Next'},
            {'role': 'BOT', 'prompt': ''},
            {'section': 'round', 'pos': 'end'},
        ])
        messages = [[
            {'role': 'user', 'content': 'Hi\n'},
            {'role': 'assistant', 'content': 'Hello'},
            {'role': 'user', 'content': 'Next\n'},
        ]]

        self.assertEqual(model.get_token_len_from_template(
            template, mode='gen'), input_ids.shape[1])
        render.assert_called_once_with(messages, 'vicuna')
        render.reset_mock()

        self.assertEqual(model.generate_from_template(
            [template], max_out_len=2), ['answer'])
        render.assert_called_once_with(messages, 'vicuna')
        counted_prompt = model.tokenizer.encode.call_args.args[0]
        encoded = model.tokenizer.batch_encode_plus.call_args
        self.assertEqual(encoded.args[0], [counted_prompt])
        self.assertTrue(encoded.kwargs['add_special_tokens'])
        model.tokenizer.apply_chat_template.assert_not_called()


class TestHuggingFaceBaseModel(unittest.TestCase):
    """Test cases for HuggingFaceBaseModel."""

    @patch('transformers.AutoTokenizer')
    @patch('transformers.AutoModelForCausalLM')
    @patch(
        'opencompass.models.huggingface_above_v4_33._get_possible_max_seq_len')
    def test_initialization_basic(self, mock_get_max_seq_len, mock_model_class,
                                  mock_tokenizer_class):
        """Test basic initialization."""
        mock_get_max_seq_len.return_value = 2048
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token = None
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        mock_model = MagicMock()
        mock_model.device = 'cpu'
        mock_model_class.from_pretrained.return_value = mock_model

        model = HuggingFaceBaseModel(
            path='test/model/path',
            model_kwargs=dict(device_map='cpu'),
            generation_kwargs=dict(temperature=0.7),
            max_seq_len=2048,
        )

        self.assertEqual(model.path, 'test/model/path')
        self.assertEqual(model.max_seq_len, 2048)
        self.assertEqual(model.generation_kwargs, dict(temperature=0.7))
        self.assertFalse(model.tokenizer_only)
        self.assertFalse(model.drop_middle)

    @patch('transformers.AutoTokenizer')
    @patch('transformers.AutoModelForCausalLM')
    @patch(
        'opencompass.models.huggingface_above_v4_33._get_possible_max_seq_len')
    @patch('opencompass.models.huggingface_above_v4_33._convert_base_messages')
    @patch('opencompass.models.huggingface_above_v4_33._get_stopping_criteria')
    def test_generate_basic(self, mock_get_stopping_criteria,
                            mock_convert_base_messages, mock_get_max_seq_len,
                            mock_model_class, mock_tokenizer_class):
        """Test basic generate functionality."""
        mock_get_max_seq_len.return_value = 2048
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token = None
        # Mock tensors that support .to() method
        mock_input_ids = MagicMock()
        mock_input_ids.to.return_value = mock_input_ids
        mock_attention_mask = MagicMock()
        mock_attention_mask.to.return_value = mock_attention_mask
        mock_token_type_ids = MagicMock()
        mock_token_type_ids.to.return_value = mock_token_type_ids
        mock_tokenizer.batch_encode_plus.return_value = {
            'input_ids': mock_input_ids,
            'token_type_ids': mock_token_type_ids,
            'attention_mask': mock_attention_mask
        }
        mock_tokenizer.batch_decode.return_value = ['Generated response']
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        mock_model = MagicMock()
        mock_model.device = 'cpu'
        mock_output = MagicMock()
        mock_output.shape = (1, 5)
        mock_model.generate.return_value = mock_output
        mock_model_class.from_pretrained.return_value = mock_model

        mock_convert_base_messages.return_value = ['Hello']
        mock_stopping_criteria = MagicMock()
        mock_get_stopping_criteria.return_value = mock_stopping_criteria

        model = HuggingFaceBaseModel(
            path='test/model/path',
            model_kwargs=dict(device_map='cpu'),
            generation_kwargs=dict(temperature=0.7),
            max_seq_len=2048,
        )

        results = model.generate(['Hello'], max_out_len=100)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0], 'Generated response')
        mock_model.generate.assert_called_once()
        self.assertNotIn('token_type_ids',
                         mock_model.generate.call_args.kwargs)

    @patch('transformers.AutoTokenizer')
    @patch(
        'opencompass.models.huggingface_above_v4_33._get_possible_max_seq_len')
    @patch('opencompass.models.huggingface_above_v4_33._convert_base_messages')
    def test_get_token_len(self, mock_convert_base_messages,
                           mock_get_max_seq_len, mock_tokenizer_class):
        """Test get_token_len method."""
        mock_get_max_seq_len.return_value = 2048
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token = None
        mock_tokenizer.return_value = {'input_ids': [1, 2, 3, 4, 5]}
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer

        mock_convert_base_messages.return_value = ['Hello']

        model = HuggingFaceBaseModel(
            path='test/model/path',
            tokenizer_only=True,
            max_seq_len=2048,
        )

        token_len = model.get_token_len('Hello', add_special_tokens=True)

        self.assertEqual(token_len, 5)
        mock_convert_base_messages.assert_called_once_with(['Hello'])
        mock_tokenizer.assert_called_once()


if __name__ == '__main__':
    unittest.main()
