"""Unit tests for GenerationResult produced by the P0 model wrappers."""

import types
import unittest
from unittest.mock import MagicMock, patch

from opencompass.models.claude_sdk_api import ClaudeSDK
from opencompass.models.gemini_sdk_api import GeminiSDK
from opencompass.models.openai_api import OpenAISDK
from opencompass.models.openai_streaming import OpenAISDKStreaming
from opencompass.models.openai_response import OpenAISDKResponse
from opencompass.utils.prediction import GenerationError, GenerationResult


class _FakeTokenizer:

    def encode(self, text, disallowed_special=()):
        return text.split() or ['']

    def __call__(self, text):
        return types.SimpleNamespace(input_ids=text.split() or [''])


def _no_tokenizer(self):
    self.tokenizer = None
    self.tokenizer_type = None


def _attach_fake_tokenizer(model):
    model.tokenizer = _FakeTokenizer()
    model.tokenizer_type = 'tiktoken'
    model.tokenizer_path = 'fake-tokenizer'
    return model


class TestOpenAISDKResult(unittest.TestCase):

    def build_model(self, **kwargs):
        with patch('opencompass.models.openai_api.OpenAI._init_tokenizer',
                   _no_tokenizer):
            model = OpenAISDK(
                path='gpt-4o',
                key='test-key',
                openai_api_base='http://localhost:1/v1',
                query_per_second=1000000,
                retry=kwargs.pop('retry', 2),
                **kwargs)
        _attach_fake_tokenizer(model)
        model.openai_client = MagicMock()
        return model

    @staticmethod
    def _response(content='answer', reasoning='', finish='stop',
                  usage=None):
        message = types.SimpleNamespace(
            content=content, reasoning_content=reasoning, refusal=None)
        choice = types.SimpleNamespace(message=message, finish_reason=finish)
        return types.SimpleNamespace(
            choices=[choice],
            usage=usage or types.SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=20,
                completion_tokens_details=types.SimpleNamespace(
                    reasoning_tokens=5),
                prompt_tokens_details=types.SimpleNamespace(cached_tokens=1),
            ),
            id='resp-1',
        )

    def test_normal_result(self):
        model = self.build_model()
        model.openai_client.chat.completions.create.return_value = \
            self._response(content='ans', reasoning='think')
        result = model._generate_result('hi', 128, 0.0)
        self.assertIsInstance(result, GenerationResult)
        self.assertEqual(result.content, 'ans')
        self.assertEqual(result.reasoning, 'think')
        self.assertEqual(result.finish_reason, 'stop')
        self.assertEqual(result.finish_reason_raw, 'stop')
        self.assertEqual(result.request_id, 'resp-1')
        self.assertEqual(result.usage['input_tokens'], 10)
        self.assertEqual(result.usage['output_tokens'], 20)
        self.assertEqual(result.usage['reasoning_tokens'], 5)
        self.assertEqual(result.usage['content_tokens'], 15)
        self.assertEqual(result.usage['cached_input_tokens'], 1)
        self.assertIsInstance(result.raw_response, dict)
        self.assertEqual(result.timing['attempts'], 1)
        self.assertEqual(result.provider, 'openai_chat')
        self.assertEqual(result.to_legacy_text('</think>'),
                         'think</think>ans')

    def test_reasoning_field_new_name(self):
        model = self.build_model()
        model.openai_client.chat.completions.create.return_value = \
            self._response(reasoning='')
        # simulate the newer vllm field ``reasoning`` (no reasoning_content)
        response = model.openai_client.chat.completions.create.return_value
        msg = response.choices[0].message
        del msg.reasoning_content
        msg.reasoning = 'new-field-think'
        result = model._generate_result('hi', 128, 0.0)
        self.assertEqual(result.reasoning, 'new-field-think')

    def test_reasoning_only_legacy_text(self):
        model = self.build_model()
        model.openai_client.chat.completions.create.return_value = \
            self._response(content='', reasoning='only thinking')
        result = model._generate_result('hi', 128, 0.0)
        self.assertEqual(result.content, '')
        self.assertEqual(result.reasoning, 'only thinking')
        self.assertEqual(result.to_legacy_text('</think>'),
                         'only thinking</think>')

    def test_empty_content_with_stop(self):
        model = self.build_model()
        model.openai_client.chat.completions.create.return_value = \
            self._response(content='', reasoning='', finish='stop')
        result = model._generate_result('hi', 128, 0.0)
        self.assertIsNone(result.error)
        self.assertEqual(result.content, '')
        self.assertEqual(result.finish_reason, 'stop')

    def test_status_code_mapping(self):
        from openai import BadRequestError

        model = self.build_model(status_code_mappings={400: 'blocked'})
        exc = BadRequestError('bad', response=MagicMock(status_code=400),
                              body=None)
        exc.status_code = 400
        model.openai_client.chat.completions.create.side_effect = exc
        result = model._generate_result('hi', 128, 0.0)
        self.assertEqual(result.content, 'blocked')
        self.assertEqual(result.finish_reason, 'content_filter')
        self.assertEqual(result.extra, {'mapped_status_code': 400})

    def test_bad_request_not_retried(self):
        from openai import BadRequestError

        model = self.build_model(retry=3)
        exc = BadRequestError('bad request', response=MagicMock(status_code=400),
                              body=None)
        exc.status_code = 400
        model.openai_client.chat.completions.create.side_effect = exc
        result = model._generate_result('hi', 128, 0.0)
        self.assertIsNotNone(result.error)
        self.assertEqual(result.error['type'], 'bad_request')
        self.assertEqual(result.error['attempts'], 1)
        self.assertEqual(
            model.openai_client.chat.completions.create.call_count, 1)

    def test_timeout_retried_then_error(self):
        model = self.build_model(retry=3)
        model.openai_client.chat.completions.create.side_effect = \
            TimeoutError('Request timed out after 3600s')
        result = model._generate_result('hi', 128, 0.0)
        self.assertIsNotNone(result.error)
        self.assertEqual(result.error['type'], 'timeout')
        self.assertEqual(result.error['attempts'], 3)
        self.assertEqual(
            model.openai_client.chat.completions.create.call_count, 3)

    def test_legacy_generate_raises_on_error(self):
        model = self.build_model(retry=1)
        model.openai_client.chat.completions.create.side_effect = \
            TimeoutError('timed out')
        with self.assertRaises(GenerationError):
            model._generate('hi', 128, 0.0)

    def test_logprobs_passthrough(self):
        model = self.build_model(logprobs=True, top_logprobs=3)
        model.openai_client.chat.completions.create.return_value = \
            self._response()
        model._generate_result('hi', 128, 0.0)
        kwargs = model.openai_client.chat.completions.create.call_args.kwargs
        self.assertTrue(kwargs['logprobs'])
        self.assertEqual(kwargs['top_logprobs'], 3)


class TestOpenAISDKStreamingResult(unittest.TestCase):

    def build_model(self, **kwargs):
        with patch('opencompass.models.openai_api.OpenAI._init_tokenizer',
                   _no_tokenizer):
            model = OpenAISDKStreaming(
                path='deepseek-v4',
                key='test-key',
                openai_api_base='http://localhost:1/v1',
                query_per_second=1000000,
                retry=kwargs.pop('retry', 1),
                **kwargs)
        _attach_fake_tokenizer(model)
        model.openai_client = MagicMock()
        return model

    def test_streaming_v2_result(self):
        model = self.build_model()
        chunks = [
            types.SimpleNamespace(
                id='s-1',
                choices=[types.SimpleNamespace(
                    delta=types.SimpleNamespace(
                        reasoning='think ', content=None),
                    finish_reason=None)],
                usage=None),
            types.SimpleNamespace(
                id='s-1',
                choices=[types.SimpleNamespace(
                    delta=types.SimpleNamespace(
                        reasoning=None, content='hel'),
                    finish_reason=None)],
                usage=None),
            types.SimpleNamespace(
                id='s-1',
                choices=[types.SimpleNamespace(
                    delta=types.SimpleNamespace(content='lo'),
                    finish_reason='stop')],
                usage=None),
            types.SimpleNamespace(
                id='s-1',
                choices=[],
                usage=types.SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=20,
                    completion_tokens_details=types.SimpleNamespace(
                        reasoning_tokens=5),
                    prompt_tokens_details=types.SimpleNamespace(
                        cached_tokens=1))),
        ]
        model.openai_client.chat.completions.create.return_value = iter(chunks)
        result = model._generate_result('hi', 64, 0.0)
        self.assertIsNone(result.error)
        self.assertEqual(result.content, 'hello')
        self.assertEqual(result.reasoning, 'think ')
        self.assertEqual(result.finish_reason, 'stop')
        self.assertEqual(result.usage['output_tokens'], 20)
        self.assertEqual(result.usage['reasoning_tokens'], 5)
        self.assertEqual(result.usage['content_tokens'], 15)
        self.assertIsNotNone(result.timing['ttft_ms'])
        kwargs = model.openai_client.chat.completions.create.call_args.kwargs
        self.assertTrue(kwargs['stream'])
        self.assertIn('stream_options', kwargs)
        self.assertEqual(result.to_legacy_text('</think>'),
                         'think </think>hello')

    def test_streaming_truncated_is_error(self):
        model = self.build_model(retry=1)
        chunks = [
            types.SimpleNamespace(
                id='s-2',
                choices=[types.SimpleNamespace(
                    delta=types.SimpleNamespace(content='partial'),
                    finish_reason=None)],
                usage=None),
        ]
        model.openai_client.chat.completions.create.return_value = iter(chunks)
        result = model._generate_result('hi', 64, 0.0)
        self.assertIsNotNone(result.error)


class TestOpenAISDKResponseResult(unittest.TestCase):

    def build_model(self):
        with patch('opencompass.models.openai_api.OpenAI._init_tokenizer',
                   _no_tokenizer):
            model = OpenAISDKResponse(
                path='gpt-4.1',
                key='test-key',
                openai_api_base='http://localhost:1/v1',
                query_per_second=1000000,
                retry=1)
        _attach_fake_tokenizer(model)
        model.openai_client = MagicMock()
        return model

    def test_extract_parts_and_usage(self):
        model = self.build_model()
        response = types.SimpleNamespace(
            output=[
                types.SimpleNamespace(
                    type='reasoning',
                    content=[types.SimpleNamespace(
                        type='reasoning_text', text='thinking')],
                    summary=[]),
                types.SimpleNamespace(
                    type='message',
                    content=[types.SimpleNamespace(
                        type='output_text', text='final')]),
            ],
            status='completed',
            incomplete_details=None,
            usage=types.SimpleNamespace(
                input_tokens=11,
                output_tokens=22,
                output_tokens_details=types.SimpleNamespace(
                    reasoning_tokens=7),
                input_tokens_details=types.SimpleNamespace(cached_tokens=0)),
            id='resp-2',
            output_text=None,
            error=None,
        )
        model.openai_client.responses.create.return_value = response
        result = model._generate_result('hi', 128, 0.0)
        self.assertEqual(result.content, 'final')
        self.assertEqual(result.reasoning, 'thinking')
        self.assertEqual(result.finish_reason, 'stop')
        self.assertEqual(result.usage['reasoning_tokens'], 7)
        self.assertEqual(result.provider, 'openai_responses')

    def test_incomplete_max_tokens(self):
        model = self.build_model()
        response = types.SimpleNamespace(
            output=[types.SimpleNamespace(
                type='message',
                content=[types.SimpleNamespace(
                    type='output_text', text='partial')])],
            status='incomplete',
            incomplete_details=types.SimpleNamespace(reason='max_output_tokens'),
            usage=None,
            id='resp-3',
            output_text=None,
            error=None,
        )
        model.openai_client.responses.create.return_value = response
        result = model._generate_result('hi', 128, 0.0)
        self.assertEqual(result.finish_reason, 'length')
        self.assertEqual(result.finish_reason_raw, 'max_output_tokens')


class TestClaudeSDKResult(unittest.TestCase):

    def build_model(self):
        client = MagicMock()
        anthropic_cls = MagicMock(return_value=client)
        anthropic_module = types.SimpleNamespace(Anthropic=anthropic_cls)
        with patch.dict('sys.modules', {'anthropic': anthropic_module}):
            model = ClaudeSDK(key='test-key', path='claude-x',
                              query_per_second=1000000, retry=1)
        return model, client

    def test_result_split_and_usage(self):
        model, client = self.build_model()
        blocks = [
            types.SimpleNamespace(type='thinking', thinking='why'),
            types.SimpleNamespace(type='text', text='answer'),
        ]
        client.messages.create.return_value = types.SimpleNamespace(
            content=blocks,
            stop_reason='end_turn',
            id='msg-1',
            usage=types.SimpleNamespace(
                input_tokens=100,
                cache_creation_input_tokens=5,
                cache_read_input_tokens=10,
                output_tokens=30,
            ))
        result = model._generate_result('hi', 128)
        self.assertEqual(result.reasoning, 'why')
        self.assertEqual(result.content, 'answer')
        self.assertEqual(result.finish_reason, 'stop')
        self.assertEqual(result.usage['input_tokens'], 115)
        self.assertEqual(result.usage['cached_input_tokens'], 10)
        self.assertEqual(result.usage['output_tokens'], 30)
        self.assertIsNone(result.usage['reasoning_tokens'])
        self.assertEqual(result.request_id, 'msg-1')
        self.assertEqual(result.provider, 'anthropic_messages')

    def test_max_tokens_is_length(self):
        model, client = self.build_model()
        client.messages.create.return_value = types.SimpleNamespace(
            content=[types.SimpleNamespace(type='thinking', thinking='long')],
            stop_reason='max_tokens',
            id='msg-2',
            usage=None)
        result = model._generate_result('hi', 128)
        self.assertEqual(result.finish_reason, 'length')
        self.assertEqual(result.reasoning, 'long')
        self.assertEqual(result.content, '')
        # reasoning-only legacy text keeps the think tag
        self.assertEqual(result.to_legacy_text('</think>'),
                         'long</think>')


class TestGeminiSDKResult(unittest.TestCase):

    def build_model(self):
        client = MagicMock()
        client.models.generate_content.return_value = types.SimpleNamespace(
            text='OK')
        client_cls = MagicMock(return_value=client)
        config_cls = MagicMock(
            side_effect=lambda **kwargs: types.SimpleNamespace(**kwargs))
        genai_module = types.SimpleNamespace(Client=client_cls)
        types_module = types.SimpleNamespace(
            HttpOptions=MagicMock(),
            ThinkingConfig=MagicMock(),
            GenerateContentConfig=config_cls,
        )
        genai_module.types = types_module
        google_module = types.SimpleNamespace(genai=genai_module)
        with patch.dict('sys.modules', {
                'google': google_module,
                'google.genai': genai_module,
                'google.genai.types': types_module,
        }):
            model = GeminiSDK(key='test-key', path='gemini-x',
                              query_per_second=1000000, retry=1)
        return model, client

    def test_result_split_and_usage(self):
        model, client = self.build_model()
        parts = [
            types.SimpleNamespace(text='thought', thought=True),
            types.SimpleNamespace(text='answer', thought=False),
        ]
        candidate = types.SimpleNamespace(
            content=types.SimpleNamespace(parts=parts),
            finish_reason='STOP')
        usage = types.SimpleNamespace(
            prompt_token_count=12,
            candidates_token_count=8,
            thoughts_token_count=4,
            cached_content_token_count=0)
        client.models.generate_content.return_value = types.SimpleNamespace(
            candidates=[candidate],
            usage_metadata=usage,
            response_id='g-1')
        result = model._generate_result('hi', 128)
        self.assertEqual(result.reasoning, 'thought')
        self.assertEqual(result.content, 'answer')
        self.assertEqual(result.finish_reason, 'stop')
        # Gemini candidates exclude thoughts -> summed
        self.assertEqual(result.usage['output_tokens'], 12)
        self.assertEqual(result.usage['reasoning_tokens'], 4)
        self.assertEqual(result.usage['input_tokens'], 12)
        self.assertEqual(result.provider, 'gemini_generate_content')

    def test_uses_acquire_release_semaphore(self):
        import threading

        model, client = self.build_model()
        model.tokens = threading.Semaphore(1)
        parts = [types.SimpleNamespace(text='answer', thought=False)]
        candidate = types.SimpleNamespace(
            content=types.SimpleNamespace(parts=parts),
            finish_reason='STOP')
        client.models.generate_content.return_value = types.SimpleNamespace(
            candidates=[candidate], usage_metadata=None, response_id=None)
        model._generate_result('hi', 128)
        # semaphore acquired and released -> value is back to 1
        self.assertEqual(model.tokens._value, 1)


if __name__ == '__main__':
    unittest.main()
