import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple, Union

from tqdm import tqdm

from opencompass.registry import MODELS
from opencompass.utils import PromptList

from .base_api import BaseAPIModel
from .openai_api import _client_timing, _response_to_dict

PromptType = Union[PromptList, List[Dict], str]

ROLE_MAPPING = {
    'HUMAN': 'user',
    'BOT': 'assistant',
    'SYSTEM': 'system',
    'human': 'user',
    'bot': 'assistant',
    'system': 'system',
    'user': 'user',
    'assistant': 'assistant',
}


@MODELS.register_module()
class ClaudeSDK(BaseAPIModel):
    """Model wrapper around Claude SDK API.

    Args:
        key (str): Authorization key. If set to "ENV", use ANTHROPIC_API_KEY
            from environment.
        path (str): The model to be used. Defaults to claude-2.
        query_per_second (int): The maximum queries allowed per second
            between two consecutive calls of the API. Defaults to 1.
        max_seq_len (int): Unused here.
        meta_template (Dict, optional): The model's meta prompt
            template if needed, in case the requirement of injecting or
            wrapping of any meta instructions.
        base_url (str, optional): Anthropic-compatible base URL. If omitted,
            use ANTHROPIC_BASE_URL from environment.
        extra_headers (Dict, optional): Extra default HTTP headers passed to
            the Anthropic SDK client.
        stream (bool): Whether to use streaming response. Defaults to False.
        retry (int): Number of retires if the API call fails. Defaults to 2.
        think_tag (str): Separator used between thinking content and final
            text. Defaults to '</think>'.
        claude_extra_kwargs (Dict, optional): Extra keyword arguments passed
            to anthropic.messages.create.
        max_workers (int, optional): Maximum number of worker threads for
            batched generation. Concurrent inference tasks also read it from
            the model config to cap in-flight requests. Defaults to 32.
    """

    def __init__(
        self,
        key: str,
        path: str = 'claude-2',
        query_per_second: int = 2,
        max_seq_len: int = 2048,
        meta_template: Optional[Dict] = None,
        temperature: Optional[float] = None,
        thinking: Optional[Dict] = None,
        base_url: Optional[str] = None,
        stream: bool = False,
        retry: int = 2,
        extra_headers: Optional[Dict[str, str]] = None,
        think_tag: str = '</think>',
        claude_extra_kwargs: Optional[Dict] = None,
        max_workers: Optional[int] = 32,
    ):
        super().__init__(path=path,
                         max_seq_len=max_seq_len,
                         query_per_second=query_per_second,
                         meta_template=meta_template,
                         retry=retry)
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError('Import anthropic failed. Please install it '
                              'with "pip install anthropic" and try again.')

        if key == 'ENV':
            key = os.getenv('ANTHROPIC_API_KEY')
            if not key:
                raise ValueError('ANTHROPIC_API_KEY must be set when key is '
                                 '"ENV".')

        base_url = self._resolve_base_url(base_url)
        client_kwargs = {'api_key': key}
        if base_url:
            client_kwargs['base_url'] = base_url
        if extra_headers is not None:
            client_kwargs['default_headers'] = extra_headers

        self.anthropic = Anthropic(**client_kwargs)
        self.model = path
        self.temperature = temperature
        if temperature is not None:
            # anthropic>=1.0 dropped temperature from messages.create, and
            # the API (2026-10-21) answers 400 to it, so it is never sent.
            self.logger.warning(
                'ClaudeSDK ignores temperature: the Anthropic SDK and API no '
                'longer accept it.')
        self.thinking = thinking
        self.base_url = base_url
        self.stream = stream
        self.think_tag = think_tag
        self.claude_extra_kwargs = claude_extra_kwargs
        self.max_workers = max_workers

    @staticmethod
    def _resolve_base_url(base_url: Optional[str] = None) -> Optional[str]:
        """Resolve Anthropic SDK base URL from explicit args or env vars."""
        return base_url or os.getenv('ANTHROPIC_BASE_URL')

    @staticmethod
    def _convert_role(role: str) -> str:
        """Convert OpenCompass or raw prompt roles to Anthropic roles."""
        if role not in ROLE_MAPPING:
            raise ValueError(f'Unsupported role: {role}')
        return ROLE_MAPPING[role]

    @staticmethod
    def _message_content(item: Dict) -> str:
        """Read content from OpenCompass or raw prompt message dicts."""
        if 'prompt' in item:
            return item['prompt']
        if 'content' in item:
            return item['content']
        raise KeyError(f'Message item missing prompt/content: {item}')

    @classmethod
    def _convert_prompt_list(
        cls,
        input: Union[PromptList, List[Dict]],
    ) -> Tuple[List[Dict], List[str]]:
        """Convert PromptList/raw messages to Anthropic message params."""
        messages = []
        system_prompts = []
        for item in input:
            if not isinstance(item, dict):
                raise TypeError(
                    f'Prompt item must be a dict, got {type(item)}')
            role = cls._convert_role(item['role'])
            content = cls._message_content(item)
            if role == 'system':
                system_prompts.append(content)
                continue
            messages.append({'role': role, 'content': content})
        return messages, system_prompts

    @staticmethod
    def _block_attr(block, name: str, default=None):
        """Read a value from an Anthropic SDK object or dict block."""
        if isinstance(block, dict):
            return block.get(name, default)
        return getattr(block, name, default)

    @staticmethod
    def _merge_thinking_and_text(thinking: str, text: str,
                                 think_tag: str) -> str:
        """Join Claude thinking content with final text when available."""
        if thinking:
            if text:
                return thinking + think_tag + text
            return thinking
        return text

    @classmethod
    def _parse_stream_response(cls, responses, think_tag: str) -> str:
        """Accumulate thinking/text deltas from a streaming response."""
        thinking_chunks = []
        text_chunks = []
        for event in responses:
            if isinstance(event, dict):
                delta = event.get('delta') or {}
                text = delta.get('text') if isinstance(delta, dict) else None
                thinking = (delta.get('thinking')
                            if isinstance(delta, dict) else None)
            else:
                delta = getattr(event, 'delta', None)
                text = getattr(delta, 'text', None)
                thinking = getattr(delta, 'thinking', None)

            if thinking:
                thinking_chunks.append(thinking)
            if text:
                text_chunks.append(text)
        return cls._merge_thinking_and_text(''.join(thinking_chunks),
                                            ''.join(text_chunks), think_tag)

    @classmethod
    def _parse_response(cls, responses, think_tag: str) -> str:
        """Extract thinking/text from a non-streaming Anthropic response."""
        thinking_chunks = []
        text_chunks = []
        for content in responses.content:
            content_type = cls._block_attr(content, 'type')
            if content_type == 'thinking':
                thinking = cls._block_attr(content, 'thinking')
                if thinking:
                    thinking_chunks.append(thinking)
            elif content_type == 'text':
                text = cls._block_attr(content, 'text')
                if text:
                    text_chunks.append(text)

        if thinking_chunks or text_chunks:
            return cls._merge_thinking_and_text(''.join(thinking_chunks),
                                                ''.join(text_chunks),
                                                think_tag)

        # If no text type content is found, return the first content
        # (backward compatibility).
        first_content = responses.content[0]
        return (cls._block_attr(first_content, 'text')
                or cls._block_attr(first_content, 'thinking') or '')

    def generate(
        self,
        inputs: List[PromptType],
        max_out_len: int = 512,
    ) -> List[str]:
        """Generate results given a list of inputs.

        Args:
            inputs (List[PromptType]): A list of strings or PromptDicts.
                The PromptDict should be organized in OpenCompass'
                API format.
            max_out_len (int): The maximum length of the output.

        Returns:
            List[str]: A list of generated strings.
        """
        if len(inputs) == 1:
            # Forget multi-thread for single inference.
            return [self._generate(inputs[0], max_out_len)]

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(
                tqdm(
                    executor.map(self._generate, inputs,
                                 [max_out_len] * len(inputs)),
                    total=len(inputs),
                    desc='Inferencing',
                ))
        return results

    def generate_results(self,
                         inputs: List[PromptType],
                         max_out_len: int = 512,
                         **kwargs) -> List:
        if len(inputs) == 1:
            return [self._generate_result(inputs[0], max_out_len)]
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            return list(
                tqdm(
                    executor.map(self._generate_result, inputs,
                                 [max_out_len] * len(inputs)),
                    total=len(inputs),
                    desc='Inferencing',
                ))

    def _generate(
        self,
        input: PromptType,
        max_out_len: int = 512,
    ) -> str:
        """Generate one output (legacy str interface)."""
        result = self._generate_result(input, max_out_len)
        if result.error is not None:
            from opencompass.utils.prediction import GenerationError
            raise GenerationError.from_error_dict(result.error)
        return result.to_legacy_text(self.think_tag)

    @classmethod
    def _extract_response_parts(cls, responses):
        """Return (reasoning_text, content_text) separately."""
        thinking_chunks = []
        text_chunks = []
        content = cls._block_attr(responses, 'content') or []
        for block in content:
            block_type = cls._block_attr(block, 'type')
            if block_type == 'thinking':
                thinking = cls._block_attr(block, 'thinking')
                if thinking:
                    thinking_chunks.append(thinking)
            elif block_type == 'text':
                text = cls._block_attr(block, 'text')
                if text:
                    text_chunks.append(text)
        if thinking_chunks or text_chunks:
            return ''.join(thinking_chunks), ''.join(text_chunks)
        # backward compatibility: fall back to first content block
        if content:
            first = content[0]
            return (cls._block_attr(first, 'thinking')
                    or '', cls._block_attr(first, 'text') or '')
        return '', ''

    @classmethod
    def _extract_stream_parts(cls, responses, timing_probe=None):
        """Accumulate thinking/text deltas plus usage/stop_reason/id."""
        import time as _time

        thinking_chunks = []
        text_chunks = []
        usage = {
            'input_tokens': None,
            'output_tokens': None,
            'reasoning_tokens': None,
            'content_tokens': None,
            'cached_input_tokens': None,
        }
        stop_reason = None
        response_id = None
        if timing_probe is not None and 'start_time' in timing_probe:
            start_time = timing_probe['start_time']
        else:
            start_time = _time.perf_counter()

        for event in responses:
            event_type = cls._block_attr(event, 'type')
            if event_type == 'message_start':
                message = cls._block_attr(event, 'message')
                response_id = cls._block_attr(message, 'id')
                msg_usage = cls._block_attr(message, 'usage')
                if msg_usage is not None:
                    input_tokens = cls._block_attr(msg_usage, 'input_tokens')
                    cache_creation = cls._block_attr(
                        msg_usage, 'cache_creation_input_tokens') or 0
                    cache_read = cls._block_attr(msg_usage,
                                                 'cache_read_input_tokens')
                    if input_tokens is not None:
                        usage['input_tokens'] = input_tokens + \
                            cache_creation + (cache_read or 0)
                    usage['cached_input_tokens'] = cache_read
                    out = cls._block_attr(msg_usage, 'output_tokens')
                    if out is not None:
                        usage['output_tokens'] = out
                continue
            if event_type == 'message_delta':
                delta = cls._block_attr(event, 'delta') or {}
                sr = cls._block_attr(delta, 'stop_reason')
                if sr is not None:
                    stop_reason = sr
                msg_usage = cls._block_attr(event, 'usage')
                if msg_usage is not None:
                    out = cls._block_attr(msg_usage, 'output_tokens')
                    if out is not None:
                        usage['output_tokens'] = out
                    input_tokens = cls._block_attr(msg_usage, 'input_tokens')
                    if input_tokens is not None and usage[
                            'input_tokens'] is None:
                        usage['input_tokens'] = input_tokens
                continue
            if event_type in ('content_block_delta', 'content_block_start'):
                delta = cls._block_attr(event, 'delta')
                if delta is None:
                    delta = cls._block_attr(event, 'content_block')
                thinking = cls._block_attr(delta, 'thinking')
                text = cls._block_attr(delta, 'text')
                if thinking:
                    if (timing_probe is not None
                            and 'ttft_ms' not in timing_probe):
                        timing_probe['ttft_ms'] = (_time.perf_counter() -
                                                   start_time) * 1000
                    thinking_chunks.append(thinking)
                if text:
                    if (timing_probe is not None
                            and 'ttft_ms' not in timing_probe):
                        timing_probe['ttft_ms'] = (_time.perf_counter() -
                                                   start_time) * 1000
                    text_chunks.append(text)
                continue
            # dict-style legacy event format
            if isinstance(event, dict):
                delta = event.get('delta') or {}
                text = delta.get('text') if isinstance(delta, dict) else None
                thinking = (delta.get('thinking')
                            if isinstance(delta, dict) else None)
                if thinking:
                    if (timing_probe is not None
                            and 'ttft_ms' not in timing_probe):
                        timing_probe['ttft_ms'] = (_time.perf_counter() -
                                                   start_time) * 1000
                    thinking_chunks.append(thinking)
                if text:
                    if (timing_probe is not None
                            and 'ttft_ms' not in timing_probe):
                        timing_probe['ttft_ms'] = (_time.perf_counter() -
                                                   start_time) * 1000
                    text_chunks.append(text)

        return (''.join(thinking_chunks), ''.join(text_chunks), usage,
                stop_reason, response_id)

    def _generate_result(
        self,
        input: PromptType,
        max_out_len: int = 512,
    ):
        import time

        from opencompass.utils.prediction import (GenerationResult,
                                                  build_error_dict,
                                                  classify_exception,
                                                  is_retryable_error,
                                                  normalize_finish_reason)

        assert isinstance(input, (str, list, PromptList))

        if isinstance(input, str):
            messages = [{'role': 'user', 'content': input}]
            system_prompts = []
        else:
            messages, system_prompts = self._convert_prompt_list(input)

        attempts = 0
        wall_start = time.perf_counter()
        last_exc = None
        last_status = None
        last_error_type = None
        last_message = None
        last_body = None
        latency_ms = None
        queue_ms = None

        while attempts < max(1, self.retry):
            attempts += 1
            queue_start = time.perf_counter()
            self.acquire()
            queue_ms = (time.perf_counter() - queue_start) * 1000
            t0 = time.perf_counter()
            try:
                api_params = {
                    'model': self.model,
                    'max_tokens': max_out_len,
                    'messages': messages,
                }
                if system_prompts:
                    api_params['system'] = '\n'.join(system_prompts)

                if self.thinking is not None:
                    api_params['thinking'] = self.thinking

                if self.stream:
                    api_params['stream'] = True

                if self.claude_extra_kwargs:
                    api_params.update(self.claude_extra_kwargs)

                responses = self.anthropic.messages.create(**api_params)
                ttft_ms = None

                if api_params.get('stream'):
                    timing_probe = {'start_time': t0}
                    (reasoning, content, usage, stop_raw,
                     response_id) = self._extract_stream_parts(
                         responses, timing_probe)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    ttft_ms = timing_probe.get('ttft_ms')
                    raw_response = {
                        'id':
                        response_id,
                        'model':
                        self.model,
                        'content': ([{
                            'type': 'thinking',
                            'thinking': reasoning
                        }] if reasoning else []) + ([{
                            'type': 'text',
                            'text': content
                        }] if content else []),
                        'usage':
                        usage,
                        'stop_reason':
                        stop_raw,
                    }
                else:
                    latency_ms = (time.perf_counter() - t0) * 1000
                    reasoning, content = self._extract_response_parts(
                        responses)
                    stop_raw = self._block_attr(responses, 'stop_reason')
                    response_id = self._block_attr(responses, 'id')
                    usage_obj = self._block_attr(responses, 'usage')
                    usage = {
                        'input_tokens': None,
                        'output_tokens': None,
                        'reasoning_tokens': None,
                        'content_tokens': None,
                        'cached_input_tokens': None,
                    }
                    if usage_obj is not None:
                        input_tokens = self._block_attr(
                            usage_obj, 'input_tokens')
                        cache_creation = self._block_attr(
                            usage_obj, 'cache_creation_input_tokens') or 0
                        cache_read = self._block_attr(
                            usage_obj, 'cache_read_input_tokens')
                        if input_tokens is not None:
                            usage['input_tokens'] = input_tokens + \
                                cache_creation + (cache_read or 0)
                        usage['cached_input_tokens'] = cache_read
                        usage['output_tokens'] = self._block_attr(
                            usage_obj, 'output_tokens')
                    raw_response = _response_to_dict(responses)

                if usage.get('output_tokens') is not None:
                    reasoning_tokens = usage.get('reasoning_tokens')
                    usage['content_tokens'] = (usage['output_tokens'] -
                                               reasoning_tokens
                                               if reasoning_tokens is not None
                                               else usage['output_tokens'])
                if all(usage[k] is None for k in usage):
                    usage = None

                return GenerationResult(
                    content=content,
                    reasoning=reasoning,
                    finish_reason=normalize_finish_reason(
                        'anthropic_messages', stop_raw),
                    finish_reason_raw=stop_raw,
                    usage=usage,
                    request_id=response_id,
                    timing={
                        'latency_ms':
                        round(latency_ms, 2),
                        'ttft_ms':
                        (round(ttft_ms, 2) if ttft_ms is not None else None),
                        'wall_ms':
                        round((time.perf_counter() - wall_start) * 1000, 2),
                        'queue_ms':
                        round(queue_ms, 2),
                        'attempts':
                        attempts,
                    },
                    raw_response=raw_response,
                    provider='anthropic_messages',
                    api_style='sdk',
                )
            except Exception as e:
                last_exc = e
                last_status = getattr(e, 'status_code', last_status)
                last_message = str(e)
                last_error_type = classify_exception(e,
                                                     status_code=last_status,
                                                     message=last_message)
                last_body = getattr(getattr(e, 'response', None), 'text', None)
                self.logger.error(e)
                if not is_retryable_error(last_error_type):
                    break
            finally:
                self.release()

        wall_ms = (time.perf_counter() - wall_start) * 1000
        error = build_error_dict(
            last_exc,
            error_type=last_error_type or 'unknown',
            message=last_message
            or (str(last_exc) if last_exc is not None else
                'Calling Claude API failed after retrying'),
            status_code=last_status,
            attempts=attempts,
            raw_body=last_body,
        )
        return GenerationResult(
            error=error,
            provider='anthropic_messages',
            api_style='sdk',
            timing=_client_timing(latency_ms, queue_ms, wall_ms, attempts),
        )
