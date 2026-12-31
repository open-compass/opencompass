import random
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union

import httpx

from opencompass.registry import MODELS
from opencompass.utils.prompt import PromptList

from .openai_api import (OAI_REASONING_MODEL_LIST, OPENAISDK_API_BASE, OpenAI,
                         _client_timing, _response_to_dict, set_proxy_cfg)

PromptType = Union[PromptList, str, List[Dict[str, Any]]]
RESPONSE_ROLE = {'system', 'user', 'assistant', 'developer'}
LOGPROBS_INCLUDE = 'message.output_text.logprobs'


@MODELS.register_module()
class OpenAISDKResponse(OpenAI):
    """OpenAI Responses API model wrapper.

    This class keeps the OpenCompass generation interface while calling
    ``client.responses.create`` underneath.

    Args:
        path (str): OpenAI model name.
        max_seq_len (int): Maximum input plus output token budget.
        query_per_second (int): Request rate limit.
        retry (int): Number of retries after API failures.
        key (str or List[str]): OpenAI API key(s), or ``'ENV'`` for
            ``OPENAI_API_KEY``.
        org (str or List[str], optional): OpenAI organization(s).
        meta_template (Dict, optional): OpenCompass API model meta template.
        openai_api_base (str or List[str]): SDK base URL, usually
            ``https://api.openai.com/v1/``.
        openai_proxy_url (str, optional): Optional HTTP proxy URL.
        mode (str): Input truncation mode, one of ``none``, ``front``,
            ``mid`` or ``rear``.
        logprobs (bool, optional): Whether to request output token logprobs.
        top_logprobs (int, optional): Number of top token logprobs to return.
        temperature (float, optional): Temperature override.
        tokenizer_path (str, optional): Tokenizer model or path.
        extra_body (Dict, optional): Extra body passed through the OpenAI SDK.
        http_client_cfg (Dict, optional): Extra ``httpx.Client`` kwargs.
        status_code_mappings (Dict, optional): Status-code fallback outputs.
        openai_extra_kwargs (Dict, optional): Direct ``responses.create``
            keyword arguments.
        response_kwargs (Dict, optional): Direct ``responses.create`` keyword
            arguments. Kept as an alias for ``openai_extra_kwargs``.
        stream (bool): Whether to call Responses API with ``stream=True``.
        timeout (int): Request timeout in seconds.
    """

    is_api: bool = True

    def __init__(
        self,
        path: str = 'gpt-4.1',
        max_seq_len: int = 16384,
        query_per_second: int = 1,
        rpm_verbose: bool = False,
        retry: int = 2,
        key: Union[str, List[str]] = 'ENV',
        org: Optional[Union[str, List[str]]] = None,
        meta_template: Optional[Dict] = None,
        openai_api_base: Union[str, List[str]] = OPENAISDK_API_BASE,
        openai_proxy_url: Optional[str] = None,
        mode: str = 'none',
        logprobs: Optional[bool] = False,
        top_logprobs: Optional[int] = None,
        temperature: Optional[float] = None,
        tokenizer_path: Optional[str] = None,
        extra_body: Optional[Dict] = None,
        verbose: bool = False,
        http_client_cfg: Optional[Dict] = None,
        status_code_mappings: Optional[Dict[int, str]] = None,
        think_tag: str = '</think>',
        max_workers: Optional[int] = None,
        openai_extra_kwargs: Optional[Dict] = None,
        response_kwargs: Optional[Dict] = None,
        stream: bool = False,
        timeout: int = 3600,
    ):
        super().__init__(
            path=path,
            max_seq_len=max_seq_len,
            query_per_second=query_per_second,
            rpm_verbose=rpm_verbose,
            retry=retry,
            key=key,
            org=org,
            meta_template=meta_template,
            openai_api_base=openai_api_base,
            openai_proxy_url=openai_proxy_url,
            mode=mode,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            temperature=temperature,
            tokenizer_path=tokenizer_path,
            extra_body=extra_body,
            verbose=verbose,
            think_tag=think_tag,
            max_workers=max_workers,
        )
        if isinstance(openai_api_base, list):
            self.openai_api_base = random.choice(openai_api_base)
        else:
            self.openai_api_base = openai_api_base

        self.http_client_cfg = dict(http_client_cfg or {})
        self.status_code_mappings = dict(status_code_mappings or {})
        self.openai_extra_kwargs = dict(response_kwargs or {})
        if openai_extra_kwargs:
            self.openai_extra_kwargs.update(openai_extra_kwargs)
        # Backward-compatible alias for configs using the first implementation.
        self.response_kwargs = self.openai_extra_kwargs
        self.stream = stream
        self.timeout = timeout
        self.openai_client = self._create_fresh_client()
        if self.verbose:
            self.logger.info(f'Used openai_client: {self.openai_client}')

    def _create_fresh_client(self):
        """Create an OpenAI SDK client for the Responses API."""
        from openai import OpenAI as OpenAIClient

        current_key = self._next_valid_key()
        http_client_cfg = self.http_client_cfg.copy()
        set_proxy_cfg(http_client_cfg, self.proxy_url)
        limits = httpx.Limits(max_keepalive_connections=2048,
                              max_connections=4096)
        http_client = httpx.Client(
            **http_client_cfg,
            timeout=httpx.Timeout(self.timeout),
            limits=limits,
        )
        return OpenAIClient(base_url=self.openai_api_base,
                            api_key=current_key,
                            http_client=http_client)

    def generate_results(self,
                         inputs: List[PromptType],
                         max_out_len: int = 512,
                         temperature: float = 0.7,
                         **kwargs) -> List:
        from concurrent.futures import ThreadPoolExecutor

        from tqdm import tqdm

        if self.temperature is not None:
            temperature = self.temperature
        if len(inputs) == 1:
            return [self._generate_result(inputs[0], max_out_len, temperature)]
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            return list(
                tqdm(
                    executor.map(
                        self._generate_result,
                        inputs,
                        [max_out_len] * len(inputs),
                        [temperature] * len(inputs),
                    ),
                    total=len(inputs),
                    desc='Inferencing',
                ))

    def _generate(
        self,
        input: PromptType,
        max_out_len: int,
        temperature: float,
    ) -> str:
        result = self._generate_result(input, max_out_len, temperature)
        if result.error is not None:
            from opencompass.utils.prediction import GenerationError
            raise GenerationError.from_error_dict(result.error)
        return result.to_legacy_text(self.think_tag)

    @staticmethod
    def _extract_response_usage(usage: Any) -> Optional[dict]:
        if usage is None:
            return None
        input_tokens = OpenAISDKResponse._get_value(usage, 'input_tokens')
        output_tokens = OpenAISDKResponse._get_value(usage, 'output_tokens')
        if input_tokens is None and output_tokens is None:
            return None
        out_details = OpenAISDKResponse._get_value(usage,
                                                   'output_tokens_details')
        reasoning = OpenAISDKResponse._get_value(
            out_details,
            'reasoning_tokens') if out_details is not None else None
        in_details = OpenAISDKResponse._get_value(usage,
                                                  'input_tokens_details')
        cached = OpenAISDKResponse._get_value(
            in_details, 'cached_tokens') if in_details is not None else None
        content = None
        if output_tokens is not None:
            content = (output_tokens -
                       reasoning if reasoning is not None else output_tokens)
        return {
            'input_tokens': input_tokens,
            'output_tokens': output_tokens,
            'reasoning_tokens': reasoning,
            'content_tokens': content,
            'cached_input_tokens': cached,
        }

    def _extract_response_parts(self, response: Any):
        """Return (reasoning_text, message_text) separately."""
        reasoning_text, message_text = self._extract_output_items(response)
        output_text = self._get_value(response, 'output_text')
        if not message_text and isinstance(output_text, str):
            message_text = output_text
        return reasoning_text, message_text

    def _has_output_item_type(self, response: Any, item_type: str) -> bool:
        output = self._get_value(response, 'output', []) or []
        for item in output:
            if self._get_value(item, 'type') == item_type:
                return True
        return False

    def _has_refusal(self, response: Any) -> bool:
        output = self._get_value(response, 'output', []) or []
        for item in output:
            content = self._get_value(item, 'content', []) or []
            if isinstance(content, list):
                for part in content:
                    if self._get_value(part, 'type') == 'refusal':
                        return True
            if self._get_value(item, 'type') == 'refusal':
                return True
        return False

    def _generate_result(
        self,
        input: PromptType,
        max_out_len: int,
        temperature: float,
    ):
        import time

        from openai import APIStatusError, BadRequestError

        from opencompass.utils.prediction import (GenerationResult,
                                                  build_error_dict,
                                                  classify_exception,
                                                  is_retryable_error,
                                                  normalize_finish_reason)

        assert isinstance(input, (str, list, PromptList))

        messages, max_out_len = self._preprocess_messages(
            input, max_out_len, self.max_seq_len, self.mode,
            self.get_token_len)

        query_data = self._build_query_data(messages, max_out_len,
                                            self.temperature)

        attempts = 0
        wall_start = time.perf_counter()
        last_exc = None
        last_status = None
        last_body = None
        last_error_type = None
        last_message = None
        latency_ms = None
        queue_ms = None
        ttft_ms = None

        while attempts < max(1, self.retry):
            attempts += 1
            queue_start = time.perf_counter()
            self.acquire()
            queue_ms = (time.perf_counter() - queue_start) * 1000
            t0 = time.perf_counter()
            try:
                if self.verbose:
                    self.logger.info('Start calling OpenAI Responses API')
                response = self.openai_client.responses.create(
                    **query_data, timeout=self.timeout)
                if self.verbose:
                    self.logger.info(
                        'Successfully get response from OpenAI Responses API '
                        'with query: %s', query_data)
                    try:
                        self.logger.info(response)
                    except Exception:
                        pass

                if self.stream:
                    timing_probe = {'start_time': t0}
                    reasoning_text, message_text, final_response = (
                        self._extract_stream_parts(response, timing_probe))
                    latency_ms = (time.perf_counter() - t0) * 1000
                    ttft_ms = timing_probe.get('ttft_ms')
                    if final_response is not None:
                        response = final_response
                    text_present = bool(reasoning_text or message_text)
                    response_for_meta = response
                else:
                    reasoning_text, message_text = (
                        self._extract_response_parts(response))
                    latency_ms = (time.perf_counter() - t0) * 1000
                    text_present = bool(reasoning_text or message_text)
                    response_for_meta = response

                usage_block = self._extract_response_usage(
                    self._get_value(response_for_meta, 'usage'))
                request_id = self._get_value(response_for_meta, 'id')

                incomplete_reason = self._get_nested_value(
                    response_for_meta, 'incomplete_details', 'reason')
                status = self._get_value(response_for_meta, 'status')
                if incomplete_reason is not None:
                    finish_raw = incomplete_reason
                elif status is not None:
                    finish_raw = status
                else:
                    finish_raw = None
                finish_norm = normalize_finish_reason('openai_responses',
                                                      finish_raw)
                if self._has_refusal(response_for_meta):
                    finish_norm = 'refusal'
                elif finish_norm is None and self._has_output_item_type(
                        response_for_meta, 'function_call'):
                    finish_norm = 'tool_call'

                common = dict(
                    finish_reason=finish_norm,
                    finish_reason_raw=finish_raw,
                    usage=usage_block,
                    request_id=request_id,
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
                    raw_response=dict(
                        _response_to_dict(response_for_meta) or {}),
                    provider='openai_responses',
                    api_style='sdk',
                )

                if text_present:
                    return GenerationResult(content=message_text,
                                            reasoning=reasoning_text,
                                            **common)

                if incomplete_reason == 'content_filter':
                    self.logger.info('Response is filtered by content_filter.')
                    return GenerationResult(content='', **common)

                error = self._get_value(response_for_meta, 'error')
                if error:
                    self.logger.error('Responses API returned error: %s',
                                      error)
                    last_error_type = classify_exception(RuntimeError(
                        str(error)),
                                                         message=str(error))
                    last_message = str(error)
                    last_exc = RuntimeError(str(error))
                    continue

                if status == 'completed':
                    self.logger.info(
                        'Server does not return any content and response '
                        'status is <completed>, the input query is: %s',
                        query_data)
                    return GenerationResult(content='', **common)

                self.logger.error(
                    'Failed to extract content from the response. Please '
                    'check the API response for detail information. API '
                    'response: %s', response_for_meta)
                last_error_type = 'empty_response'
                last_message = 'Empty response from Responses API'
                last_exc = RuntimeError(last_message)
                continue
            except (BadRequestError, APIStatusError) as e:
                status_code = getattr(e, 'status_code', None)
                last_exc = e
                last_status = status_code
                last_message = str(e)
                last_body = getattr(getattr(e, 'response', None), 'text', None)
                if (status_code is not None
                        and status_code in self.status_code_mappings):
                    error_message = self.status_code_mappings[status_code]
                    self.logger.error(
                        f'error occurs at {self.openai_api_base}')
                    self.logger.info(f'Status Code: {status_code}, \n'
                                     f'Original Error Message: {e}, \n'
                                     f'Return Message: {error_message} ')
                    return GenerationResult(
                        content=error_message,
                        finish_reason='content_filter',
                        finish_reason_raw=str(status_code),
                        timing=_client_timing(
                            None, queue_ms,
                            (time.perf_counter() - wall_start) * 1000,
                            attempts),
                        provider='openai_responses',
                        api_style='sdk',
                        extra={'mapped_status_code': status_code},
                    )
                last_error_type = classify_exception(e,
                                                     status_code=status_code,
                                                     message=str(e))
                self.logger.error(f'error occurs at {self.openai_api_base}')
                self.logger.error(e)
                if not is_retryable_error(last_error_type):
                    break
            except Exception as e:
                last_exc = e
                last_status = getattr(e, 'status_code', last_status)
                last_message = str(e)
                last_error_type = classify_exception(e,
                                                     status_code=last_status,
                                                     message=last_message)
                self.logger.error(f'error occurs at {self.openai_api_base}')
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
                'Calling OpenAI Responses API failed after retrying'),
            status_code=last_status,
            attempts=attempts,
            raw_body=last_body,
        )
        return GenerationResult(
            error=error,
            provider='openai_responses',
            api_style='sdk',
            timing=_client_timing(latency_ms, queue_ms, wall_ms, attempts),
        )

    def _preprocess_messages(
        self,
        input: PromptType,
        max_out_len: int,
        max_seq_len: int,
        mode: str,
        get_token_len_func,
    ) -> Tuple[List[Dict[str, Any]], Optional[int]]:
        """Preprocess input and additionally support Responses-only roles."""
        if self._is_response_message_list(input):
            return self._preprocess_response_messages(input, max_out_len,
                                                      max_seq_len, mode,
                                                      get_token_len_func)
        return super()._preprocess_messages(input, max_out_len, max_seq_len,
                                            mode, get_token_len_func)

    def _preprocess_response_messages(
        self,
        input: List[Dict[str, Any]],
        max_out_len: int,
        max_seq_len: int,
        mode: str,
        get_token_len_func,
    ) -> Tuple[List[Dict[str, Any]], Optional[int]]:
        messages = [message.copy() for message in input]
        input_len = sum(
            self._content_token_len(message.get(
                'content', ''), get_token_len_func) for message in messages)

        if mode == 'none' and input_len > max_seq_len:
            raise ValueError(
                f'Input length ({input_len}) exceeds max_seq_len '
                f'({max_seq_len}) and mode is set to "none". Please either '
                f'change the mode or increase the max_seq_len.')

        if mode != 'none':
            trim_length = max_seq_len - 100
            if max_out_len is not None:
                trim_length -= max_out_len
            for message in messages:
                message['content'] = self._trim_response_content(
                    message.get('content', ''), trim_length, mode)
            input_len = sum(
                self._content_token_len(message.get('content', ''),
                                        get_token_len_func)
                for message in messages)

        if max_out_len is not None:
            original_max_out_len = max_out_len
            max_out_len = min(max_out_len, max_seq_len - input_len - 100)
            if max_out_len <= 0:
                raise ValueError(
                    f'max_out_len ({max_out_len}) is less than or equal to 0. '
                    f'This may be due to input length ({input_len}) being too '
                    f'close to max_seq_len ({max_seq_len}). Please increase '
                    f'max_seq_len or use a truncation mode other than "none".')
            if max_out_len < original_max_out_len:
                self.logger.warning(
                    f'max_out_len was truncated from {original_max_out_len} '
                    f'to {max_out_len} due to input length')

        return messages, max_out_len

    def _build_query_data(
        self,
        messages: List[Dict[str, Any]],
        max_out_len: Optional[int],
        temperature: Optional[float],
    ) -> Dict[str, Any]:
        query_data = dict(
            model=self.path,
            input=self._messages_to_response_input(messages),
        )
        if max_out_len is not None:
            query_data['max_output_tokens'] = max_out_len
        if temperature is not None:
            query_data['temperature'] = temperature
        if self.extra_body:
            query_data['extra_body'] = self.extra_body
        if self.openai_extra_kwargs:
            query_data.update(deepcopy(self.openai_extra_kwargs))
        self._maybe_request_reasoning_summary(query_data)
        if self.logprobs:
            self._append_include(query_data, LOGPROBS_INCLUDE)
        if self.top_logprobs is not None and 'top_logprobs' not in query_data:
            query_data['top_logprobs'] = self.top_logprobs
        query_data['stream'] = self.stream
        return query_data

    def _is_reasoning_model(self) -> bool:
        return any(model in self.path for model in OAI_REASONING_MODEL_LIST)

    def _maybe_request_reasoning_summary(self, query_data: Dict[str,
                                                                Any]) -> None:
        """Ask reasoning models for readable summaries when supported."""
        if not self._is_reasoning_model():
            return

        reasoning = query_data.get('reasoning')
        if reasoning is None:
            query_data['reasoning'] = {'summary': 'auto'}
        elif isinstance(reasoning, dict):
            reasoning = reasoning.copy()
            reasoning.setdefault('summary', 'auto')
            query_data['reasoning'] = reasoning

    def _messages_to_response_input(self, messages: List[Dict[str,
                                                              Any]]) -> List:
        """Convert OpenCompass chat messages into Responses API input."""
        response_input = []
        for message in messages:
            response_input.append(message.copy())
        return response_input

    def _is_response_message_list(self, input: Any) -> bool:
        return isinstance(input, list) and len(input) > 0 and all(
            isinstance(item, dict) and item.get('role') in RESPONSE_ROLE
            and 'content' in item for item in input)

    def _content_token_len(self, content: Any, get_token_len_func) -> int:
        if isinstance(content, str):
            return get_token_len_func(content)
        if isinstance(content, list):
            total = 0
            for part in content:
                if isinstance(part, str):
                    total += get_token_len_func(part)
                elif isinstance(part, dict):
                    text = part.get('text')
                    if isinstance(text, str):
                        total += get_token_len_func(text)
            return total
        return 0

    def _trim_response_content(self, content: Any, num_token: int,
                               mode: str) -> Any:
        if isinstance(content, str):
            return self._bin_trim(content, num_token, mode)
        if isinstance(content, list):
            trimmed_content = []
            for part in content:
                if isinstance(part, dict):
                    trimmed_part = part.copy()
                    text = trimmed_part.get('text')
                    if isinstance(text, str):
                        trimmed_part['text'] = self._bin_trim(
                            text, num_token, mode)
                    trimmed_content.append(trimmed_part)
                else:
                    trimmed_content.append(part)
            return trimmed_content
        return content

    @staticmethod
    def _append_include(query_data: Dict[str, Any], include: str) -> None:
        existing_include = query_data.get('include')
        if existing_include is None:
            query_data['include'] = [include]
        elif isinstance(existing_include, str):
            if existing_include != include:
                query_data['include'] = [existing_include, include]
        else:
            include_values = list(existing_include)
            if include not in include_values:
                include_values.append(include)
            query_data['include'] = include_values

    def _extract_response_text(self, response: Any) -> str:
        """Extract final answer text from a Responses API response object."""
        output_text = self._get_value(response, 'output_text')

        reasoning_text, message_text = self._extract_output_items(response)
        if not message_text and isinstance(output_text, str):
            message_text = output_text

        if reasoning_text:
            if message_text:
                return reasoning_text + self.think_tag + message_text
            return reasoning_text
        return message_text

    def _extract_stream_parts(
            self,
            stream: Any,
            timing_probe: Optional[Dict[str,
                                        Any]] = None) -> Tuple[str, str, Any]:
        """Collect reasoning/text parts from a Responses API event stream."""
        import time

        reasoning_content_chunks = []
        reasoning_summary_chunks = []
        reasoning_item_chunks = []
        message_chunks = []
        final_response = None
        start_time = time.perf_counter()
        if timing_probe is None:
            timing_probe = {}
        probe_start = timing_probe.get('start_time', start_time)

        def mark_first_token():
            if 'ttft_ms' not in timing_probe:
                timing_probe['ttft_ms'] = (time.perf_counter() -
                                           probe_start) * 1000

        for event in stream:
            event_type = self._get_value(event, 'type')

            if event_type in {
                    'response.output_text.delta',
                    'response.refusal.delta',
            }:
                delta = self._get_value(event, 'delta')
                if isinstance(delta, str) and delta:
                    mark_first_token()
                    message_chunks.append(delta)
                continue

            if event_type == 'response.reasoning_text.delta':
                delta = self._get_value(event, 'delta')
                if isinstance(delta, str) and delta:
                    mark_first_token()
                    reasoning_content_chunks.append(delta)
                continue

            if event_type == 'response.reasoning_summary_text.delta':
                delta = self._get_value(event, 'delta')
                if isinstance(delta, str) and delta:
                    mark_first_token()
                    reasoning_summary_chunks.append(delta)
                continue

            if event_type in {
                    'response.output_text.done',
                    'response.refusal.done',
            } and not message_chunks:
                text = self._get_value(event, 'text')
                if text is None:
                    text = self._get_value(event, 'refusal')
                if isinstance(text, str) and text:
                    mark_first_token()
                    message_chunks.append(text)
                continue

            if (event_type == 'response.reasoning_text.done'
                    and not reasoning_content_chunks):
                text = self._get_value(event, 'text')
                if isinstance(text, str) and text:
                    mark_first_token()
                    reasoning_content_chunks.append(text)
                continue

            if (event_type == 'response.reasoning_summary_text.done'
                    and not reasoning_summary_chunks):
                text = self._get_value(event, 'text')
                if isinstance(text, str) and text:
                    mark_first_token()
                    reasoning_summary_chunks.append(text)
                continue

            if (event_type == 'response.output_item.done'
                    and not message_chunks):
                item = self._get_value(event, 'item')
                item_type = self._get_value(item, 'type')
                if item_type == 'message':
                    chunks = self._extract_content_text(item)
                    if chunks:
                        mark_first_token()
                    message_chunks.extend(chunks)
                elif item_type == 'reasoning':
                    chunks = self._extract_reasoning_text(item)
                    if chunks:
                        mark_first_token()
                    reasoning_item_chunks.extend(chunks)
                continue

            if event_type in {
                    'response.completed',
                    'response.incomplete',
                    'response.failed',
            }:
                final_response = self._get_value(event, 'response')

        reasoning_text = ''.join(reasoning_content_chunks)
        if not reasoning_text:
            reasoning_text = ''.join(reasoning_item_chunks)
        if not reasoning_text:
            reasoning_text = ''.join(reasoning_summary_chunks)
        message_text = ''.join(message_chunks)

        if final_response is not None and (not reasoning_text
                                           and not message_text):
            reasoning_text, message_text = self._extract_response_parts(
                final_response)
        return reasoning_text, message_text, final_response

    def _extract_stream_response(self, stream: Any) -> Tuple[str, Any]:
        """Collect final text from a Responses API event stream."""
        reasoning_text, message_text, final_response = \
            self._extract_stream_parts(stream)
        if reasoning_text:
            if message_text:
                return reasoning_text + self.think_tag + message_text, \
                    final_response
            return reasoning_text, final_response
        if message_text:
            return message_text, final_response
        if final_response is not None:
            return self._extract_response_text(final_response), final_response
        return '', final_response

    def _extract_output_items(self, response: Any) -> Tuple[str, str]:
        output = self._get_value(response, 'output', []) or []
        reasoning_chunks = []
        message_chunks = []

        for item in output:
            item_type = self._get_value(item, 'type')
            if item_type == 'message':
                message_chunks.extend(self._extract_content_text(item))
            elif item_type == 'reasoning':
                reasoning_chunks.extend(self._extract_reasoning_text(item))

        return ''.join(reasoning_chunks), ''.join(message_chunks)

    def _extract_content_text(self, item: Any) -> List[str]:
        content = self._get_value(item, 'content', []) or []
        if isinstance(content, str):
            return [content]

        chunks = []
        for part in content:
            part_type = self._get_value(part, 'type')
            text = self._get_value(part, 'text')
            if isinstance(text, str) and part_type in {
                    'output_text',
                    'text',
                    None,
            }:
                chunks.append(text)
        return chunks

    def _extract_reasoning_text(self, item: Any) -> List[str]:
        content_chunks = self._extract_reasoning_field_text(item, 'content')
        if content_chunks:
            return content_chunks
        return self._extract_reasoning_field_text(item, 'summary')

    def _extract_reasoning_field_text(self, item: Any,
                                      field: str) -> List[str]:
        chunks = []
        value = self._get_value(item, field, []) or []
        if isinstance(value, str):
            return [value]
        for part in value:
            text = self._get_value(part, 'text')
            if isinstance(text, str):
                chunks.append(text)
        return chunks

    def _get_nested_value(self, obj: Any, *keys: str) -> Any:
        value = obj
        for key in keys:
            value = self._get_value(value, key)
            if value is None:
                return None
        return value

    @staticmethod
    def _get_value(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)
