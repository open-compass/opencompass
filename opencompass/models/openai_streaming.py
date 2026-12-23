from __future__ import annotations

import time
from typing import Dict, List, Optional

from opencompass.registry import MODELS
from opencompass.utils.prompt import PromptList

from .openai_api import (OAI_REASONING_MODEL_LIST, OPENAISDK_API_BASE,
                         OpenAISDK, PromptType, _extract_reasoning_content,
                         _get_field)


@MODELS.register_module()
class OpenAISDKStreaming(OpenAISDK):
    """OpenAI SDK with streaming support for real-time token generation.

    This class extends OpenAISDK to support streaming responses where tokens
    are generated and returned as they become available, rather than waiting
    for the complete response.

    Args:
        stream (bool): Whether to enable streaming mode. Defaults to True.
        stream_chunk_size (int): Size of chunks for streaming. Defaults to 1.
        All other args are inherited from OpenAISDK.
    """

    def __init__(self,
                 path: str = 'gpt-3.5-turbo',
                 max_seq_len: int = 16384,
                 query_per_second: int = 1,
                 rpm_verbose: bool = False,
                 retry: int = 2,
                 key: str = 'ENV',
                 org: str | List[str] | None = None,
                 meta_template: Dict | None = None,
                 openai_api_base: str | List[str] = OPENAISDK_API_BASE,
                 openai_proxy_url: Optional[str] = None,
                 mode: str = 'none',
                 logprobs: bool | None = False,
                 top_logprobs: int | None = None,
                 temperature: float | None = None,
                 tokenizer_path: str | None = None,
                 extra_body: Dict | None = None,
                 verbose: bool = False,
                 http_client_cfg: dict = {},
                 status_code_mappings: dict = {},
                 think_tag: str = '</think>',
                 openai_extra_kwargs: Dict | None = None,
                 stream: bool = True,
                 stream_chunk_size: int = 1,
                 timeout: int = 3600,
                 finish_reason_confirm: bool = True,
                 max_workers: Optional[int] = None,
                 image_format: str | None = None,
                 image_min_edge: int | None = None):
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
            http_client_cfg=http_client_cfg,
            status_code_mappings=status_code_mappings,
            think_tag=think_tag,
            openai_extra_kwargs=openai_extra_kwargs,
            max_workers=max_workers,
            image_format=image_format,
            image_min_edge=image_min_edge,
        )

        self.stream = stream
        self.stream_chunk_size = stream_chunk_size
        self.timeout = timeout
        self.finish_reason_confirm = finish_reason_confirm

    def _generate(
        self,
        input: PromptType,
        max_out_len: int,
        temperature: float,
    ) -> str:
        """Generate one output (legacy str interface)."""
        result = self._generate_result(input, max_out_len, temperature)
        if result.error is not None:
            from opencompass.utils.prediction import GenerationError
            raise GenerationError.from_error_dict(result.error)
        return result.to_legacy_text(self.think_tag)

    def _generate_result(
        self,
        input: PromptType,
        max_out_len: int,
        temperature: float,
    ):
        """Stream one request and return a structured ``GenerationResult``.

        The v2 inference path calls ``generate_results`` which dispatches
        here, so streaming has to be implemented at this level as well
        (the legacy ``_generate`` override alone is not enough).
        """
        if not self.stream:
            return super()._generate_result(input, max_out_len, temperature)

        from openai import APIStatusError, BadRequestError

        from opencompass.utils.prediction import (GenerationResult,
                                                  build_error_dict,
                                                  classify_exception,
                                                  is_retryable_error,
                                                  normalize_finish_reason)

        from .openai_api import (_client_timing, _extract_chat_usage,
                                 _response_to_dict)

        assert isinstance(input, (str, list, PromptList))

        messages, max_out_len = self._preprocess_messages(
            input, max_out_len, self.max_seq_len, self.mode,
            self.get_token_len)
        messages = self._messages_to_chat_completions(messages)

        attempts = 0
        wall_start = time.perf_counter()
        last_exc = None
        last_status = None
        last_body = None
        last_error_type = None
        last_message = None
        latency_ms = None
        queue_ms = None

        while attempts < max(1, self.retry):
            attempts += 1
            if any(model in self.path for model in OAI_REASONING_MODEL_LIST):
                self.logger.warning(
                    f"'max_token' is unsupported for model {self.path}")
                self.logger.warning(
                    f'We use max_out_len: {max_out_len} for this query')
                query_data = dict(
                    model=self.path,
                    max_completion_tokens=max_out_len,
                    n=1,
                    messages=messages,
                    extra_body=self.extra_body,
                    stream=True,
                )
            else:
                query_data = dict(
                    model=self.path,
                    max_tokens=max_out_len,
                    n=1,
                    temperature=self.temperature
                    if self.temperature is not None else temperature,
                    messages=messages,
                    extra_body=self.extra_body,
                    stream=True,
                )

            if self.openai_extra_kwargs:
                query_data.update(self.openai_extra_kwargs)
            if 'stream_options' not in query_data:
                query_data['stream_options'] = {'include_usage': True}

            queue_start = time.perf_counter()
            self.acquire()
            queue_ms = (time.perf_counter() - queue_start) * 1000
            t0 = time.perf_counter()
            stream = None
            try:
                if self.verbose:
                    self.logger.info(
                        'Start calling OpenAI API with streaming enabled')
                try:
                    stream = self.openai_client.chat.completions.create(
                        **query_data, timeout=self.timeout)
                except BadRequestError as e:
                    # Some OpenAI-compatible servers do not support
                    # stream_options; retry once without it.
                    if 'stream_options' in query_data and \
                            'stream_options' in str(e):
                        query_data.pop('stream_options', None)
                        stream = self.openai_client.chat.completions.create(
                            **query_data, timeout=self.timeout)
                    else:
                        raise

                content_chunks = []
                reasoning_chunks = []
                finish_raw = None
                refusal = False
                usage_obj = None
                request_id = None
                chunk_count = 0
                first_token_time = None
                stream_start = time.time()
                try:
                    for chunk in stream:
                        chunk_count += 1
                        if request_id is None:
                            request_id = _get_field(chunk, 'id')
                        chunk_usage = _get_field(chunk, 'usage')
                        if chunk_usage is not None:
                            usage_obj = chunk_usage
                        current_time = time.time()
                        if current_time - stream_start > self.timeout:
                            self.logger.warning(
                                f'Streaming timeout after '
                                f'{current_time - stream_start:.1f}s, '
                                f'chunks processed: {chunk_count}')
                            break
                        choices = _get_field(chunk, 'choices') or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = _get_field(choice, 'delta')
                        chunk_reasoning = _extract_reasoning_content(delta)
                        if chunk_reasoning:
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                            reasoning_chunks.append(chunk_reasoning)
                            if self.verbose:
                                print(chunk_reasoning, end='', flush=True)
                        chunk_content = _get_field(delta, 'content')
                        if isinstance(chunk_content, str) and chunk_content:
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                            content_chunks.append(chunk_content)
                            if self.verbose:
                                print(chunk_content, end='', flush=True)
                        if _get_field(delta, 'refusal'):
                            refusal = True
                        fr = _get_field(choice, 'finish_reason')
                        if fr is not None:
                            finish_raw = fr
                finally:
                    try:
                        if stream is not None and hasattr(stream, 'close'):
                            stream.close()
                    except Exception:
                        pass

                latency_ms = (time.perf_counter() - t0) * 1000
                wall_ms = (time.perf_counter() - wall_start) * 1000
                if self.verbose:
                    print()

                if self.finish_reason_confirm and finish_raw is None:
                    raise RuntimeError(
                        'Streaming ended without finish_reason (truncated).')

                content = ''.join(content_chunks)
                reasoning = ''.join(reasoning_chunks)
                finish_norm = normalize_finish_reason('openai_chat',
                                                      finish_raw)
                if refusal:
                    finish_norm = 'refusal'
                usage_block = _extract_chat_usage(usage_obj)
                raw_cost = (_get_field(usage_obj, 'cost')
                            if usage_obj is not None else None)
                ttft_ms = ((first_token_time - t0) *
                           1000 if first_token_time is not None else None)
                timing = _client_timing(latency_ms, queue_ms, wall_ms,
                                        attempts)
                timing['ttft_ms'] = (round(ttft_ms, 2)
                                     if ttft_ms is not None else None)
                raw_response = {
                    'id':
                    request_id,
                    'model':
                    self.path,
                    'stream':
                    True,
                    'chunk_count':
                    chunk_count,
                    'choices': [{
                        'index': 0,
                        'message': {
                            'role': 'assistant',
                            'content': content,
                            'reasoning_content': reasoning,
                        },
                        'finish_reason': finish_raw,
                    }],
                    'usage':
                    _response_to_dict(usage_obj),
                }
                common = dict(
                    finish_reason=finish_norm,
                    finish_reason_raw=finish_raw,
                    usage=usage_block,
                    request_id=request_id,
                    timing=timing,
                    raw_cost=raw_cost,
                    raw_response=raw_response,
                    provider='openai_chat',
                    api_style='sdk',
                )

                if not content and not reasoning:
                    if finish_raw in ('stop', 'content_filter'):
                        return GenerationResult(content='', **common)
                    last_error_type = 'empty_response'
                    last_message = 'Empty response from API'
                    last_exc = RuntimeError(last_message)
                    self.logger.error(
                        'Failed to extract content from the streamed '
                        'response. finish_reason=%s', finish_raw)
                    continue

                return GenerationResult(content=content,
                                        reasoning=reasoning,
                                        **common)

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
                    return GenerationResult(
                        content=error_message,
                        finish_reason='content_filter',
                        finish_reason_raw=str(status_code),
                        request_id=None,
                        timing=_client_timing(
                            latency_ms, queue_ms,
                            (time.perf_counter() - wall_start) * 1000,
                            attempts),
                        provider='openai_chat',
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
                'Calling OpenAI API failed after retrying'),
            status_code=last_status,
            attempts=attempts,
            raw_body=last_body,
        )
        return GenerationResult(
            error=error,
            provider='openai_chat',
            api_style='sdk',
            timing=_client_timing(latency_ms, queue_ms, wall_ms, attempts),
        )

    def _handle_stream_response(self, response_stream, thread_id=None) -> str:
        """Handle streaming response and collect all chunks into final
        response.

        Args:
            response_stream: The streaming response from OpenAI API
            thread_id: Optional thread ID for logging

        Returns:
            str: Complete generated text from all chunks
        """
        finish_reason = None
        completion_chunks = []
        reasoning_content = ''
        chunk_count = 0
        start_time = time.time()

        def log_with_thread(message, level='info'):
            if thread_id:
                message = f'[Thread {thread_id}] {message}'
            getattr(self.logger, level)(message)

        try:
            if self.verbose:
                log_with_thread('Starting to process streaming response')

            for chunk in response_stream:
                chunk_count += 1
                current_time = time.time()

                # Add timeout check for stuck streams
                if current_time - start_time > self.timeout:
                    log_with_thread(
                        f'Streaming timeout after '
                        f'{current_time - start_time:.1f}s, '
                        f'chunks processed: {chunk_count}', 'warning')
                    break

                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta

                # Handle reasoning content if present
                chunk_reasoning = _extract_reasoning_content(delta)
                if chunk_reasoning:
                    reasoning_content += chunk_reasoning
                    if self.verbose:
                        # Print streaming output in real-time with complete
                        # content
                        print(chunk_reasoning, end='', flush=True)

                # Handle regular content
                if delta.content:
                    completion_chunks.append(delta.content)
                    if self.verbose:
                        # Print streaming output in real-time with complete
                        # content
                        print(delta.content, end='', flush=True)

                # Check if streaming is finished
                if chunk.choices[0].finish_reason is not None:
                    finish_reason = chunk.choices[0].finish_reason
                    if self.verbose:
                        print()  # Add newline after streaming complete
                        elapsed = current_time - start_time
                        log_with_thread(
                            f'Streaming finished with reason: '
                            f'{chunk.choices[0].finish_reason}, '
                            f'chunks: {chunk_count}, elapsed: {elapsed:.1f}s')
                    break

        except Exception as e:
            elapsed = time.time() - start_time
            log_with_thread(
                f'Error during streaming after {elapsed:.1f}s, '
                f'chunks: {chunk_count}: {e}', 'error')
            import traceback
            log_with_thread(
                f'Streaming error traceback: {traceback.format_exc()}',
                'error')

            # Return whatever we've collected so far
            if not completion_chunks and not reasoning_content:
                raise  # Re-raise if we got nothing
        finally:
            # Ensure we close the stream
            try:
                if hasattr(response_stream, 'close'):
                    response_stream.close()
            except Exception:
                pass

        # Combine reasoning content and regular content
        complete_content = ''.join(completion_chunks)

        if self.finish_reason_confirm:
            if finish_reason is None:
                elapsed = time.time() - start_time
                log_with_thread(
                    f'Stream ended without finish_reason (truncated). '
                    f'elapsed={elapsed:.1f}s chunks={chunk_count} '
                    f'content_len={sum(len(x) for x in completion_chunks)} '
                    f'reasoning_len={len(reasoning_content)}',
                    'error',
                )
                raise RuntimeError(
                    'Streaming ended without finish_reason (truncated).')

        if self.verbose:
            log_with_thread(f'Stream processing complete. Content length: '
                            f'{len(complete_content)}, '
                            f'Reasoning length: {len(reasoning_content)}')

        if reasoning_content:
            if self.verbose:
                log_with_thread(
                    'Streaming with reasoning content detected.\n'
                    f'Reasoning Content length: {len(reasoning_content)} \n'
                    f'Tags: {self.think_tag} \n'
                    f'Content length: {len(complete_content)}', )
            return reasoning_content + self.think_tag + complete_content
        else:
            return complete_content

    def estimate_token_count(self, text: str) -> int:
        """Estimate token count for given text.

        Args:
            text (str): Text to count tokens for

        Returns:
            int: Estimated token count
        """
        return self.get_token_len(text)
