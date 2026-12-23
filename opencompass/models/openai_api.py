from __future__ import annotations

import base64
import inspect
import json
import mimetypes
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Union

import httpx
import jieba
import requests
from tqdm import tqdm

from opencompass.registry import MODELS
from opencompass.utils.prompt import PromptList

from .base_api import BaseAPIModel

PromptType = Union[List[Dict], PromptList, str]
OPENAI_API_BASE = os.path.join(
    os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1/'),
    'chat/completions',
)
OPENAISDK_API_BASE = os.environ.get('OPENAI_BASE_URL',
                                    'https://api.openai.com/v1/')

OAI_REASONING_MODEL_LIST = ['o1', 'o3', 'o4', 'gpt-5']

CHATML_ROLE = ['system', 'user', 'assistant']


def set_proxy_cfg(http_client_cfg: Dict,
                  proxy_url: Optional[str] = None) -> None:
    """Set proxy config with explicit openai_proxy_url taking precedence."""
    if not proxy_url:
        return

    http_client_cfg.pop('proxy', None)
    http_client_cfg.pop('proxies', None)

    try:
        client_params = inspect.signature(httpx.Client).parameters
    except (TypeError, ValueError):
        client_params = {}

    if 'proxy' in client_params:
        http_client_cfg['proxy'] = proxy_url
    else:
        http_client_cfg['proxies'] = {
            'http://': proxy_url,
            'https://': proxy_url,
        }


def _extract_reasoning_content(message: Any) -> str:
    """Extract reasoning text from old and new compatible API fields."""
    for field in ('reasoning_content', 'reasoning'):
        if isinstance(message, dict):
            value = message.get(field)
        else:
            value = getattr(message, field, None)
        if isinstance(value, str) and value:
            return value
    return ''


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _to_plain(obj: Any, depth: int = 0) -> Any:
    """Recursively convert SDK objects into JSON-compatible data."""
    if depth > 20:
        return repr(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_plain(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_plain(v, depth + 1) for v in obj]
    model_dump = getattr(obj, 'model_dump', None)
    if callable(model_dump):
        try:
            dumped = model_dump(mode='json')
            if isinstance(dumped, dict):
                return _to_plain(dumped, depth + 1)
        except Exception:
            pass
    if hasattr(obj, '__dict__'):
        try:
            return {
                str(k): _to_plain(v, depth + 1)
                for k, v in vars(obj).items() if not str(k).startswith('_')
            }
        except Exception:
            pass
    return str(obj)


def _response_to_dict(obj: Any) -> Optional[dict]:
    """Serialize an SDK response object into a JSON-compatible dict."""
    if obj is None:
        return None
    plain = _to_plain(obj)
    if isinstance(plain, dict):
        return plain
    return {'repr': plain}


def _extract_chat_usage(usage: Any) -> Optional[dict]:
    """Map an OpenAI chat-completions usage object to the v2 usage block."""
    if usage is None:
        return None
    prompt = _get_field(usage, 'prompt_tokens')
    completion = _get_field(usage, 'completion_tokens')
    if prompt is None and completion is None:
        return None
    details = _get_field(usage, 'completion_tokens_details')
    reasoning = _get_field(details,
                           'reasoning_tokens') if details is not None else None
    prompt_details = _get_field(usage, 'prompt_tokens_details')
    cached = _get_field(
        prompt_details,
        'cached_tokens') if prompt_details is not None else None
    content = None
    if completion is not None:
        content = (completion -
                   reasoning if reasoning is not None else completion)
    return {
        'input_tokens': prompt,
        'output_tokens': completion,
        'reasoning_tokens': reasoning,
        'content_tokens': content,
        'cached_input_tokens': cached,
    }


def _client_timing(latency_ms: Optional[float], queue_ms: Optional[float],
                   wall_ms: Optional[float], attempts: int) -> dict:
    timing = {'attempts': attempts}
    if latency_ms is not None:
        timing['latency_ms'] = round(latency_ms, 2)
    timing.setdefault('ttft_ms', None)
    if wall_ms is not None:
        timing['wall_ms'] = round(wall_ms, 2)
    if queue_ms is not None:
        timing['queue_ms'] = round(queue_ms, 2)
    return timing


@MODELS.register_module()
class OpenAI(BaseAPIModel):
    """Model wrapper around OpenAI's models.

    Args:
        path (str): The name of OpenAI's model.
        max_seq_len (int): The maximum allowed sequence length of a model.
            Note that the length of prompt + generated tokens shall not exceed
            this value. Defaults to 2048.
        query_per_second (int): The maximum queries allowed per second
            between two consecutive calls of the API. Defaults to 1.
        retry (int): Number of retires if the API call fails. Defaults to 2.
        key (str or List[str]): OpenAI key(s). In particular, when it
            is set to "ENV", the key will be fetched from the environment
            variable $OPENAI_API_KEY, as how openai defaults to be. If it's a
            list, the keys will be used in round-robin manner. Defaults to
            'ENV'.
        org (str or List[str], optional): OpenAI organization(s). If not
            specified, OpenAI uses the default organization bound to each API
            key. If specified, the orgs will be posted with each request in
            round-robin manner. Defaults to None.
        meta_template (Dict, optional): The model's meta prompt
            template if needed, in case the requirement of injecting or
            wrapping of any meta instructions.
        openai_api_base (str): The base url of OpenAI's API. Defaults to
            'https://api.openai.com/v1/chat/completions'.
        openai_proxy_url (str, optional): An optional proxy url to use when
            connecting to OpenAI's API. When set to 'ENV', the url will be
            fetched from the environment variable $OPENAI_PROXY_URL.
            Defaults to None.
        mode (str, optional): The method of input truncation when input length
            exceeds max_seq_len. 'front','mid' and 'rear' represents the part
            of input to truncate. Defaults to 'none'.
        temperature (float, optional): What sampling temperature to use.
            If not None, will override the temperature in the `generate()`
            call. Defaults to None.
        tokenizer_path (str, optional): The path to the tokenizer. Use path if
            'tokenizer_path' is None, otherwise use the 'tokenizer_path'.
            Defaults to None.
        extra_body (Dict, optional): Add additional JSON properties to
            the request
        think_tag (str, optional): The tag to use for reasoning content.
            Defaults to '</think>'.
        max_workers (int, optional): Maximum number of worker threads for
            concurrent API requests. For I/O-intensive API calls, recommended
            value is 10-20. Defaults to None (uses CPU count * 2).
    """

    is_api: bool = True

    def __init__(
        self,
        path: str = 'gpt-3.5-turbo',
        max_seq_len: int = 16384,
        query_per_second: int = 1,
        rpm_verbose: bool = False,
        retry: int = 2,
        key: Union[str, List[str]] = 'ENV',
        org: Optional[Union[str, List[str]]] = None,
        meta_template: Optional[Dict] = None,
        openai_api_base: str = OPENAI_API_BASE,
        openai_proxy_url: Optional[str] = None,
        mode: str = 'none',
        logprobs: Optional[bool] = False,
        top_logprobs: Optional[int] = None,
        temperature: Optional[float] = None,
        tokenizer_path: Optional[str] = None,
        extra_body: Optional[Dict] = None,
        verbose: bool = False,
        think_tag: str = '</think>',
        max_workers: Optional[int] = None,
        image_format: Optional[str] = None,
        image_min_edge: Optional[int] = None,
    ):
        super().__init__(
            path=path,
            max_seq_len=max_seq_len,
            meta_template=meta_template,
            query_per_second=query_per_second,
            rpm_verbose=rpm_verbose,
            retry=retry,
            verbose=verbose,
        )
        assert mode in ['none', 'front', 'mid', 'rear']
        self.path = path
        self.temperature = temperature
        self.mode = mode
        self.logprobs = logprobs
        self.top_logprobs = top_logprobs
        self.extra_body = extra_body
        self.think_tag = think_tag
        self.image_format = image_format
        self.image_min_edge = image_min_edge
        # Fallback to gpt-4 as default tokenizer.
        self.tokenizer_path = tokenizer_path or path or 'gpt-4'
        self.tokenizer = None
        self.tokenizer_type = None
        self._init_tokenizer()

        if max_workers is None:
            cpu_count = os.cpu_count() or 1
            self.max_workers = min(32, (cpu_count + 5) * 2)
        else:
            self.max_workers = max_workers

        if isinstance(key, str):
            if key == 'ENV':
                if 'OPENAI_API_KEY' not in os.environ:
                    raise ValueError('OpenAI API key is not set.')
                self.keys = os.getenv('OPENAI_API_KEY').split(',')
            else:
                self.keys = [key]
        else:
            self.keys = key
        self._key_lock = Lock()

        # record invalid keys and skip them when requesting API
        # - keys have insufficient_quota
        self.invalid_keys = set()

        self.key_ctr = 0
        if isinstance(org, str):
            self.orgs = [org]
        else:
            self.orgs = org
        self.org_ctr = 0
        self.url = openai_api_base

        if openai_proxy_url == 'ENV':
            if 'OPENAI_PROXY_URL' not in os.environ:
                raise ValueError('OPENAI_PROXY_URL is not set.')
            self.proxy_url = os.getenv('OPENAI_PROXY_URL')
        else:
            self.proxy_url = openai_proxy_url

    def _next_valid_key(self):
        with self._key_lock:
            if len(self.invalid_keys) == len(self.keys):
                raise RuntimeError('All keys have insufficient quota.')

            # find the next valid key
            while True:
                self.key_ctr += 1
                if self.key_ctr == len(self.keys):
                    self.key_ctr = 0

                if self.keys[self.key_ctr] not in self.invalid_keys:
                    break

            key = self.keys[self.key_ctr]
        return key

    def generate(
        self,
        inputs: List[PromptType],
        max_out_len: int = 512,
        temperature: float = 0.7,
        **kwargs,
    ) -> List[str]:
        """Generate results given a list of inputs.

        Args:
            inputs (List[PromptType]): A list of strings or PromptDicts.
                The PromptDict should be organized in OpenCompass'
                API format.
            max_out_len (int): The maximum length of the output.
            temperature (float): What sampling temperature to use,
                between 0 and 2. Higher values like 0.8 will make the output
                more random, while lower values like 0.2 will make it more
                focused and deterministic. Defaults to 0.7.

        Returns:
            List[str]: A list of generated strings.
        """
        if self.temperature is not None:
            temperature = self.temperature

        if len(inputs) == 1:
            # Forget multi-thread for single inference.
            return [self._generate(inputs[0], max_out_len, temperature)]

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            results = list(
                tqdm(
                    executor.map(
                        self._generate,
                        inputs,
                        [max_out_len] * len(inputs),
                        [temperature] * len(inputs),
                    ),
                    total=len(inputs),
                    desc='Inferencing',
                ))
        return results

    def generate_results(self,
                         inputs: List[PromptType],
                         max_out_len: int = 512,
                         temperature: float = 0.7,
                         **kwargs) -> List:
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

    def _generate(self, input: PromptType, max_out_len: int,
                  temperature: float) -> str:
        """Generate one output (legacy str interface)."""
        result = self._generate_result(input, max_out_len, temperature)
        if result.error is not None:
            from opencompass.utils.prediction import GenerationError
            raise GenerationError.from_error_dict(result.error)
        return result.to_legacy_text(self.think_tag)

    def _generate_result(self, input: PromptType, max_out_len: int,
                         temperature: float):
        from opencompass.utils.prediction import (GenerationResult,
                                                  build_error_dict,
                                                  classify_exception,
                                                  is_retryable_error,
                                                  normalize_finish_reason)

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
            key = self._next_valid_key()

            header = {
                'Authorization': f'Bearer {key}',
                'content-type': 'application/json',
                'api-key': key,
            }

            if self.orgs:
                with Lock():
                    self.org_ctr += 1
                    if self.org_ctr == len(self.orgs):
                        self.org_ctr = 0
                header['OpenAI-Organization'] = self.orgs[self.org_ctr]

            queue_start = time.perf_counter()
            self.acquire()
            queue_ms = (time.perf_counter() - queue_start) * 1000
            t0 = time.perf_counter()
            response = None
            raw_response = None
            try:
                if any(model in self.path
                       for model in OAI_REASONING_MODEL_LIST):
                    self.logger.warning(
                        f"'max_token' is unsupported for model {self.path}")
                    self.logger.warning(
                        f'We use max_out_len: {max_out_len} for this query')
                    data = dict(
                        model=self.path,
                        messages=messages,
                        max_completion_tokens=max_out_len,
                        n=1,
                        logprobs=self.logprobs,
                        top_logprobs=self.top_logprobs,
                        stop=None,
                        temperature=temperature,
                    )
                else:
                    data = dict(
                        model=self.path,
                        messages=messages,
                        max_tokens=max_out_len,
                        n=1,
                        logprobs=self.logprobs,
                        top_logprobs=self.top_logprobs,
                        stop=None,
                        temperature=temperature,
                    )
                if self.extra_body:
                    data.update(self.extra_body)
                if isinstance(self.url, list):
                    import random

                    url = self.url[random.randint(0, len(self.url) - 1)]
                else:
                    url = self.url

                if self.proxy_url is None:
                    raw_response = requests.post(url,
                                                 headers=header,
                                                 data=json.dumps(data))
                else:
                    proxies = {
                        'http': self.proxy_url,
                        'https': self.proxy_url,
                    }
                    if self.verbose:
                        self.logger.debug(
                            f'Start send query to {self.proxy_url}')
                    raw_response = requests.post(
                        url,
                        headers=header,
                        data=json.dumps(data),
                        proxies=proxies,
                    )

                    if self.verbose:
                        self.logger.debug(
                            f'Get response from {self.proxy_url}')

                if raw_response.status_code != 200:
                    last_status = raw_response.status_code
                    last_body = raw_response.content.decode(errors='replace')
                    last_exc = RuntimeError(
                        f'Request failed with status code {last_status}')
                    last_message = last_body[:2000]
                    last_error_type = classify_exception(
                        last_exc, status_code=last_status, message=last_body)
                    self.logger.error(f'Request failed with status code '
                                      f'{last_status}, response: '
                                      f'{last_body}')
                    if not is_retryable_error(last_error_type):
                        break
                    continue
                response = raw_response.json()
                latency_ms = (time.perf_counter() - t0) * 1000
                self.logger.debug(str(response))

                usage_raw = response.get('usage') or {}
                usage_block = _extract_chat_usage(usage_raw)
                raw_cost = None
                if isinstance(usage_raw, dict):
                    raw_cost = usage_raw.get('cost')
                choices = response.get('choices') or []
                finish_raw = None
                if choices and isinstance(choices[0], dict):
                    finish_raw = choices[0].get('finish_reason')
                finish_norm = normalize_finish_reason('openai_chat',
                                                      finish_raw)
                common = dict(
                    finish_reason=finish_norm,
                    finish_reason_raw=finish_raw,
                    usage=usage_block,
                    request_id=response.get('id'),
                    timing=_client_timing(latency_ms, queue_ms,
                                          (time.perf_counter() - wall_start) *
                                          1000, attempts),
                    raw_cost=raw_cost,
                    raw_response=_response_to_dict(response),
                    provider='openai_chat',
                    api_style='raw_http',
                )

                if self.logprobs:
                    return GenerationResult(content=json.dumps(
                        response['choices'], ensure_ascii=False),
                                            **common)

                message = choices[0].get('message', {}) if choices else {}
                content = message.get('content', '') or ''
                reasoning_content = _extract_reasoning_content(message)
                if message.get('refusal'):
                    common['finish_reason'] = 'refusal'

                if reasoning_content:
                    if self.verbose:
                        self.logger.info(
                            'Extracting reasoning content and tags.'
                            'Reasoning Content: %s, \n'
                            'Tags: %s, \n'
                            'Content: %s', reasoning_content, self.think_tag,
                            content)
                    return GenerationResult(content=content,
                                            reasoning=reasoning_content,
                                            **common)
                return GenerationResult(content=content.strip(), **common)
            except requests.ConnectionError as e:
                last_exc = e
                last_error_type = 'connection'
                last_message = str(e)
                self.logger.error('Got connection error, retrying...')
            except requests.JSONDecodeError as e:
                last_exc = e
                last_error_type = 'parse_error'
                last_message = str(e)
                if raw_response is not None:
                    last_status = raw_response.status_code
                    last_body = raw_response.content.decode(errors='replace')
                    self.logger.error(f'JsonDecode error, got status code '
                                      f'{last_status}, response: {last_body}')
            except KeyError as e:
                last_exc = e
                if isinstance(response, dict) and 'error' in response:
                    err = response['error']
                    code = err.get('code') if isinstance(err, dict) else None
                    etype = err.get('type') if isinstance(err, dict) else None
                    last_message = str(err)
                    if code == 'rate_limit_exceeded':
                        last_error_type = 'rate_limit'
                        time.sleep(10)
                        self.logger.warning('Rate limit exceeded, retrying...')
                        continue
                    elif code == 'insufficient_quota':
                        last_error_type = 'quota'
                        self.invalid_keys.add(key)
                        self.logger.warning(f'insufficient_quota key: {key}')
                        continue
                    elif code == 'invalid_prompt' or etype == 'invalid_prompt':
                        self.logger.warning('Invalid prompt: %s', str(input))
                        return GenerationResult(
                            content='',
                            timing=_client_timing(
                                latency_ms, queue_ms,
                                (time.perf_counter() - wall_start) * 1000,
                                attempts),
                            provider='openai_chat',
                            api_style='raw_http',
                        )
                    last_error_type = classify_exception(
                        e, status_code=last_status, message=str(err))
                    self.logger.error(
                        'Find error message in response: %s',
                        str(err),
                    )
                else:
                    last_error_type = 'parse_error'
                    last_message = str(e)
            except Exception as e:
                last_exc = e
                last_status = getattr(e, 'status_code', last_status)
                last_message = str(e)
                last_error_type = classify_exception(e,
                                                     status_code=last_status,
                                                     message=last_message)
                self.logger.error(f'error occurs at {self.url}')
                self.logger.error(e)
                if not is_retryable_error(last_error_type):
                    break
            finally:
                self.release()

        wall_ms = (time.perf_counter() - wall_start) * 1000
        error = build_error_dict(
            last_exc,
            error_type=last_error_type or 'unknown',
            message=last_message or (str(last_exc) if last_exc is not None else
                                     'Calling OpenAI failed after retrying'),
            status_code=last_status,
            attempts=attempts,
            raw_body=last_body,
        )
        return GenerationResult(
            error=error,
            provider='openai_chat',
            api_style='raw_http',
            timing=_client_timing(latency_ms, queue_ms, wall_ms, attempts),
        )

    def _init_tokenizer(self):
        import tiktoken

        # Try to load tiktoken encoder at first.
        if self.tokenizer_path in tiktoken.model.MODEL_TO_ENCODING:
            try:
                if self.verbose:
                    self.logger.info(
                        f'Start load tiktoken encoding: {self.tokenizer_path}')
                self.tokenizer = tiktoken.encoding_for_model(
                    self.tokenizer_path)
                self.tokenizer_type = 'tiktoken'
                if self.verbose:
                    self.logger.info('Successfully load tiktoken '
                                     f'encoding: {self.tokenizer_path}')
                return
            except Exception as e:
                self.logger.warn(f'Failed to load tiktoken encoder: {repr(e)}')

        # Try to load hf tokenizer then.
        from transformers import AutoTokenizer
        try:
            if self.verbose:
                self.logger.info(
                    f'Start load hf tokenizer: {self.tokenizer_path}')
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_path, trust_remote_code=True)
            self.tokenizer_type = 'hf'
            if self.verbose:
                self.logger.info(
                    f'Successfully load hf tokenizer: {self.tokenizer_path}')
            return
        except Exception as e:
            self.logger.warning(f'Failed to load hf tokenizer: {repr(e)}')

        # Fallback to gpt-4 tokenizer
        if self.verbose:
            self.logger.info('Start load tiktoken encoding: gpt-4')
        self.tokenizer = tiktoken.encoding_for_model('gpt-4')
        self.tokenizer_type = 'tiktoken'
        if self.verbose:
            self.logger.info('Successfully load tiktoken encoding: gpt-4')

    def get_token_len(self, prompt: str) -> int:
        """Get lengths of the tokenized string. Only English and Chinese
        characters are counted for now. Users are encouraged to override this
        method if more accurate length is needed.

        Args:
            prompt (str): Input string.

        Returns:
            int: Length of the input tokens
        """
        if self.tokenizer_type == 'tiktoken':
            return len(self.tokenizer.encode(prompt, disallowed_special=()))
        elif self.tokenizer_type == 'hf':
            return len(self.tokenizer(prompt).input_ids)
        else:
            raise RuntimeError('No tokenizer to get token length.')

    def _bin_trim(self, prompt: str, num_token: int, mode: str) -> str:
        """Get a suffix of prompt which is no longer than num_token tokens.

        Args:
            prompt (str): Input string.
            num_token (int): The upper bound of token numbers.
            mode (str): The method of input truncation
            ('front', 'mid', or 'rear')

        Returns:
            str: The trimmed prompt.
        """
        token_len = self.get_token_len(prompt)
        if token_len <= num_token:
            return prompt
        pattern = re.compile(r'[\u4e00-\u9fa5]')
        if pattern.search(prompt):
            words = list(jieba.cut(prompt, cut_all=False))
            sep = ''
        else:
            words = prompt.split(' ')
            sep = ' '

        l, r = 1, len(words)
        while l + 2 < r:
            mid = (l + r) // 2
            if mode == 'front':
                cur_prompt = sep.join(words[-mid:])
            elif mode == 'mid':
                cur_prompt = sep.join(words[:mid]) + sep.join(words[-mid:])
            elif mode == 'rear':
                cur_prompt = sep.join(words[:mid])

            if self.get_token_len(cur_prompt) <= num_token:
                l = mid  # noqa: E741
            else:
                r = mid

        if mode == 'front':
            prompt = sep.join(words[-l:])
        elif mode == 'mid':
            prompt = sep.join(words[:l]) + sep.join(words[-l:])
        elif mode == 'rear':
            prompt = sep.join(words[:l])
        return prompt

    def _preprocess_messages(
        self,
        input: PromptType,
        max_out_len: int,
        max_seq_len: int,
        mode: str,
        get_token_len_func,
    ) -> tuple[List[Dict], int]:
        """Preprocess input into messages format and calculate max output
        length.

        Args:
            input: Input prompt as string or PromptList
            max_out_len: Maximum output length
            max_seq_len: Maximum sequence length
            mode: The method of input truncation
            get_token_len_func: Function to calculate token length

        Returns:
            tuple: (processed messages list, adjusted max_out_len)
        """
        # Check input length when mode is 'none'
        if mode == 'none':
            input_len = get_token_len_func(input) if isinstance(
                input, str) else sum(
                    self._content_token_len(
                        item['prompt'] if 'prompt' in
                        item else item['content'], get_token_len_func)
                    for item in input)
            if input_len > max_seq_len:
                raise ValueError(
                    f'Input length ({input_len}) exceeds max_seq_len '
                    f'({max_seq_len}) and mode is set to "none". Please '
                    f'either change the mode or increase the max_seq_len.')

        # Trim input if needed
        def bin_trim_wrapper(text):
            trim_length = max_seq_len - 100
            if max_out_len is not None:
                trim_length -= max_out_len
            return self._bin_trim(text, trim_length, mode)

        if isinstance(input, list) and len(input) > 0 and all(
                'role' in single_input and single_input['role'] in CHATML_ROLE
                for single_input in input):

            if mode != 'none':
                for i in range(len(input)):
                    input[i]['content'] = self._trim_message_content(
                        input[i]['content'], bin_trim_wrapper)
            input_len = sum(
                self._content_token_len(item['content'], get_token_len_func)
                for item in input)
            messages = input

        else:
            if isinstance(input, str) and mode != 'none':
                input = bin_trim_wrapper(input)
            # Convert input to messages format
            if isinstance(input, str):
                messages = [{'role': 'user', 'content': input}]
                input_len = get_token_len_func(input)
            else:
                messages = []
                processed_prompts = []
                for item in input:
                    input_content = item['prompt']
                    if mode != 'none':
                        input_content = bin_trim_wrapper(input_content)
                    processed_prompts.append(input_content)
                    msg = {'content': input_content}
                    if item['role'] == 'HUMAN':
                        msg['role'] = 'user'
                    elif item['role'] == 'BOT':
                        msg['role'] = 'assistant'
                    elif item['role'] == 'SYSTEM':
                        msg['role'] = 'system'
                    messages.append(msg)
                input_len = sum(
                    get_token_len_func(prompt) for prompt in processed_prompts)

        # Adjust max_out_len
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

    @staticmethod
    def _content_token_len(content: Any, get_token_len_func) -> int:
        if isinstance(content, str):
            return get_token_len_func(content)
        if isinstance(content, list):
            total = 0
            for part in content:
                if isinstance(part, str):
                    total += get_token_len_func(part)
                elif isinstance(part, dict) and isinstance(
                        part.get('text'), str):
                    total += get_token_len_func(part['text'])
            return total
        return 0

    @staticmethod
    def _trim_message_content(content: Any, trim_func) -> Any:
        if isinstance(content, str):
            return trim_func(content)
        if isinstance(content, list):
            output = []
            for part in content:
                if isinstance(part, dict) and isinstance(
                        part.get('text'), str):
                    part = part.copy()
                    part['text'] = trim_func(part['text'])
                output.append(part)
            return output
        return content

    def _messages_to_chat_completions(
            self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        output = []
        for message in messages:
            message = message.copy()
            content = message.get('content')
            if not isinstance(content, list):
                output.append(message)
                continue
            parts = []
            for part in content:
                if not isinstance(part, dict):
                    parts.append(part)
                    continue
                part_type = part.get('type')
                if part_type == 'text':
                    parts.append(dict(type='text', text=part['text']))
                elif part_type == 'image':
                    parts.append(
                        dict(type='image_url',
                             image_url=dict(
                                 url=self._chat_image_url(part['image_url']))))
                elif part_type == 'image_url':
                    image_url = part['image_url']
                    if isinstance(image_url, dict):
                        image_url = image_url.copy()
                        image_url['url'] = self._chat_image_url(
                            image_url['url'])
                    else:
                        image_url = dict(url=self._chat_image_url(image_url))
                    parts.append(dict(type='image_url', image_url=image_url))
                else:
                    parts.append(part.copy())
            message['content'] = parts
            output.append(message)
        return output

    def _chat_image_url(self, image_url: str) -> str:
        if image_url.startswith(('http://', 'https://', 'data:')):
            return image_url
        image_path = Path(image_url)
        if self.image_format:
            from PIL import Image

            image = Image.open(image_path)
            if image.mode in ('RGBA', 'P', 'LA'):
                image = image.convert('RGB')
            if self.image_min_edge and min(image.size) < self.image_min_edge:
                factor = self.image_min_edge / min(image.size)
                image = image.resize(
                    (int(image.width * factor), int(image.height * factor)))
            buffer = BytesIO()
            image_format = self.image_format.upper()
            image.save(buffer, format=image_format)
            encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
            mime_type = Image.MIME[image_format]
            return f'data:{mime_type};base64,{encoded}'

        mime_type = mimetypes.guess_type(str(image_path))[0]
        if mime_type is None or not mime_type.startswith('image/'):
            raise ValueError(f'Cannot determine image type for {image_url}')
        encoded = base64.b64encode(image_path.read_bytes()).decode('ascii')
        return f'data:{mime_type};base64,{encoded}'


@MODELS.register_module()
class OpenAISDK(OpenAI):

    def __init__(
        self,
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
        max_workers: Optional[int] = None,
        openai_extra_kwargs: Dict | None = None,
        timeout: int = 3600,
        image_format: str | None = None,
        image_min_edge: int | None = None,
    ):
        super().__init__(
            path,
            max_seq_len,
            query_per_second,
            rpm_verbose,
            retry,
            key,
            org,
            meta_template,
            openai_api_base,
            openai_proxy_url,
            mode,
            logprobs,
            top_logprobs,
            temperature,
            tokenizer_path,
            extra_body,
            verbose=verbose,
            max_workers=max_workers,
            image_format=image_format,
            image_min_edge=image_min_edge,
        )
        # support multiple api_base for acceleration
        if isinstance(openai_api_base, List):
            self.openai_api_base = random.choice(openai_api_base)
        else:
            self.openai_api_base = openai_api_base

        self.timeout = timeout
        self.http_client_cfg = http_client_cfg
        self.openai_client = self._create_fresh_client()

        if self.verbose:
            self.logger.info(f'Used openai_client: {self.openai_client}')
        self.status_code_mappings = status_code_mappings
        self.think_tag = think_tag
        self.openai_extra_kwargs = openai_extra_kwargs

    def _create_fresh_client(self):
        """Create a fresh OpenAI client."""
        import httpx
        from openai import OpenAI

        # Get current key (with key rotation)
        current_key = self._next_valid_key()

        # Create fresh client with current key
        http_client_cfg = self.http_client_cfg.copy()
        set_proxy_cfg(http_client_cfg, self.proxy_url)
        limits = httpx.Limits(max_keepalive_connections=2048,
                              max_connections=4096)
        http_client = httpx.Client(**http_client_cfg,
                                   timeout=httpx.Timeout(self.timeout),
                                   limits=limits)

        return OpenAI(base_url=self.openai_api_base,
                      api_key=current_key,
                      http_client=http_client)

    def generate_results(self,
                         inputs: List[PromptType],
                         max_out_len: int = 512,
                         temperature: float = 0.7,
                         **kwargs) -> List:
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
                )
            else:
                query_data = dict(
                    model=self.path,
                    max_tokens=max_out_len,
                    n=1,
                    temperature=self.temperature,
                    messages=messages,
                    extra_body=self.extra_body,
                )

            if self.openai_extra_kwargs:
                query_data.update(self.openai_extra_kwargs)
            if self.logprobs:
                query_data.setdefault('logprobs', self.logprobs)
            if self.top_logprobs is not None:
                query_data.setdefault('top_logprobs', self.top_logprobs)

            queue_start = time.perf_counter()
            self.acquire()
            queue_ms = (time.perf_counter() - queue_start) * 1000
            t0 = time.perf_counter()
            try:
                if self.verbose:
                    self.logger.info('Start calling OpenAI API')

                responses = self.openai_client.chat.completions.create(
                    **query_data, timeout=self.timeout)  # timeout in seconds
                latency_ms = (time.perf_counter() - t0) * 1000
                if self.verbose:
                    self.logger.info(
                        'Successfully get response from OpenAI API '
                        'with query: %s', query_data)
                    try:
                        self.logger.info(responses)
                    except Exception:
                        pass  # noqa F841

                usage_obj = _get_field(responses, 'usage')
                usage_block = _extract_chat_usage(usage_obj)
                raw_cost = _get_field(
                    usage_obj, 'cost') if usage_obj is not None else None
                request_id = _get_field(responses, 'id')
                raw_response = _response_to_dict(responses)

                choices = _get_field(responses, 'choices') or []
                choice = choices[0] if choices else None
                message = _get_field(choice, 'message') if choice else None
                content = _get_field(message, 'content') or ''
                reasoning_content = _extract_reasoning_content(message)
                finish_raw = _get_field(choice, 'finish_reason')
                finish_norm = normalize_finish_reason('openai_chat',
                                                      finish_raw)
                if _get_field(message, 'refusal'):
                    finish_norm = 'refusal'
                common = dict(
                    finish_reason=finish_norm,
                    finish_reason_raw=finish_raw,
                    usage=usage_block,
                    request_id=request_id,
                    timing=_client_timing(latency_ms, queue_ms,
                                          (time.perf_counter() - wall_start) *
                                          1000, attempts),
                    raw_cost=raw_cost,
                    raw_response=raw_response,
                    provider='openai_chat',
                    api_style='sdk',
                )

                has_content = content or reasoning_content
                if not message or not has_content:
                    # There is case that server does not return any content
                    if choice and finish_raw == 'stop':
                        self.logger.info(
                            'Server does not return any content '
                            'and stop reason is <stop>, '
                            'the input query is: %s', query_data)
                        return GenerationResult(content='', **common)
                    if choice and finish_raw == 'content_filter':
                        self.logger.info(
                            'The answer for this question is filtered,'
                            'the stop reason is <content_filter>, '
                            'the input query is: %s', query_data)
                        return GenerationResult(content='', **common)
                    self.logger.error(
                        'Failed to extract content from the responses. '
                        'Please check the API response for detail information.'
                        'API responses: %s',
                        responses,
                    )
                    last_error_type = 'empty_response'
                    last_message = 'Empty response from API'
                    last_exc = RuntimeError(last_message)
                    continue

                if reasoning_content:
                    if self.verbose:
                        self.logger.info(
                            'Follow'
                            'vllm/reasoning/deepseek_r1_reasoning_parser'
                            'to parse the reasoning content and tags'
                            'Reasoning Content: %s, \n'
                            'Tags: %s, \n'
                            'Content: %s',
                            reasoning_content,
                            self.think_tag,
                            content,
                        )
                    return GenerationResult(content=content,
                                            reasoning=reasoning_content,
                                            **common)

                return GenerationResult(content=content, **common)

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
