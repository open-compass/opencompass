"""Prediction file schema v2 and unified loaders.

This module is the single entry point for reading / writing prediction
files.  See ``prediction_refactor_plan.md`` for the full design.

Key pieces:

- :class:`GenerationResult` / :class:`GenerationError`: per-call result
  produced by model wrappers.
- sample record construction (:func:`build_sample_record`), hashing
  (``sample_uid`` / ``prompt_hash``), details (usage / cost / timing) and
  meta (sanitized configs, stats).
- :class:`PredictionFile`: dump / load with v2 (``meta + predictions``) and
  legacy v1 shapes.
- :func:`load_predictions`: unified loader returning a legacy view
  (``{idx: sample}`` with ``prediction`` as text) or v2 records.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import os.path as osp
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from .manifest import sanitize_config, serialize_value

SCHEMA_VERSION = '2.0'

ERROR_TYPES = [
    'timeout', 'connection', 'rate_limit', 'quota', 'auth', 'bad_request',
    'context_length_exceeded', 'server_error', 'empty_response', 'parse_error',
    'unknown'
]

# error types that must not be retried
NON_RETRYABLE_ERROR_TYPES = {'bad_request', 'context_length_exceeded', 'auth'}

_SECRET_VALUE_PATTERNS = [
    re.compile(r'sk-[A-Za-z0-9_\-]{6,}'),
    re.compile(r'(?i)bearer\s+[A-Za-z0-9._\-]+'),
    re.compile(
        r'(?i)(api[_-]?key|token|secret|password)["\'\s:=]+[^\s"\',}]+'),
]


@dataclass
class GenerationResult:
    content: str = ''
    reasoning: str = ''
    finish_reason: Optional[str] = None
    finish_reason_raw: Optional[str] = None
    usage: Optional[dict] = None
    request_id: Optional[str] = None
    timing: Optional[dict] = None
    timing_server: Optional[dict] = None
    raw_cost: Optional[float] = None
    raw_response: Optional[dict] = None
    raw_response_text: Optional[str] = None
    error: Optional[dict] = None
    provider: Optional[str] = None
    api_style: Optional[str] = None
    extra: Optional[dict] = None
    # Extra opaque payload for legacy (P1) callers whose return value is not
    # a plain string (e.g. OpenAI logprobs=True returns a list of choices).
    legacy_value: Optional[Any] = None

    @property
    def is_error(self) -> bool:
        return self.error is not None

    def to_legacy_text(self, think_tag: str = '</think>') -> Any:
        if self.legacy_value is not None:
            return self.legacy_value
        if self.error is not None:
            return ''
        if self.reasoning:
            return self.reasoning + think_tag + self.content
        return self.content


class GenerationError(RuntimeError):
    """Error raised when a request finally fails.

    Subclass of ``RuntimeError`` to keep the old ``except`` semantics.
    """

    def __init__(self,
                 message: str = '',
                 error_type: str = 'unknown',
                 attempts: int = 1,
                 status_code: Optional[int] = None,
                 retryable: bool = True,
                 last_exc: Optional[BaseException] = None,
                 raw_body: Optional[str] = None):
        super().__init__(message)
        self.error_type = error_type
        self.attempts = attempts
        self.status_code = status_code
        self.retryable = retryable
        self.last_exc = last_exc
        self.raw_body = raw_body

    def to_dict(self) -> Dict[str, Any]:
        exc_name = None
        if self.last_exc is not None:
            cls = type(self.last_exc)
            exc_name = f'{cls.__module__}.{cls.__qualname__}'
        return {
            'type': self.error_type,
            'message': sanitize_message(str(self)),
            'status_code': self.status_code,
            'exception': exc_name,
            'attempts': self.attempts,
            'retryable': self.retryable,
            'raw_body': truncate_text(self.raw_body, 4000),
        }

    @classmethod
    def from_error_dict(cls, error: Dict[str, Any]) -> 'GenerationError':
        err = cls(
            message=error.get('message') or '',
            error_type=error.get('type') or 'unknown',
            attempts=error.get('attempts') or 1,
            status_code=error.get('status_code'),
            retryable=error.get('retryable', True),
        )
        return err


def truncate_text(text: Optional[str], limit: int) -> Optional[str]:
    if text is None:
        return None
    if not isinstance(text, str):
        text = str(text)
    return text[:limit]


def sanitize_message(text: str) -> str:
    for pattern in _SECRET_VALUE_PATTERNS:
        text = pattern.sub('***', text)
    return truncate_text(text, 2000) or ''


def classify_exception(exc: BaseException,
                       status_code: Optional[int] = None,
                       message: Optional[str] = None) -> str:
    """Classify an exception into an ``error.type`` enum value."""
    name = type(exc).__name__
    module = type(exc).__module__ or ''
    msg = message if message is not None else str(exc)
    lower = (msg or '').lower()

    if status_code is None:
        status_code = getattr(exc, 'status_code', None)

    if status_code is not None:
        if status_code in (401, 403):
            return 'auth'
        if status_code == 429:
            if ('quota' in lower or 'insufficient' in lower
                    or 'billing' in lower):
                return 'quota'
            return 'rate_limit'
        if status_code == 400 or status_code == 422:
            if any(k in lower
                   for k in ('context length', 'context_length',
                             'maximum context', 'too many tokens',
                             'token limit', 'context window', 'max_tokens')):
                return 'context_length_exceeded'
            return 'bad_request'
        if status_code >= 500:
            return 'server_error'

    if ('timeout' in name.lower() or 'timeout' in lower
            or 'timed out' in lower):
        return 'timeout'
    if ('connection' in name.lower() or 'connecterror' in name.lower()
            or 'connection' in module.lower()):
        return 'connection'
    if 'json' in name.lower() or 'parse' in name.lower():
        return 'parse_error'
    if any(k in lower for k in ('context length', 'maximum context length')):
        return 'context_length_exceeded'
    if any(k in lower
           for k in ('rate limit', 'rate_limit', 'too many requests')):
        return 'rate_limit'
    if any(k in lower for k in ('quota', 'insufficient_quota')):
        return 'quota'
    if ('auth' in lower or 'unauthorized' in lower
            or 'invalid api key' in lower):
        return 'auth'
    return 'unknown'


def is_retryable_error(error_type: str) -> bool:
    return error_type not in NON_RETRYABLE_ERROR_TYPES


def build_error_dict(exc: Optional[BaseException] = None,
                     *,
                     error_type: Optional[str] = None,
                     message: Optional[str] = None,
                     status_code: Optional[int] = None,
                     attempts: int = 1,
                     raw_body: Optional[str] = None) -> Dict[str, Any]:
    if error_type is None:
        error_type = classify_exception(exc,
                                        status_code=status_code,
                                        message=message) if exc else 'unknown'
    if message is None:
        message = str(exc) if exc is not None else ''
    exception = None
    if exc is not None:
        cls = type(exc)
        exception = f'{cls.__module__}.{cls.__qualname__}'
    return {
        'type': error_type,
        'message': sanitize_message(message),
        'status_code': status_code,
        'exception': exception,
        'attempts': attempts,
        'retryable': is_retryable_error(error_type),
        'raw_body': truncate_text(raw_body, 4000),
    }


# ---------------------------------------------------------------------------
# finish_reason normalization (report layer only)
# ---------------------------------------------------------------------------

_FINISH_REASON_MAPS = {
    'openai_chat': {
        'stop': 'stop',
        'length': 'length',
        'content_filter': 'content_filter',
        'tool_calls': 'tool_call',
        'function_call': 'tool_call',
    },
    'anthropic_messages': {
        'end_turn': 'stop',
        'stop_sequence': 'stop',
        'max_tokens': 'length',
        'model_context_window_exceeded': 'length',
        'refusal': 'refusal',
        'tool_use': 'tool_call',
        'pause_turn': 'tool_call',
    },
    'gemini_generate_content': {
        'STOP': 'stop',
        'MAX_TOKENS': 'length',
        'SAFETY': 'content_filter',
        'RECITATION': 'content_filter',
        'BLOCKLIST': 'content_filter',
        'PROHIBITED_CONTENT': 'content_filter',
        'SPII': 'content_filter',
        'MALFORMED_FUNCTION_CALL': 'tool_call',
        'FINISH_REASON_UNSPECIFIED': None,
        'OTHER': None,
    },
}


def normalize_finish_reason(provider: Optional[str],
                            raw: Optional[str]) -> Optional[str]:
    """Normalize a vendor finish reason for the report layer."""
    if raw is None:
        return None
    if provider == 'openai_responses':
        if raw == 'completed':
            return 'stop'
        if raw in ('max_output_tokens', 'length'):
            return 'length'
        if raw == 'content_filter':
            return 'content_filter'
        if raw in ('tool_call', 'function_call'):
            return 'tool_call'
        if raw == 'refusal':
            return 'refusal'
        return None
    mapping = _FINISH_REASON_MAPS.get(provider or '', {})
    if raw in mapping:
        return mapping[raw]
    # unknown enum -> None (raw value is preserved separately)
    return None


# ---------------------------------------------------------------------------
# Prediction structure helpers
# ---------------------------------------------------------------------------


def prompt_to_text(prompt: Any) -> str:
    if prompt is None:
        return ''
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, (list, tuple)):
        parts = []
        for item in prompt:
            if isinstance(item, dict):
                value = item.get('prompt', item.get('content', ''))
                parts.append(str(value))
            else:
                parts.append(str(item))
        return '\n'.join(parts)
    return str(prompt)


def compute_prompt_hash(prompt: Any) -> str:
    text = prompt_to_text(prompt)
    return 'sha256:' + hashlib.sha256(text.encode('utf-8')).hexdigest()


def _jsonable(value: Any) -> Any:
    return serialize_value(value)


def compute_sample_uid(dataset_abbr: str,
                       row: Any,
                       input_columns: Optional[List[str]] = None,
                       output_column: Optional[str] = None) -> str:
    """Compute the sample identity hash from the raw dataset row."""
    payload: Dict[str, Any] = {}
    if row is not None:
        if input_columns is not None or output_column is not None:
            columns = list(input_columns or [])
            if output_column:
                columns.append(output_column)
            for col in columns:
                try:
                    if isinstance(row, dict) or hasattr(row, '__getitem__'):
                        payload[col] = _jsonable(row[col])
                except Exception:
                    continue
        if not payload:
            try:
                payload = {str(k): _jsonable(v) for k, v in dict(row).items()}
            except Exception:
                payload = {'row': _jsonable(row)}
    if not payload:
        payload = {'row': None}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]
    return f'{dataset_abbr}/{digest}' if dataset_abbr else digest


def normalize_prediction(prediction: Any) -> Any:
    """Normalize a prediction value into ``{content, reasoning}`` shape."""
    if prediction is None:
        return {'content': '', 'reasoning': ''}
    if isinstance(prediction, GenerationResult):
        return {
            'content': prediction.content or '',
            'reasoning': prediction.reasoning or '',
        }
    if isinstance(prediction, str):
        return {'content': prediction, 'reasoning': ''}
    if isinstance(prediction, dict):
        if 'content' in prediction or 'reasoning' in prediction:
            return {
                'content': prediction.get('content') or '',
                'reasoning': prediction.get('reasoning') or '',
            }
        if 'prediction' in prediction:
            return normalize_prediction(prediction['prediction'])
        return {
            'content': json.dumps(prediction, ensure_ascii=False),
            'reasoning': ''
        }
    if isinstance(prediction, (list, tuple)):
        return [normalize_prediction(p) for p in prediction]
    return {'content': str(prediction), 'reasoning': ''}


def legacy_text_from_prediction(prediction: Any,
                                think_tag: str = '</think>') -> Any:
    """Project normalized prediction dict to legacy text."""
    if isinstance(prediction, str):
        return prediction
    if prediction is None:
        return ''
    if isinstance(prediction, dict):
        content = prediction.get('content') or ''
        reasoning = prediction.get('reasoning') or ''
        if reasoning:
            return reasoning + think_tag + content
        return content
    if isinstance(prediction, (list, tuple)):
        return [legacy_text_from_prediction(p, think_tag) for p in prediction]
    return str(prediction)


def build_sample_record(idx: int,
                        origin_prompt: Any = None,
                        prediction: Any = None,
                        gold: Any = None,
                        *,
                        sample_uid: Optional[str] = None,
                        prompt_hash: Optional[str] = None,
                        status: str = 'success',
                        error: Optional[dict] = None,
                        finish_reason: Optional[str] = None,
                        finish_reason_raw: Optional[str] = None,
                        details: Optional[dict] = None,
                        raw_ref: Optional[dict] = None,
                        extra: Optional[dict] = None) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        'idx': idx,
        'sample_uid': sample_uid,
        'prompt_hash': prompt_hash,
        'status': status,
        'error': error,
        'origin_prompt': origin_prompt,
        'gold': gold,
        'prediction': normalize_prediction(prediction),
        'finish_reason': finish_reason,
        'finish_reason_raw': finish_reason_raw,
        'details': details,
        'raw_ref': raw_ref,
    }
    if extra:
        record.update(extra)
    return record


def is_error_record(record: Dict[str, Any]) -> bool:
    if not isinstance(record, dict):
        return False
    if record.get('status') == 'error':
        return True
    return record.get('error') is not None


def is_v2_data(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    meta = data.get('meta')
    return isinstance(meta, dict) and 'schema_version' in meta


def _v2_records(data: Any) -> Dict[str, Any]:
    """Return the sample records of a v2 file.

    ``predictions`` is the current top-level key; ``results`` is accepted
    for files written by earlier v2 builds.
    """
    if not isinstance(data, dict):
        return {}
    if 'predictions' in data:
        return data.get('predictions') or {}
    return data.get('results') or {}


def _idx_sort_key(key: Any) -> Tuple[int, Any]:
    try:
        return (0, int(key))
    except (TypeError, ValueError):
        return (1, str(key))


def _project_legacy_record(record: Dict[str, Any],
                           think_tag: str = '</think>') -> Dict[str, Any]:
    """Project a v2 sample record to the legacy (v1) sample shape."""
    out: Dict[str, Any] = {}
    out['origin_prompt'] = record.get('origin_prompt')
    out['prediction'] = legacy_text_from_prediction(record.get('prediction'),
                                                    think_tag)
    out['gold'] = record.get('gold')
    if 'idx' in record and record['idx'] is not None:
        out['idx'] = record['idx']

    # Backfill res_length / all_input_length from details.usage.
    # Keys are always present so that all samples share one key set.
    details = record.get('details') or {}
    usage = details.get('usage') or {}
    src = usage.get('response') or usage.get('local')
    res_length = None
    input_length = None
    if isinstance(src, dict):
        res_length = src.get('output_tokens')
        input_length = src.get('input_tokens')
    out['res_length'] = record.get('res_length', res_length)
    out['all_input_length'] = record.get('all_input_length', input_length)
    if 'prompt_hash' in record:
        out['prompt_hash'] = record['prompt_hash']
    return out


def _read_json(path: str) -> Any:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def find_prediction_paths(path: str) -> List[str]:
    """Return [path] if it exists, otherwise the ordered shard paths."""
    if osp.exists(path):
        return [path]
    root, ext = osp.splitext(path)
    shards = []
    i = 0
    while True:
        candidate = f'{root}_{i}{ext}'
        if not osp.exists(candidate):
            break
        shards.append(candidate)
        i += 1
    return shards


class PredictionFile:
    """In-memory representation of a prediction file (v2 or legacy)."""

    def __init__(self,
                 results: Dict[str, Any],
                 meta: Optional[Dict[str, Any]] = None):
        self.results = results
        self.meta = meta

    @property
    def is_v2(self) -> bool:
        return self.meta is not None

    def sorted_results(self) -> Dict[str, Any]:
        keys = sorted(self.results.keys(), key=_idx_sort_key)
        return {k: self.results[k] for k in keys}

    def dump(self, path: str, ensure_ascii: bool = False) -> None:
        directory = osp.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        results = self.sorted_results()
        if self.meta is not None:
            payload = {'meta': self.meta, 'predictions': results}
        else:
            payload = results
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payload,
                      f,
                      ensure_ascii=ensure_ascii,
                      indent=4,
                      default=serialize_value)

    @classmethod
    def load(cls, path: str) -> 'PredictionFile':
        data = _read_json(path)
        if is_v2_data(data):
            return cls(results=_v2_records(data), meta=data['meta'])
        return cls(results=data if isinstance(data, dict) else {})


def load_prediction_records(path: str,
                            merge_shards: bool = True) -> Dict[str, Any]:
    """Load raw records keyed by sequential string idx.

    Works for v1 and v2 files, and merges ``<ds>_0.json, <ds>_1.json ...``
    shards in shard order.
    """
    paths = find_prediction_paths(path) if merge_shards else (
        [path] if osp.exists(path) else [])
    if not paths:
        raise FileNotFoundError(f'Prediction file not found: {path}')

    merged: Dict[str, Any] = {}
    offset = 0
    for p in paths:
        data = _read_json(p)
        if is_v2_data(data):
            records = _v2_records(data)
            keys = sorted(records.keys(), key=_idx_sort_key)
            for k in keys:
                merged[str(offset)] = records[k]
                offset += 1
        else:
            items = data
            if isinstance(items, list):
                items = {str(i): v for i, v in enumerate(items)}
            keys = sorted(items.keys(), key=_idx_sort_key)
            for k in keys:
                merged[str(offset)] = items[k]
                offset += 1
    return merged


def load_predictions(path: str,
                     view: str = 'legacy',
                     merge_shards: bool = True) -> Dict[str, Any]:
    """Unified prediction loader.

    Args:
        path: prediction file path (``<ds>.json`` or a shard path).
        view: ``'legacy'`` projects v2 records back to the v1 shape
            (``prediction`` as text); ``'v2'`` returns structured records.
            v1 files are passed through unchanged in both views.
        merge_shards: merge ``<ds>_<i>.json`` shards when ``path`` itself
            does not exist.

    Returns:
        dict: ``{str(idx): sample}`` ordered by ascending idx.
    """
    paths = find_prediction_paths(path) if merge_shards else (
        [path] if osp.exists(path) else [])
    if not paths:
        raise FileNotFoundError(f'Prediction file not found: {path}')

    merged: Dict[str, Any] = {}
    offset = 0
    for p in paths:
        data = _read_json(p)
        if is_v2_data(data):
            meta = data['meta']
            think_tag = ((meta.get('model') or {}).get('think_tag')
                         or '</think>')
            records = _v2_records(data)
            for k in sorted(records.keys(), key=_idx_sort_key):
                record = records[k]
                if view == 'legacy':
                    record = _project_legacy_record(record, think_tag)
                merged[str(offset)] = record
                offset += 1
        else:
            items = data
            if isinstance(items, list):
                items = {str(i): v for i, v in enumerate(items)}
            for k in sorted(items.keys(), key=_idx_sort_key):
                merged[str(offset)] = items[k]
                offset += 1
    return merged


def load_prediction_records_with_meta(
        path: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Return (merged records, first meta) for a prediction file."""
    paths = find_prediction_paths(path)
    if not paths:
        raise FileNotFoundError(f'Prediction file not found: {path}')
    records: Dict[str, Any] = {}
    meta = None
    offset = 0
    for p in paths:
        data = _read_json(p)
        if is_v2_data(data):
            if meta is None:
                meta = data['meta']
            recs = _v2_records(data)
            for k in sorted(recs.keys(), key=_idx_sort_key):
                records[str(offset)] = recs[k]
                offset += 1
        else:
            items = data if isinstance(
                data, dict) else {str(i): v
                                  for i, v in enumerate(data)}
            for k in sorted(items.keys(), key=_idx_sort_key):
                records[str(offset)] = items[k]
                offset += 1
    return records, meta


def _extract_meta_only(path: str) -> Optional[Dict[str, Any]]:
    """Read only the ``meta`` block of a v2 prediction file.

    The meta block is written before ``predictions``; try to decode just the
    prefix and fall back to a full load if the meta is unusually large.
    """
    try:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read(1 << 20)
        idx = text.find('"meta"')
        if idx >= 0:
            colon = text.find(':', idx + len('"meta"'))
            if colon >= 0:
                decoder = json.JSONDecoder()
                obj, _ = decoder.raw_decode(text, colon + 1)
                if isinstance(obj, dict) and 'schema_version' in obj:
                    return obj
    except Exception:
        pass
    try:
        data = _read_json(path)
    except Exception:
        return None
    if is_v2_data(data):
        return data['meta']
    return None


def merge_stats(
        stats_list: List[Optional[Dict[str,
                                       Any]]]) -> Optional[Dict[str, Any]]:
    """Sum the stats blocks of several shard files."""
    valid = [s for s in stats_list if isinstance(s, dict)]
    if not valid:
        return None
    merged: Dict[str, Any] = {}
    total = sum(s.get('total') or 0 for s in valid)
    success = sum(s.get('success') or 0 for s in valid)
    error = sum(s.get('error') or 0 for s in valid)
    merged['total'] = total
    merged['success'] = success
    merged['error'] = error

    error_by_type: Dict[str, int] = {}
    for s in valid:
        for k, v in (s.get('error_by_type') or {}).items():
            error_by_type[k] = error_by_type.get(k, 0) + (v or 0)
    merged['error_by_type'] = error_by_type

    finish: Dict[str, int] = {}
    for s in valid:
        for k, v in (s.get('finish_reason') or {}).items():
            finish[k] = finish.get(k, 0) + (v or 0)
    merged['finish_reason'] = finish

    tokens = {
        'input': 0,
        'output': 0,
        'reasoning': 0,
        'content': 0,
        'source': {
            'response': 0,
            'local': 0
        }
    }
    for s in valid:
        t = s.get('tokens') or {}
        for k in ('input', 'output', 'reasoning', 'content'):
            if t.get(k) is not None:
                tokens[k] += t[k]
        src = t.get('source') or {}
        for k in ('response', 'local'):
            tokens['source'][k] += src.get(k) or 0
    merged['tokens'] = tokens

    cost_total = 0.0
    currency = None
    basis = None
    has_cost = False
    for s in valid:
        c = s.get('cost') or {}
        if c.get('total') is not None:
            cost_total += c['total']
            has_cost = True
            currency = currency or c.get('currency')
            basis = basis or c.get('basis')
    merged['cost'] = ({
        'total': round(cost_total, 8),
        'currency': currency,
        'basis': basis,
    } if has_cost else None)

    wall = sum(s.get('wall_time_s') or 0 for s in valid)
    merged['wall_time_s'] = wall if wall else None

    latencies = [
        s.get('latency_ms') for s in valid
        if isinstance(s.get('latency_ms'), dict)
    ]
    if latencies:
        means = [
            lat.get('mean') for lat in latencies if lat.get('mean') is not None
        ]
        if means:
            merged['latency_ms'] = {
                'mean': sum(means) / len(means),
                'p50': None,
                'p95': None,
                'max': max((lat.get('max') or 0) for lat in latencies),
            }
    if 'duplicate_uid_count' in valid[0]:
        merged['duplicate_uid_count'] = sum(
            s.get('duplicate_uid_count') or 0 for s in valid)
    return merged


def load_prediction_meta(path: str) -> Optional[Dict[str, Any]]:
    """Load only the ``meta`` block of a prediction file.

    Returns ``None`` for v1 files.  Sharded files are merged (stats summed).
    """
    paths = find_prediction_paths(path)
    if not paths:
        return None
    metas = [_extract_meta_only(p) for p in paths]
    metas = [m for m in metas if m is not None]
    if not metas:
        return None
    if len(metas) == 1:
        return metas[0]
    merged = copy.deepcopy(metas[0])
    merged['stats'] = merge_stats([m.get('stats') for m in metas])
    return merged


def prediction_file_hash(path: str) -> Optional[str]:
    """sha256 of a prediction file (or combined shards)."""
    paths = find_prediction_paths(path)
    if not paths:
        return None
    h = hashlib.sha256()
    for p in paths:
        try:
            with open(p, 'rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
        except OSError:
            return None
    return 'sha256:' + h.hexdigest()


def prediction_meta_hash(path: str) -> Optional[str]:
    """Hash of the prediction meta block (used by summary input_digest)."""
    meta = load_prediction_meta(path)
    if meta is None:
        return None
    payload = json.dumps(meta, sort_keys=True, ensure_ascii=False, default=str)
    return 'sha256:' + hashlib.sha256(payload.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# Details (usage / cost / timing)
# ---------------------------------------------------------------------------


def compute_local_usage(model: Any, prompt_text: str, reasoning: str,
                        content: str) -> Optional[Dict[str, Any]]:
    """Compute local token usage with the model's real tokenizer, if any."""
    if model is None:
        return None
    is_api = getattr(model, 'is_api', False)

    if is_api:
        tokenizer = getattr(model, 'tokenizer', None)
        tokenizer_type = getattr(model, 'tokenizer_type', None)
        if tokenizer is None or tokenizer_type not in ('tiktoken', 'hf'):
            return None
        name = getattr(model, 'tokenizer_path', None)
        if not isinstance(name, str):
            name = None

        def _count(text: str) -> Optional[int]:
            if not text:
                return 0
            try:
                if tokenizer_type == 'tiktoken':
                    value = len(tokenizer.encode(text, disallowed_special=()))
                else:
                    value = len(tokenizer(text).input_ids)
            except Exception:
                return None
            return value if isinstance(value, int) else None
    else:
        name = getattr(model, 'path', None)
        if not isinstance(name, str):
            name = None

        def _count(text: str) -> Optional[int]:
            if not text:
                return 0
            try:
                value = int(model.get_token_len(text))
            except Exception:
                return None
            return value

    input_tokens = _count(prompt_text)
    output_tokens = _count((reasoning or '') + (content or ''))
    reasoning_tokens = _count(reasoning) if reasoning else 0
    content_tokens = _count(content) if content else 0
    if input_tokens is None or output_tokens is None:
        return None
    return {
        'input_tokens': input_tokens,
        'output_tokens': output_tokens,
        'reasoning_tokens': reasoning_tokens,
        'content_tokens': content_tokens,
        'tokenizer': name,
    }


def compute_cost(
        usage: Optional[Dict[str, Any]],
        pricing: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not pricing or not isinstance(usage, dict):
        return None
    source = None
    if usage.get('response'):
        source = 'response'
    elif usage.get('local'):
        source = 'local'
    if source is None:
        return None
    u = usage[source] or {}
    input_tokens = u.get('input_tokens') or 0
    output_tokens = u.get('output_tokens') or 0
    unit = pricing.get('unit', 'per_1m_tokens')
    if unit in ('per_1m_tokens', 'per_million_tokens'):
        scale = 1e6
    elif unit in ('per_1k_tokens', 'per_thousand_tokens'):
        scale = 1e3
    else:
        scale = 1
    p_in = pricing.get('input') or 0
    p_out = pricing.get('output') or 0
    input_cost = input_tokens / scale * p_in
    output_cost = output_tokens / scale * p_out
    total = input_cost + output_cost
    return {
        'total': round(total, 8),
        'input': round(input_cost, 8),
        'output': round(output_cost, 8),
        'currency': pricing.get('currency', 'USD'),
        'basis': source,
        'pricing': dict(pricing),
    }


def build_details(result: GenerationResult,
                  model: Any = None,
                  prompt: Any = None,
                  pricing: Optional[Dict[str, Any]] = None,
                  queue_ms: Optional[float] = None,
                  wall_ms: Optional[float] = None) -> Dict[str, Any]:
    """Build the ``details`` block of a sample record."""
    prompt_text = prompt_to_text(prompt)
    local = compute_local_usage(model, prompt_text, result.reasoning,
                                result.content)
    usage = {
        'response': result.usage if result.usage else None,
        'local': local,
    }
    cost = {
        'response': result.raw_cost,
        'computed': compute_cost(usage, pricing),
    }
    client_timing = dict(result.timing or {})
    if queue_ms is not None:
        client_timing.setdefault('queue_ms', round(queue_ms, 2))
    if wall_ms is not None:
        client_timing.setdefault('wall_ms', round(wall_ms, 2))
    timing = {
        'client': client_timing or None,
        'server': result.timing_server,
    }
    return {
        'usage': usage,
        'cost': cost,
        'timing': timing,
        'request_id': result.request_id,
    }


def raw_record_from_result(result: GenerationResult,
                           idx: int,
                           sample_uid: Optional[str] = None) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        'schema_version': '1',
        'idx': idx,
        'sample_uid': sample_uid,
        'provider': result.provider,
        'api_style': result.api_style,
        'response': result.raw_response,
        'error': result.error,
    }
    if result.raw_response_text is not None:
        record['response_text'] = result.raw_response_text[:8192]
    return record


# ---------------------------------------------------------------------------
# Meta and stats
# ---------------------------------------------------------------------------

_OPENCOMPASS_INFO_CACHE: Optional[Dict[str, Any]] = None


def get_opencompass_info() -> Dict[str, Any]:
    global _OPENCOMPASS_INFO_CACHE
    if _OPENCOMPASS_INFO_CACHE is not None:
        return dict(_OPENCOMPASS_INFO_CACHE)
    version = None
    try:
        import opencompass
        version = getattr(opencompass, '__version__', None)
    except Exception:
        pass
    git_commit = None
    git_dirty = None
    try:
        repo_dir = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
        git_commit = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=repo_dir,
            stderr=subprocess.DEVNULL,
            timeout=5).decode().strip()
        status = subprocess.check_output(['git', 'status', '--porcelain'],
                                         cwd=repo_dir,
                                         stderr=subprocess.DEVNULL,
                                         timeout=5).decode()
        git_dirty = bool(status.strip())
    except Exception:
        pass
    _OPENCOMPASS_INFO_CACHE = {
        'version': version,
        'git_commit': git_commit,
        'git_dirty': git_dirty,
    }
    return dict(_OPENCOMPASS_INFO_CACHE)


def _type_name(cfg: Any) -> Optional[str]:
    if not isinstance(cfg, dict):
        return None
    t = cfg.get('type')
    if t is None:
        return None
    if isinstance(t, str):
        return t
    if isinstance(t, type):
        return f'{t.__module__}.{t.__qualname__}'
    return str(t)


def _abbr_from_cfg(cfg: Any, kind: str) -> Optional[str]:
    if not isinstance(cfg, dict):
        return None
    if 'abbr' in cfg:
        return cfg['abbr']
    try:
        if kind == 'model':
            from .abbr import model_abbr_from_cfg
            return model_abbr_from_cfg(cfg)
        from .abbr import dataset_abbr_from_cfg
        return dataset_abbr_from_cfg(cfg)
    except Exception:
        return cfg.get('path')


def build_model_meta(model_cfg: Any,
                     think_tag: Optional[str] = None,
                     max_out_len: Optional[int] = None) -> Dict[str, Any]:
    cfg = model_cfg if isinstance(model_cfg, dict) else {}
    if think_tag is None:
        think_tag = cfg.get('think_tag', '</think>')
    generation_kwargs = cfg.get('generation_kwargs') or {}
    return {
        'abbr':
        _abbr_from_cfg(cfg, 'model'),
        'type':
        _type_name(cfg),
        'path':
        cfg.get('path'),
        'think_tag':
        think_tag,
        'max_out_len':
        max_out_len if max_out_len is not None else cfg.get('max_out_len'),
        'generation_kwargs':
        serialize_value(generation_kwargs),
        'config':
        sanitize_config(cfg),
    }


def build_dataset_meta(dataset_cfg: Any,
                       num_samples: Optional[int] = None) -> Dict[str, Any]:
    cfg = dataset_cfg if isinstance(dataset_cfg, dict) else {}
    infer_cfg = cfg.get('infer_cfg')
    reader_cfg = cfg.get('reader_cfg')
    eval_cfg = cfg.get('eval_cfg')
    return {
        'abbr': _abbr_from_cfg(cfg, 'dataset'),
        'type': _type_name(cfg),
        'path': cfg.get('path'),
        'num_samples': num_samples,
        'config': sanitize_config(cfg),
        'reader_cfg': sanitize_config(reader_cfg) if reader_cfg else None,
        'infer_cfg': sanitize_config(infer_cfg) if infer_cfg else None,
        'eval_cfg': sanitize_config(eval_cfg) if eval_cfg else None,
    }


def partition_info_from_cfg(dataset_cfg: Any,
                            num_samples: Optional[int] = None
                            ) -> Dict[str, Any]:
    cfg = dataset_cfg if isinstance(dataset_cfg, dict) else {}
    abbr = _abbr_from_cfg(cfg, 'dataset') or ''
    reader_cfg = cfg.get('reader_cfg') or {}
    test_range = reader_cfg.get('test_range') if isinstance(reader_cfg,
                                                            dict) else None
    idx_range = [0, num_samples]
    index = 0
    total = 1
    if test_range:
        match = re.search(r'\[(\d*):(\d*)\]', str(test_range))
        if match:
            start = int(match.group(1)) if match.group(1) else 0
            end = int(match.group(2)) if match.group(2) else None
            idx_range = [start, end]
        suffix = re.search(r'_(\d+)$', abbr)
        if suffix:
            index = int(suffix.group(1))
            total = None
    return {
        'partition_index': index,
        'partition_total': total,
        'partition_idx_range': idx_range,
    }


def build_meta_context(model_cfg: Any = None,
                       dataset_cfg: Any = None,
                       task_type: Optional[str] = None,
                       inferencer_name: Optional[str] = None,
                       config_ref: Optional[Dict[str, Any]] = None,
                       num_samples: Optional[int] = None,
                       think_tag: Optional[str] = None,
                       max_out_len: Optional[int] = None) -> Dict[str, Any]:
    model_meta = build_model_meta(model_cfg,
                                  think_tag=think_tag,
                                  max_out_len=max_out_len)
    if think_tag is None and model_meta.get('think_tag'):
        think_tag = model_meta['think_tag']
    return {
        'schema_version': SCHEMA_VERSION,
        'opencompass': get_opencompass_info(),
        'task': {
            'type': task_type,
            'inferencer': inferencer_name,
            'partition': partition_info_from_cfg(dataset_cfg, num_samples),
        },
        'model': model_meta,
        'dataset': build_dataset_meta(dataset_cfg, num_samples=num_samples),
        'config_ref': config_ref,
    }


def _percentile(sorted_values: List[float], q: float) -> Optional[float]:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos -
                                                                          lo)


def compute_stats(records: List[Dict[str, Any]],
                  wall_time_s: Optional[float] = None) -> Dict[str, Any]:
    total = len(records)
    success = 0
    error = 0
    error_by_type: Dict[str, int] = {}
    finish_reason: Dict[str, int] = {
        'stop': 0,
        'length': 0,
        'content_filter': 0,
        'error': 0,
        'null': 0,
    }
    tokens = {
        'input': 0,
        'output': 0,
        'reasoning': 0,
        'content': 0,
        'source': {
            'response': 0,
            'local': 0
        }
    }
    cost_total = 0.0
    cost_currency = None
    cost_basis = None
    has_cost = False
    latencies: List[float] = []
    wall_ms_total = 0.0
    has_wall = False
    duplicate_uid_count = 0

    for record in records:
        if not isinstance(record, dict):
            continue
        if is_error_record(record):
            error += 1
            err = record.get('error') or {}
            etype = err.get('type') if isinstance(err, dict) else None
            if etype:
                error_by_type[etype] = error_by_type.get(etype, 0) + 1
        else:
            success += 1

        fr = record.get('finish_reason')
        if fr is None:
            finish_reason['null'] = finish_reason.get('null', 0) + 1
        else:
            finish_reason[fr] = finish_reason.get(fr, 0) + 1

        details = record.get('details') or {}
        usage = details.get('usage') or {}
        response_usage = usage.get('response')
        local_usage = usage.get('local')
        src = response_usage if response_usage else local_usage
        if isinstance(src, dict):
            if response_usage:
                tokens['source']['response'] += 1
            else:
                tokens['source']['local'] += 1
            for key in ('input', 'output', 'reasoning', 'content'):
                value = src.get(f'{key}_tokens')
                if value is not None:
                    tokens[key] += value

        cost = details.get('cost') or {}
        computed = cost.get('computed')
        response_cost = cost.get('response')
        if isinstance(computed, dict) and computed.get('total') is not None:
            cost_total += computed['total']
            has_cost = True
            cost_currency = cost_currency or computed.get('currency')
            cost_basis = cost_basis or 'computed'
        elif isinstance(response_cost, (int, float)):
            cost_total += response_cost
            has_cost = True
            cost_basis = cost_basis or 'response'

        timing = details.get('timing') or {}
        client = timing.get('client') or {}
        latency = client.get('latency_ms')
        if isinstance(latency, (int, float)):
            latencies.append(latency)
        wall = client.get('wall_ms')
        if isinstance(wall, (int, float)):
            wall_ms_total += wall
            has_wall = True

    stats: Dict[str, Any] = {
        'total':
        total,
        'success':
        success,
        'error':
        error,
        'error_by_type':
        error_by_type,
        'finish_reason':
        finish_reason,
        'tokens':
        tokens,
        'cost': ({
            'total': round(cost_total, 8),
            'currency': cost_currency,
            'basis': cost_basis,
        } if has_cost else None),
        'latency_ms':
        None,
        'wall_time_s':
        wall_time_s if wall_time_s is not None else
        (round(wall_ms_total / 1000.0, 3) if has_wall else None),
    }
    if latencies:
        sorted_lat = sorted(latencies)
        stats['latency_ms'] = {
            'mean': round(sum(sorted_lat) / len(sorted_lat), 2),
            'p50': round(_percentile(sorted_lat, 0.5), 2),
            'p95': round(_percentile(sorted_lat, 0.95), 2),
            'max': round(sorted_lat[-1], 2),
        }
    if duplicate_uid_count:
        stats['duplicate_uid_count'] = duplicate_uid_count
    return stats


def build_prediction_meta(records: List[Dict[str, Any]],
                          meta_context: Optional[Dict[str, Any]] = None,
                          created_at: Optional[str] = None,
                          finished_at: Optional[str] = None,
                          wall_time_s: Optional[float] = None,
                          duplicate_uid_count: int = 0) -> Dict[str, Any]:
    now = datetime.now().astimezone().isoformat(timespec='seconds')
    meta: Dict[str, Any] = {
        'schema_version': SCHEMA_VERSION,
        'created_at': created_at or now,
        'finished_at': finished_at or now,
        'opencompass': get_opencompass_info(),
    }
    if meta_context:
        meta.update(copy.deepcopy(meta_context))
    meta['schema_version'] = SCHEMA_VERSION
    meta.setdefault('opencompass', get_opencompass_info())
    stats = compute_stats(records, wall_time_s=wall_time_s)
    if duplicate_uid_count:
        stats['duplicate_uid_count'] = duplicate_uid_count
    meta['stats'] = stats
    return meta


def build_record_from_generation_result(
        result: GenerationResult,
        idx: int,
        origin_prompt: Any = None,
        gold: Any = None,
        *,
        model: Any = None,
        prompt_template: Any = None,
        pricing: Optional[Dict[str, Any]] = None,
        dataset_abbr: Optional[str] = None,
        dataset_row: Any = None,
        input_columns: Optional[List[str]] = None,
        output_column: Optional[str] = None,
        dump_details: bool = True,
        raw_ref: Optional[dict] = None,
        wall_ms: Optional[float] = None,
        queue_ms: Optional[float] = None,
        sample_uid: Optional[str] = None,
        prompt_hash: Optional[str] = None) -> Dict[str, Any]:
    """Build a v2 sample record from a GenerationResult."""
    if sample_uid is None:
        sample_uid = compute_sample_uid(dataset_abbr, dataset_row,
                                        input_columns, output_column)
    if prompt_hash is None:
        prompt_hash = compute_prompt_hash(
            prompt_template if prompt_template is not None else origin_prompt)

    details = None
    if dump_details:
        details = build_details(result,
                                model=model,
                                prompt=origin_prompt,
                                pricing=pricing,
                                queue_ms=queue_ms,
                                wall_ms=wall_ms)

    extra = getattr(result, 'extra', None)

    if result.error is not None:
        return build_sample_record(
            idx,
            origin_prompt=origin_prompt,
            prediction={
                'content': '',
                'reasoning': ''
            },
            gold=gold,
            sample_uid=sample_uid,
            prompt_hash=prompt_hash,
            status='error',
            error=result.error,
            finish_reason='error',
            finish_reason_raw=None,
            details=details,
            raw_ref=raw_ref,
            extra=extra,
        )

    if result.legacy_value is not None:
        prediction = result.legacy_value
    else:
        prediction = {
            'content': result.content or '',
            'reasoning': result.reasoning or ''
        }
    return build_sample_record(
        idx,
        origin_prompt=origin_prompt,
        prediction=prediction,
        gold=gold,
        sample_uid=sample_uid,
        prompt_hash=prompt_hash,
        status='success',
        error=None,
        finish_reason=result.finish_reason,
        finish_reason_raw=result.finish_reason_raw,
        details=details,
        raw_ref=raw_ref,
        extra=extra,
    )
