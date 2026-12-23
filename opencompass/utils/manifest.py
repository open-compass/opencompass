"""Work directory manifest (R10).

``manifest.jsonl`` is an append-only event stream recording the artifacts
written into a work_dir (predictions, eval results, summaries, removals).
``manifest.json`` is a folded snapshot that can always be rebuilt from the
jsonl stream or by scanning the disk.
"""

import copy
import hashlib
import json
import os
import os.path as osp
import re
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional

MANIFEST_JSONL = 'manifest.jsonl'
MANIFEST_JSON = 'manifest.json'

# Top-level keys that are volatile run parameters and should not affect the
# semantic config hash.
_VOLATILE_KEYS = {
    'work_dir',
    'lazy',
    'lark_bot_url',
    'config_ref',
}

# Keys matching this pattern are treated as secrets.
_SECRET_KEY_PATTERN = re.compile(
    r'(^|_)(api_?key|key|token|secret|password|authorization|cookie)($|_)',
    re.IGNORECASE)

_MAX_SANITIZE_DEPTH = 32


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def is_secret_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    return bool(_SECRET_KEY_PATTERN.search(key))


def serialize_value(value: Any, depth: int = 0) -> Any:
    """Convert arbitrary config values into JSON-serializable data."""
    if depth > _MAX_SANITIZE_DEPTH:
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {
            str(k): serialize_value(v, depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [serialize_value(v, depth + 1) for v in value]
    if isinstance(value, type):
        return f'{value.__module__}.{value.__qualname__}'
    if callable(value):
        module = getattr(value, '__module__', '')
        name = getattr(value, '__qualname__',
                       getattr(value, '__name__', repr(value)))
        return f'{module}.{name}' if module else str(name)
    return repr(value)


def sanitize_config(value: Any, depth: int = 0) -> Any:
    """Recursively mask secret values in a config structure."""
    if depth > _MAX_SANITIZE_DEPTH:
        return '***'
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            if is_secret_key(k):
                result[str(k)] = '***'
            elif str(k).lower() == 'headers' and isinstance(v, dict):
                result[str(k)] = {str(hk): '***' for hk in v}
            else:
                result[str(k)] = sanitize_config(v, depth + 1)
        return result
    if isinstance(value, (list, tuple, set)):
        return [sanitize_config(v, depth + 1) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, type):
        return f'{value.__module__}.{value.__qualname__}'
    if callable(value):
        module = getattr(value, '__module__', '')
        name = getattr(value, '__qualname__',
                       getattr(value, '__name__', repr(value)))
        return f'{module}.{name}' if module else str(name)
    return repr(value)


def strip_secrets(value: Any, depth: int = 0) -> Any:
    """Remove secret fields before hashing a config."""
    if depth > _MAX_SANITIZE_DEPTH:
        return None
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            if is_secret_key(k):
                continue
            if str(k).lower() == 'headers' and isinstance(v, dict):
                continue
            result[str(k)] = strip_secrets(v, depth + 1)
        return result
    if isinstance(value, (list, tuple, set)):
        return [strip_secrets(v, depth + 1) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, type):
        return f'{value.__module__}.{value.__qualname__}'
    if callable(value):
        module = getattr(value, '__module__', '')
        name = getattr(value, '__qualname__',
                       getattr(value, '__name__', repr(value)))
        return f'{module}.{name}' if module else str(name)
    return repr(value)


def compute_config_hash(cfg: Any,
                        exclude_keys: Optional[List[str]] = None) -> str:
    """Compute a canonical sha256 hash of a config's semantic fields."""
    exclude = set(_VOLATILE_KEYS)
    if exclude_keys:
        exclude.update(exclude_keys)
    if isinstance(cfg, dict):
        semantic = {
            k: v
            for k, v in cfg.items() if k not in exclude
        }
    else:
        semantic = cfg
    stripped = strip_secrets(semantic)
    payload = json.dumps(stripped, sort_keys=True, ensure_ascii=False,
                         default=str)
    return 'sha256:' + hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _lock(work_dir: str):
    """Best-effort inter-process lock on POSIX; no-op elsewhere."""
    try:
        import fcntl
    except ImportError:
        fcntl = None
    os.makedirs(work_dir, exist_ok=True)
    lock_path = osp.join(work_dir, '.manifest.lock')

    class _Ctx:

        def __enter__(self):
            self._f = open(lock_path, 'a+')
            if fcntl is not None:
                try:
                    fcntl.flock(self._f.fileno(), fcntl.LOCK_EX)
                except Exception:
                    pass
            return self

        def __exit__(self, exc_type, exc, tb):
            try:
                if fcntl is not None:
                    try:
                        fcntl.flock(self._f.fileno(), fcntl.LOCK_UN)
                    except Exception:
                        pass
            finally:
                self._f.close()

    return _Ctx()


def _json_default(obj: Any) -> Any:
    return serialize_value(obj)


def _read_events(jsonl_path: str) -> List[Dict[str, Any]]:
    events = []
    if not osp.exists(jsonl_path):
        return events
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                # corrupt line (typically a truncated last line): drop it
                continue
    return events


def _fold_events(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    snapshot: Dict[str, Any] = {
        'schema_version': '1',
        'updated_at': now_iso(),
        'configs': {},
        'predictions': {},
        'results': {},
        'summaries': [],
        'removed': [],
    }
    for event in events:
        kind = event.get('kind')
        if kind == 'infer':
            key = f"{event.get('model')}/{event.get('dataset')}"
            snapshot['predictions'][key] = event
            if event.get('config_path'):
                snapshot['configs'][event['config_path']] = {
                    'config_hash': event.get('config_hash'),
                    'ts': event.get('ts'),
                }
        elif kind == 'eval':
            key = f"{event.get('model')}/{event.get('dataset')}"
            entries = snapshot['results'].setdefault(key, [])
            entries = [
                e for e in entries if e.get('path') != event.get('path')
            ]
            entries.append(event)
            snapshot['results'][key] = entries
            if event.get('config_path'):
                snapshot['configs'][event['config_path']] = {
                    'config_hash': event.get('config_hash'),
                    'ts': event.get('ts'),
                }
        elif kind == 'summary':
            snapshot['summaries'].append(event)
        elif kind == 'removed':
            snapshot['removed'].append(event)
            removed_paths = set(event.get('paths') or [])
            for key, pred in list(snapshot['predictions'].items()):
                if pred.get('path') in removed_paths:
                    snapshot['predictions'].pop(key, None)
            for key, entries in list(snapshot['results'].items()):
                kept = [e for e in entries if e.get('path') not in removed_paths]
                if kept:
                    snapshot['results'][key] = kept
                else:
                    snapshot['results'].pop(key, None)
    snapshot['updated_at'] = now_iso()
    return snapshot


def _write_snapshot(work_dir: str, snapshot: Dict[str, Any]) -> None:
    path = osp.join(work_dir, MANIFEST_JSON)
    fd, tmp_path = tempfile.mkstemp(dir=work_dir, prefix='.manifest_',
                                    suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=2,
                      default=_json_default)
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def append_event(work_dir: str, event: Dict[str, Any]) -> Dict[str, Any]:
    """Append one event to ``manifest.jsonl`` and refresh the snapshot."""
    os.makedirs(work_dir, exist_ok=True)
    event = dict(event)
    event.setdefault('ts', now_iso())
    jsonl_path = osp.join(work_dir, MANIFEST_JSONL)
    line = json.dumps(event, ensure_ascii=False, default=_json_default)
    with _lock(work_dir):
        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
        events = _read_events(jsonl_path)
        snapshot = _fold_events(events)
        _write_snapshot(work_dir, snapshot)
    return event


def load_manifest(work_dir: str) -> Optional[Dict[str, Any]]:
    """Load the folded snapshot, falling back to folding the jsonl stream."""
    path = osp.join(work_dir, MANIFEST_JSON)
    if osp.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    jsonl_path = osp.join(work_dir, MANIFEST_JSONL)
    if osp.exists(jsonl_path):
        return _fold_events(_read_events(jsonl_path))
    return None


def _rel(path: str, work_dir: str) -> str:
    try:
        return osp.relpath(path, work_dir).replace(os.sep, '/')
    except Exception:
        return path


def rebuild_manifest(work_dir: str) -> Dict[str, Any]:
    """Rebuild the manifest snapshot by scanning the work_dir on disk."""
    events: List[Dict[str, Any]] = []
    ts = now_iso()

    pred_root = osp.join(work_dir, 'predictions')
    if osp.isdir(pred_root):
        for model in sorted(os.listdir(pred_root)):
            model_dir = osp.join(pred_root, model)
            if not osp.isdir(model_dir):
                continue
            for fname in sorted(os.listdir(model_dir)):
                if not fname.endswith('.json') or fname.startswith('tmp_'):
                    continue
                path = osp.join(model_dir, fname)
                dataset = fname[:-len('.json')]
                stats = None
                raw_rel = None
                try:
                    from .prediction import load_prediction_meta
                    meta = load_prediction_meta(path)
                except Exception:
                    meta = None
                if meta:
                    stats = meta.get('stats')
                for suffix in ('.raw.jsonl.zst', '.raw.jsonl.gz',
                               '.raw.jsonl'):
                    candidate = osp.join(model_dir,
                                         dataset + suffix)
                    if osp.exists(candidate):
                        raw_rel = _rel(candidate, work_dir)
                        break
                events.append({
                    'ts': ts,
                    'kind': 'infer',
                    'model': model,
                    'dataset': dataset,
                    'path': _rel(path, work_dir),
                    'raw': raw_rel,
                    'config_hash': None,
                    'config_path': None,
                    'status': 'success',
                    'stats': stats,
                })

    results_root = osp.join(work_dir, 'results')
    if osp.isdir(results_root):
        for model in sorted(os.listdir(results_root)):
            model_dir = osp.join(results_root, model)
            if not osp.isdir(model_dir):
                continue
            for fname in sorted(os.listdir(model_dir)):
                if not fname.endswith('.json') or fname.startswith('tmp_'):
                    continue
                path = osp.join(model_dir, fname)
                events.append({
                    'ts': ts,
                    'kind': 'eval',
                    'model': model,
                    'dataset': fname[:-len('.json')],
                    'path': _rel(path, work_dir),
                    'prediction_path': None,
                    'config_hash': None,
                })

    summary_root = osp.join(work_dir, 'summary')
    if osp.isdir(summary_root):
        for fname in sorted(os.listdir(summary_root)):
            if fname.startswith('summary_') and fname.endswith(
                    '_details.md'):
                stem = fname[:-len('_details.md')]
                paths = []
                for ext in ('.csv', '.md', '_details.md'):
                    candidate = osp.join(summary_root, stem + ext)
                    if osp.exists(candidate):
                        paths.append(_rel(candidate, work_dir))
                events.append({
                    'ts': ts,
                    'kind': 'summary',
                    'paths': paths,
                    'scope': {
                        'models': None,
                        'datasets': None
                    },
                    'input_digest': None,
                    'input_count': None,
                    'summarizer_config_hash': None,
                    'status': 'success',
                })

    snapshot = _fold_events(events)
    _write_snapshot(work_dir, snapshot)
    return snapshot


def last_summary_event(work_dir: str) -> Optional[Dict[str, Any]]:
    snapshot = load_manifest(work_dir)
    if not snapshot:
        return None
    summaries = snapshot.get('summaries') or []
    return summaries[-1] if summaries else None
