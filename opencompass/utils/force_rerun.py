"""CLI ``-f / --force`` cleanup logic (R4).

The cleanup runs before partitioners / tasks are built, so all existing
"skip if output exists" checks keep working unchanged.
"""

import json
import os
import os.path as osp
import re
import shutil
from datetime import datetime
from typing import Any, Dict, List, Optional

from .abbr import dataset_abbr_from_cfg, model_abbr_from_cfg


def validate_force_args(force: Optional[str],
                        mode: str,
                        reuse: Any,
                        logger=None) -> Optional[str]:
    """Validate the ``-f`` / ``-m`` / ``-r`` combination.

    Returns the effective force value (``None`` if it should be ignored).
    """
    if not force:
        return None
    if mode == 'viz':
        raise ValueError('`-f/--force` cannot be used with `-m viz`.')
    if not reuse:
        if logger is not None:
            logger.warning(
                '`-f/--force` is ignored because `-r/--reuse` is not set '
                '(a fresh work_dir has no previous outputs to force).')
        return None
    if force == 'infer' and mode == 'eval':
        raise ValueError('`-f infer` requires `-m all` or `-m infer`.')
    if force == 'error' and mode == 'eval':
        raise ValueError('`-f error` requires `-m all` or `-m infer`.')
    if force == 'eval' and mode == 'infer':
        raise ValueError('`-f eval` cannot be used with `-m infer`.')
    return force


def _pattern_list(dataset_abbr: str, kind: str) -> List[str]:
    ds = re.escape(dataset_abbr)
    if kind == 'infer':
        return [
            rf'^{ds}\.json$',
            rf'^{ds}_\d+\.json$',
            rf'^{ds}\.raw\.jsonl\.(zst|gz)$',
            rf'^{ds}_\d+\.raw\.jsonl\.(zst|gz)$',
            rf'^tmp_{ds}\.jsonl$',
            rf'^tmp_{ds}_\d+\.jsonl$',
        ]
    if kind == 'eval':
        return [
            rf'^{ds}\.json$',
            rf'^{ds}_\d+\.json$',
            rf'^{ds}_replica\d+(_[A-Za-z0-9_]+)?\.json$',
            rf'^{ds}_llm_judge_replica\d+(_[A-Za-z0-9_]+)?\.json$',
            rf'^{ds}_replica\d+(_[A-Za-z0-9_]+)?\.jsonl$',
            rf'^tmp_{ds}\.jsonl$',
            rf'^tmp_{ds}_\d+\.jsonl$',
            rf'^tmp_{ds}_replica\d+.*\.jsonl$',
            rf'^tmp_{ds}_llm_judge_replica\d+.*\.jsonl$',
        ]
    return []


def _matching_files(directory: str, dataset_abbr: str, kind: str) -> List[str]:
    if not osp.isdir(directory):
        return []
    patterns = [re.compile(p) for p in _pattern_list(dataset_abbr, kind)]
    matched = []
    for name in os.listdir(directory):
        if any(p.match(name) for p in patterns):
            matched.append(osp.join(directory, name))
    return sorted(matched)


def collect_force_paths(work_dir: str, model_cfgs: List[Dict[str, Any]],
                        dataset_cfgs: List[Dict[str, Any]],
                        force: str) -> List[str]:
    """Compute the exact files to clean for the given force mode."""
    paths: List[str] = []
    for model_cfg in model_cfgs:
        model_abbr = model_abbr_from_cfg(model_cfg)
        pred_dir = osp.join(work_dir, 'predictions', model_abbr)
        results_dir = osp.join(work_dir, 'results', model_abbr)
        for dataset_cfg in dataset_cfgs:
            dataset_abbr = dataset_abbr_from_cfg(dataset_cfg)
            if force == 'infer':
                paths.extend(_matching_files(pred_dir, dataset_abbr, 'infer'))
                paths.extend(_matching_files(results_dir, dataset_abbr,
                                             'eval'))
            elif force == 'eval':
                paths.extend(_matching_files(results_dir, dataset_abbr,
                                             'eval'))
            elif force == 'error':
                paths.extend(_matching_files(results_dir, dataset_abbr,
                                             'eval'))
    # dedupe, keep order
    seen = set()
    unique = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def _backup_in_place(path: str, timestamp: str) -> str:
    """Rename ``path`` to ``<path>.bak.<timestamp>`` and return new path."""
    dest = f'{path}.bak.{timestamp}'
    counter = 1
    while osp.exists(dest):
        dest = f'{path}.bak.{timestamp}_{counter}'
        counter += 1
    os.makedirs(osp.dirname(path) or '.', exist_ok=True)
    shutil.move(path, dest)
    return dest


def _filter_tmp_keep_success(tmp_path: str,
                             timestamp: str,
                             logger=None) -> Optional[str]:
    """Drop error records from a tmp jsonl, backing up the original.

    Returns the backup path when the tmp was rewritten, otherwise ``None``.
    """
    from .prediction import is_error_record

    kept = []
    try:
        with open(tmp_path, encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except Exception:
                    continue
                if not isinstance(record, dict):
                    continue
                if is_error_record(record):
                    continue
                kept.append(record)
    except Exception as e:
        if logger is not None:
            logger.warning(f'Failed to read {tmp_path}: {e}')
        return None
    if len(kept) == 0 and osp.getsize(tmp_path) == 0:
        return None
    # Only rewrite when at least one line was dropped as an error.
    total_lines = 0
    try:
        with open(tmp_path, encoding='utf-8') as f:
            total_lines = sum(1 for line in f if line.strip())
    except Exception:
        total_lines = len(kept)
    if total_lines == len(kept):
        return None
    backup_path = _backup_in_place(tmp_path, timestamp)
    with open(tmp_path, 'w', encoding='utf-8') as f:
        for record in kept:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    return backup_path


def _prepare_error_rerun(work_dir: str,
                         model_cfgs: List[Dict[str, Any]],
                         dataset_cfgs: List[Dict[str, Any]],
                         timestamp: str,
                         logger=None):
    """Keep successful records in tmp jsonl; back up final files."""
    from .prediction import (is_error_record, is_v2_data,
                             load_prediction_records)

    removed = []
    backup_paths = []
    affected = []
    for model_cfg in model_cfgs:
        model_abbr = model_abbr_from_cfg(model_cfg)
        pred_dir = osp.join(work_dir, 'predictions', model_abbr)
        for dataset_cfg in dataset_cfgs:
            dataset_abbr = dataset_abbr_from_cfg(dataset_cfg)
            base = osp.join(pred_dir, f'{dataset_abbr}.json')
            root, ext = osp.splitext(base)
            candidates = []
            if osp.exists(base):
                candidates.append(base)
            else:
                i = 0
                while osp.exists(f'{root}_{i}{ext}'):
                    candidates.append(f'{root}_{i}{ext}')
                    i += 1
            if not candidates:
                # No final prediction (interrupted task): filter existing tmp
                # files directly so error samples are retried.
                dataset_affected = False
                for path in _matching_files(pred_dir, dataset_abbr, 'infer'):
                    name = osp.basename(path)
                    if not (name.startswith('tmp_')
                            and name.endswith('.jsonl')):
                        continue
                    backup_tmp = _filter_tmp_keep_success(
                        path, timestamp, logger)
                    if backup_tmp is not None:
                        removed.append(path)
                        backup_paths.append(backup_tmp)
                        dataset_affected = True
                if dataset_affected:
                    affected.append((model_cfg, dataset_cfg))
                continue
            dataset_affected = False
            for final_path in candidates:
                stem = osp.splitext(osp.basename(final_path))[0]
                try:
                    with open(final_path, encoding='utf-8') as f:
                        raw_data = json.load(f)
                except Exception as e:
                    if logger is not None:
                        logger.warning(f'Failed to read {final_path}: {e}')
                    continue
                if not is_v2_data(raw_data):
                    if logger is not None:
                        logger.info(
                            f'Skipping -f error for v1 prediction file: '
                            f'{final_path}')
                    continue
                try:
                    records = load_prediction_records(final_path,
                                                      merge_shards=False)
                except Exception as e:
                    if logger is not None:
                        logger.warning(f'Failed to read {final_path}: {e}')
                    continue
                tmp_path = osp.join(pred_dir, f'tmp_{stem}.jsonl')
                os.makedirs(pred_dir, exist_ok=True)
                if osp.exists(tmp_path):
                    backup_tmp = _backup_in_place(tmp_path, timestamp)
                    removed.append(tmp_path)
                    backup_paths.append(backup_tmp)
                with open(tmp_path, 'w', encoding='utf-8') as f:
                    for key in sorted(records.keys(),
                                      key=lambda k: (0, int(k))
                                      if str(k).isdigit() else (1, str(k))):
                        record = records[key]
                        if not isinstance(record, dict):
                            continue
                        if is_error_record(record):
                            continue
                        if 'status' not in record:
                            # v1 record: cannot tell error, keep it
                            pass
                        f.write(json.dumps(record, ensure_ascii=False) + '\n')
                backup_path = _backup_in_place(final_path, timestamp)
                removed.append(final_path)
                backup_paths.append(backup_path)
                dataset_affected = True
            if dataset_affected:
                affected.append((model_cfg, dataset_cfg))
    return removed, backup_paths, affected


def apply_force(work_dir: str,
                model_cfgs: List[Dict[str, Any]],
                dataset_cfgs: List[Dict[str, Any]],
                force: str,
                logger=None) -> List[str]:
    """Apply ``-f`` cleanup by renaming old files to ``.bak.<ts>``."""
    from .manifest import append_event

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    removed: List[str] = []
    backup_paths: List[str] = []

    if force == 'error':
        removed, backup_paths, affected = _prepare_error_rerun(
            work_dir, model_cfgs, dataset_cfgs, timestamp, logger)
        # also clean eval results for the affected datasets
        for model_cfg, dataset_cfg in affected:
            eval_paths = collect_force_paths(work_dir, [model_cfg],
                                             [dataset_cfg], 'eval')
            for path in eval_paths:
                if not osp.exists(path):
                    continue
                backup_path = _backup_in_place(path, timestamp)
                removed.append(path)
                backup_paths.append(backup_path)
    else:
        paths = collect_force_paths(work_dir, model_cfgs, dataset_cfgs, force)
        for path in paths:
            if not osp.exists(path):
                continue
            backup_path = _backup_in_place(path, timestamp)
            removed.append(path)
            backup_paths.append(backup_path)

    if removed and logger is not None:
        logger.info(f'Force ({force}) backed up {len(removed)} file(s) '
                    f'with suffix .bak.{timestamp}:')
        for path, backup_path in zip(removed, backup_paths):
            logger.info(f'  {path} -> {backup_path}')

    if removed:
        rel_paths = []
        rel_backup_paths = []
        for path, backup_path in zip(removed, backup_paths):
            try:
                rel_paths.append(
                    osp.relpath(path, work_dir).replace(os.sep, '/'))
            except Exception:
                rel_paths.append(path)
            try:
                rel_backup_paths.append(
                    osp.relpath(backup_path, work_dir).replace(os.sep, '/'))
            except Exception:
                rel_backup_paths.append(backup_path)
        try:
            append_event(
                work_dir, {
                    'kind': 'removed',
                    'force': force,
                    'backup': True,
                    'backup_suffix': f'.bak.{timestamp}',
                    'paths': rel_paths,
                    'backup_paths': rel_backup_paths,
                })
        except Exception as e:
            if logger is not None:
                logger.warning(f'Failed to append removed event: {e}')
    return removed
