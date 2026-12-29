import argparse
import json
import os
import os.path as osp
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mmengine.config import Config, ConfigDict
from mmengine.utils import mkdir_or_exist

import opencompass.datasets  # noqa: F401
from opencompass.openicl.icl_inferencer import (ParallelChatInferencer,
                                                ParallelGenInferencer)
from opencompass.registry import (ICL_INFERENCERS, ICL_PROMPT_TEMPLATES,
                                  ICL_RETRIEVERS, TASKS)
from opencompass.tasks.base import BaseTask
from opencompass.utils import (InferStatusManager, build_dataset_from_cfg,
                               build_model_from_cfg, dataset_abbr_from_cfg,
                               get_infer_output_path, get_logger,
                               model_abbr_from_cfg, task_abbr_from_cfg)


@dataclass
class _ProgressTracker:
    name: str
    total: Optional[int] = None
    completed: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def set_total(self, total: int) -> None:
        with self._lock:
            self.total = total

    def set_completed(self, completed: int) -> None:
        with self._lock:
            self.completed = completed

    def incr(self, count: int = 1) -> None:
        with self._lock:
            self.completed += count

    def remaining(self) -> Optional[int]:
        with self._lock:
            if self.total is None:
                return None
            return max(self.total - self.completed, 0)


@dataclass
class _RunningTask:
    name: str
    progress: _ProgressTracker
    future: Any


@TASKS.register_module()
class OpenICLInferConcurrentTask(BaseTask):
    """Concurrent OpenICL Inference Task for API models."""

    name_prefix = 'OpenICLInferConcurrent'
    log_subdir = 'logs/infer'
    output_subdir = 'predictions'

    def __init__(self, cfg: ConfigDict):
        super().__init__(cfg)
        run_cfg = self.model_cfgs[0].get('run_cfg', {})
        self.num_gpus = run_cfg.get('num_gpus', 0)
        self.num_procs = run_cfg.get('num_procs', 1)
        self.logger = get_logger()
        self.dump_only_message_path = cfg.get('dump_only_message_path', None)
        self.poll_interval = cfg.get('poll_interval', 1.0)
        self.log_interval = cfg.get('log_interval', 30.0)
        # v2 prediction options (may also be set by cli/main.py)
        self.dump_pred_details = cfg.get('dump_pred_details', True)
        self.raw_store = cfg.get('raw_store', 'on')
        self.on_infer_error = cfg.get('on_infer_error', 'record')
        self.max_error_rate = cfg.get('max_error_rate', 1.0)
        self._dataset_stats: Dict[str, Dict[str, Any]] = {}

    def get_command(self, cfg_path, template):
        sys.path.append(os.getcwd())
        script_path = __file__
        backend_keys = ['VLLM', 'Lmdeploy']
        use_backend = any(
            key in str(self.model_cfgs[0].get('type', ''))
            or key in str(self.model_cfgs[0].get('llm', {}).get('type', ''))
            for key in backend_keys)
        python = sys.executable
        if self.num_gpus > 1 and not use_backend:
            port = random.randint(12000, 32000)
            command = (
                f'{python} -m torch.distributed.run --master_port={port} '
                f'--nproc_per_node {self.num_procs} '
                f'{script_path} {cfg_path}')
        else:
            command = f'{python} {script_path} {cfg_path}'

        return template.format(task_cmd=command)

    def run(self, cur_model=None, cur_model_abbr=None):
        self.logger.info(f'Task {task_abbr_from_cfg(self.cfg)}')
        self._dataset_stats = {}
        failed_tasks = []
        for model_cfg, dataset_cfgs in zip(self.model_cfgs, self.dataset_cfgs):

            self.model_cfg = model_cfg
            if cur_model and cur_model_abbr == model_abbr_from_cfg(model_cfg):
                self.model = cur_model
            else:
                self.model = build_model_from_cfg(model_cfg)

            tasks = []
            for dataset_cfg in dataset_cfgs:
                out_path = get_infer_output_path(
                    model_cfg, dataset_cfg,
                    osp.join(self.work_dir, 'predictions'))
                if osp.exists(out_path):
                    continue
                tasks.append(dataset_cfg)

            if not tasks:
                continue

            # Default concurrent controls from run_cfg or model config.
            max_workers = model_cfg.get('max_workers',
                                        self._default_max_workers())
            max_workers = max(1, int(max_workers))

            tokens = threading.Semaphore(max_workers)
            self.logger.info(
                f'Concurrent infer settings: max_workers={max_workers}.')

            failed_tasks.extend(
                self._run_task_group(model_cfg, tasks, tokens, max_workers))

        if failed_tasks:
            failed_task_names = ', '.join(failed_tasks)
            raise RuntimeError(
                f'Concurrent inference failed for {len(failed_tasks)} '
                f'dataset task(s): {failed_task_names}')

    def _default_max_workers(self) -> int:
        cpu_count = os.cpu_count() or 1
        return min(32, cpu_count + 4)

    def _inferencer_name(self, inferencer_type) -> str:
        if isinstance(inferencer_type, str):
            return inferencer_type.split('.')[-1]
        return inferencer_type.__name__

    def _set_default_value(self, cfg: ConfigDict, key: str, value: Any):
        if key not in cfg:
            cfg[key] = value

    def _build_inferencer(self,
                          model,
                          model_cfg,
                          dataset_cfg,
                          max_workers,
                          num_samples=None):
        infer_cfg = dataset_cfg['infer_cfg']
        inferencer_cfg = infer_cfg['inferencer'].copy()
        inferencer_type = self._inferencer_name(inferencer_cfg.get('type'))
        if self.dump_only_message_path:
            # Skip inferencer type modification if dump only message.
            pass
        elif inferencer_type == 'GenInferencer':
            inferencer_cfg['type'] = ParallelGenInferencer
        elif inferencer_type == 'ChatInferencer':
            inferencer_cfg['type'] = ParallelChatInferencer

        if inferencer_type not in (
                'ChatInferencer',
                'GenInferencer',
                'ParallelChatInferencer',
                'ParallelGenInferencer',
        ):
            raise NotImplementedError(
                f'Unsupported inferencer type `{inferencer_type}` '
                'for OpenICLInferTaskConcurrent')

        inferencer_cfg.setdefault('max_infer_workers', max_workers)

        inferencer_cfg['model'] = model
        self._set_default_value(inferencer_cfg, 'max_out_len',
                                model_cfg.get('max_out_len', None))
        self._set_default_value(inferencer_cfg, 'min_out_len',
                                model_cfg.get('min_out_len', None))
        inferencer_cfg['max_seq_len'] = model_cfg.get('max_seq_len')
        inferencer_cfg['dump_only_message_path'] = self.dump_only_message_path
        inferencer_cfg['dump_pred_details'] = self.dump_pred_details
        inferencer_cfg['raw_store'] = self.raw_store
        inferencer_cfg['on_infer_error'] = self.on_infer_error
        inferencer_cfg['max_error_rate'] = self.max_error_rate
        inferencer = ICL_INFERENCERS.build(inferencer_cfg)
        try:
            from opencompass.utils.prediction import build_meta_context
            config_ref = self.cfg.get('config_ref')
            if not isinstance(config_ref, dict):
                config_ref = None
            inferencer.meta_context = build_meta_context(
                model_cfg=model_cfg,
                dataset_cfg=dataset_cfg,
                task_type=self.__class__.__name__,
                inferencer_name=inferencer_type,
                config_ref=config_ref,
                num_samples=num_samples,
                think_tag=getattr(model, 'think_tag', None),
                max_out_len=model_cfg.get('max_out_len', None),
            )
            inferencer.pricing = model_cfg.get('pricing')
        except Exception as e:
            self.logger.warning(f'Failed to build prediction meta: {e}')
        return inferencer

    def _record_infer_manifest(self, model_cfg, dataset_cfg, out_path):
        try:
            from opencompass.utils import (dataset_abbr_from_cfg,
                                           model_abbr_from_cfg)
            from opencompass.utils.manifest import append_event
            from opencompass.utils.prediction import load_prediction_meta
            meta = load_prediction_meta(out_path) or {}
            stats = meta.get('stats') or {}
            raw_rel = None
            for suffix in ('.raw.jsonl.zst', '.raw.jsonl.gz', '.raw.jsonl'):
                cand = osp.splitext(out_path)[0] + suffix
                if osp.exists(cand):
                    raw_rel = osp.relpath(cand,
                                          self.work_dir).replace(os.sep, '/')
                    break
            config_ref = self.cfg.get('config_ref')
            if not isinstance(config_ref, dict):
                config_ref = {}
            append_event(
                self.work_dir, {
                    'kind':
                    'infer',
                    'model':
                    model_abbr_from_cfg(model_cfg),
                    'dataset':
                    dataset_abbr_from_cfg(dataset_cfg),
                    'path':
                    osp.relpath(out_path, self.work_dir).replace(os.sep, '/'),
                    'raw':
                    raw_rel,
                    'config_hash':
                    config_ref.get('hash'),
                    'config_path':
                    config_ref.get('file'),
                    'status':
                    'success',
                    'stats': {
                        'total': stats.get('total'),
                        'error': stats.get('error'),
                    },
                })
        except Exception as e:
            self.logger.warning(f'Failed to append manifest infer event: {e}')

    @staticmethod
    def _model_dataset_labels(model_cfg, dataset_cfg):
        try:
            model_name = model_abbr_from_cfg(model_cfg)
        except Exception:
            model_name = str(model_cfg.get('abbr') or 'unknown_model')
        try:
            dataset_name = dataset_abbr_from_cfg(dataset_cfg)
        except Exception:
            dataset_name = str(dataset_cfg.get('abbr') or 'unknown_dataset')
        return model_name, dataset_name

    def _record_dataset_stats(self,
                              task_name,
                              model_cfg,
                              dataset_cfg,
                              status_value,
                              inferencer=None,
                              out_path=None,
                              expected_total=None):
        stats = getattr(inferencer, 'last_stats', None)
        if not isinstance(stats, dict):
            stats = None
            if out_path and osp.exists(out_path):
                try:
                    from opencompass.utils.prediction import \
                        load_prediction_meta
                    meta = load_prediction_meta(out_path) or {}
                    candidate = meta.get('stats')
                    if isinstance(candidate, dict):
                        stats = candidate
                except Exception:
                    stats = None
        if expected_total is None and inferencer is not None:
            expected_total = getattr(inferencer, 'last_expected_total', None)
        if expected_total is None and inferencer is not None:
            tracker = getattr(inferencer, 'progress_tracker', None)
            expected_total = getattr(tracker, 'total', None)
        model_name, dataset_name = self._model_dataset_labels(
            model_cfg, dataset_cfg)
        self._dataset_stats[task_name] = {
            'model': model_name,
            'dataset': dataset_name,
            'status': status_value,
            'expected_total': expected_total,
            'stats': stats,
        }

    def _log_stats_summary(self):
        if not self._dataset_stats:
            self.logger.info(
                'Infer task stats summary: no dataset task executed.')
        else:
            self.logger.info('Infer task stats summary:')
            agg_expected = 0
            agg_processed = 0
            agg_success = 0
            agg_error = 0
            has_aggregate = False
            for entry in self._dataset_stats.values():
                name = f"{entry.get('model')}/{entry.get('dataset')}"
                status_value = entry.get('status')
                expected = entry.get('expected_total')
                stats = entry.get('stats')
                if not isinstance(stats, dict):
                    self.logger.info(f'  [{name}] status={status_value} '
                                     f'expected_total={expected} stats=None')
                    continue
                processed = stats.get('total')
                success = stats.get('success')
                error = stats.get('error')
                if isinstance(expected, (int, float)) and expected > 0:
                    error_rate = (error or 0) / expected
                    rate_label = 'expected'
                elif isinstance(processed, (int, float)) and processed > 0:
                    error_rate = (error or 0) / processed
                    rate_label = 'processed'
                else:
                    error_rate = None
                    rate_label = ''
                rate_str = (f'{error_rate:.4f} ({rate_label})'
                            if error_rate is not None else 'N/A')
                self.logger.info(
                    f'  [{name}] status={status_value} '
                    f'expected_total={expected} processed={processed} '
                    f'success={success} error={error} error_rate={rate_str}')
                self.logger.info(
                    '    stats=' +
                    json.dumps(stats, ensure_ascii=False, sort_keys=True))
                agg_expected += int(expected) if isinstance(
                    expected, (int, float)) else 0
                agg_processed += int(processed) if isinstance(
                    processed, (int, float)) else 0
                agg_success += int(success) if isinstance(
                    success, (int, float)) else 0
                agg_error += int(error) if isinstance(error,
                                                      (int, float)) else 0
                has_aggregate = True
            if has_aggregate and len(self._dataset_stats) > 1:
                if agg_expected > 0:
                    total_rate = f'{agg_error / agg_expected:.4f} (expected)'
                elif agg_processed > 0:
                    total_rate = (
                        f'{agg_error / agg_processed:.4f} (processed)')
                else:
                    total_rate = 'N/A'
                self.logger.info(
                    f'  [TOTAL] expected_total={agg_expected} '
                    f'processed={agg_processed} success={agg_success} '
                    f'error={agg_error} error_rate={total_rate}')
        self.logger.info(f'  [CONFIG] max_error_rate={self.max_error_rate} '
                         f'on_infer_error={self.on_infer_error}')

    def _run_dataset_task(self, model_cfg, dataset_cfg, tokens, max_workers,
                          progress: _ProgressTracker,
                          status: InferStatusManager):
        try:
            task_name = task_abbr_from_cfg({
                'models': [model_cfg],
                'datasets': [[dataset_cfg]],
            })
        except Exception:
            model_name, dataset_name = self._model_dataset_labels(
                model_cfg, dataset_cfg)
            task_name = f'[{model_name}/{dataset_name}]'
        inferencer = None
        out_path = None
        status_value = 'fail'
        try:
            model = self.model
            if model.is_api:
                model.tokens = tokens
            else:
                raise RuntimeError(
                    'OpenICLInferTaskConcurrent only supports API models, '
                    f'got {type(model)} instead.')

            dataset = build_dataset_from_cfg(dataset_cfg)
            progress.set_total(len(dataset.test))

            infer_cfg = dataset_cfg['infer_cfg']
            assert hasattr(infer_cfg, 'ice_template') or hasattr(
                infer_cfg, 'prompt_template'), (
                    'Both ice_template and prompt_template cannot be None '
                    'simultaneously.')

            retriever_cfg = infer_cfg['retriever'].copy()
            retriever_cfg['dataset'] = dataset
            retriever = ICL_RETRIEVERS.build(retriever_cfg)

            inferencer = self._build_inferencer(model,
                                                model_cfg,
                                                dataset_cfg,
                                                max_workers,
                                                num_samples=len(dataset.test))
            if hasattr(inferencer, 'progress_tracker'):
                inferencer.progress_tracker = progress

            out_path = get_infer_output_path(
                model_cfg, dataset_cfg, osp.join(self.work_dir, 'predictions'))
            out_dir, out_file = osp.split(out_path)
            mkdir_or_exist(out_dir)

            infer_kwargs = dict(
                output_json_filepath=out_dir,
                output_json_filename=out_file,
            )
            if 'prompt_template' in infer_cfg:
                infer_kwargs['prompt_template'] = ICL_PROMPT_TEMPLATES.build(
                    infer_cfg['prompt_template'])
            if 'ice_template' in infer_cfg:
                infer_kwargs['ice_template'] = ICL_PROMPT_TEMPLATES.build(
                    infer_cfg['ice_template'])
            inferencer.inference(retriever, **infer_kwargs)
        except Exception as e:
            status.update(status='fail')
            trace = '\n'.join(traceback.format_exception(e))
            self.logger.error(f'Infer failed with\n{trace}')
        else:
            status_value = 'done'
            status.update(status='done')
            self._record_infer_manifest(model_cfg, dataset_cfg, out_path)
        finally:
            self._record_dataset_stats(
                task_name,
                model_cfg,
                dataset_cfg,
                status_value,
                inferencer=inferencer,
                out_path=out_path,
                expected_total=progress.total,
            )

    def _remaining_total(self, running: List[_RunningTask],
                         max_pending_samples: int) -> int:
        total = 0
        for item in running:
            remaining = item.progress.remaining()
            if remaining is None:
                return max_pending_samples
            total += remaining
        return total

    def _run_task_group(self, model_cfg, tasks, tokens, max_workers):
        pending = list(tasks)
        running: List[_RunningTask] = []
        last_log = 0.0
        abbr_counts = {}
        for dataset_cfg in pending:
            abbr = dataset_cfg.get('abbr', 'task')
            abbr_counts[abbr] = abbr_counts.get(abbr, 0) + 1

        status_entries: Dict[str, InferStatusManager] = {}
        for dataset_cfg in pending:
            task_name = task_abbr_from_cfg({
                'models': [model_cfg],
                'datasets': [[dataset_cfg]],
            })
            abbr = dataset_cfg.get('abbr', 'task')
            status_entries[task_name] = InferStatusManager(
                self.work_dir, model_cfg, dataset_cfg)
            status_entries[task_name].update(status='pending')
            model_name, dataset_name = self._model_dataset_labels(
                model_cfg, dataset_cfg)
            self._dataset_stats.setdefault(
                task_name, {
                    'model': model_name,
                    'dataset': dataset_name,
                    'status': 'pending',
                    'expected_total': None,
                    'stats': None,
                })

        max_parallel_ds = min(len(pending), 32) or 1
        with ThreadPoolExecutor(max_workers=max_parallel_ds) as executor:
            while pending or running:
                # collect finished tasks
                finished = []
                for item in running:
                    if item.future.done():
                        finished.append(item)
                        self.logger.info(f'Finished dataset task {item.name}')
                if finished:
                    running = [
                        item for item in running if item not in finished
                    ]

                # Start next sub task
                # Load next dataset with 100% overhead.
                max_pending_samples = max(1, int(max_workers * 2))
                remaining_total = self._remaining_total(
                    running, max_pending_samples)
                while pending and remaining_total < max_pending_samples:
                    dataset_cfg = pending.pop(0)
                    task_name = task_abbr_from_cfg({
                        'models': [model_cfg],
                        'datasets': [[dataset_cfg]],
                    })
                    progress = _ProgressTracker(task_name)
                    entry = status_entries.get(task_name)
                    if entry is not None:
                        entry.update(status='running')
                    future = executor.submit(
                        self._run_dataset_task,
                        model_cfg,
                        dataset_cfg,
                        tokens,
                        max_workers,
                        progress,
                        status_entries[task_name],
                    )
                    running.append(_RunningTask(task_name, progress, future))
                    self.logger.info(f'Start dataset task {task_name}')
                    remaining_total = self._remaining_total(
                        running, max_pending_samples)

                now = time.time()
                if now - last_log >= self.log_interval and running:
                    status = []
                    for item in running:
                        total = (item.progress.total
                                 if item.progress.total is not None else '?')
                        status.append(
                            f'{item.name}:{item.progress.completed}/{total}')
                    self.logger.info(f'Running tasks: {", ".join(status)}')
                    last_log = now

                for item in finished + running:
                    entry = status_entries.get(item.name)
                    if entry is not None:
                        entry.update(
                            total=item.progress.total,
                            completed=item.progress.completed,
                        )

                if running:
                    time.sleep(self.poll_interval)

        return [
            task_name for task_name, entry in status_entries.items()
            if entry.infer_status.get('status') == 'fail'
        ]


def parse_args():
    parser = argparse.ArgumentParser(description='Model Inferencer')
    parser.add_argument('config', help='Config file path')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    cfg = Config.fromfile(args.config)
    start_time = time.time()
    inferencer = OpenICLInferConcurrentTask(cfg)
    exit_code = 0
    try:
        inferencer.run()
    except Exception:
        get_logger().error(traceback.format_exc())
        exit_code = 1
    finally:
        inferencer._log_stats_summary()
        end_time = time.time()
        get_logger().info(f'time elapsed: {end_time - start_time:.2f}s')
    if exit_code:
        sys.exit(exit_code)
