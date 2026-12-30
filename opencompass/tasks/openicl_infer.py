import argparse
import json
import os
import os.path as osp
import random
import sys
import time
import traceback
from typing import Any, Dict

from mmengine.config import Config, ConfigDict
from mmengine.utils import mkdir_or_exist

from opencompass.registry import (ICL_INFERENCERS, ICL_PROMPT_TEMPLATES,
                                  ICL_RETRIEVERS, TASKS)
from opencompass.tasks.base import BaseTask
from opencompass.utils import (build_dataset_from_cfg, build_model_from_cfg,
                               dataset_abbr_from_cfg, get_infer_output_path,
                               get_logger, model_abbr_from_cfg,
                               task_abbr_from_cfg)


@TASKS.register_module()
class OpenICLInferTask(BaseTask):
    """OpenICL Inference Task.

    This task is used to run the inference process.
    """

    name_prefix = 'OpenICLInfer'
    log_subdir = 'logs/infer'
    output_subdir = 'predictions'

    def __init__(self, cfg: ConfigDict):
        super().__init__(cfg)
        run_cfg = self.model_cfgs[0].get('run_cfg', {})
        self.num_gpus = run_cfg.get('num_gpus', 0)
        self.num_procs = run_cfg.get('num_procs', 1)
        self.logger = get_logger()
        self.dump_only_message_path = cfg.get('dump_only_message_path', None)
        self.dump_pred_details = cfg.get('dump_pred_details', True)
        self.raw_store = cfg.get('raw_store', 'on')
        self.on_infer_error = cfg.get('on_infer_error', 'record')
        self.max_error_rate = cfg.get('max_error_rate', 1.0)
        self._dataset_stats: Dict[str, Dict[str, Any]] = {}

    def get_command(self, cfg_path, template):
        """Get the command template for the task.

        Args:
            cfg_path (str): The path to the config file of the task.
            template (str): The template which have '{task_cmd}' to format
                the command.
        """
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
        model_index, dataset_index = 0, 0
        for model_cfg, dataset_cfgs in zip(self.model_cfgs, self.dataset_cfgs):
            model_index += 1
            self.max_out_len = model_cfg.get('max_out_len', None)
            self.batch_size = model_cfg.get('batch_size', None)
            self.min_out_len = model_cfg.get('min_out_len', None)
            if cur_model and cur_model_abbr == model_abbr_from_cfg(model_cfg):
                self.model = cur_model
            else:
                self.model = build_model_from_cfg(model_cfg)

            for dataset_cfg in dataset_cfgs:
                dataset_index += 1
                total_model_len = len(self.model_cfgs[0]) if isinstance(
                    self.model_cfgs[0], list) else len(self.model_cfgs)
                total_dataset_len = len(self.dataset_cfgs[0]) if isinstance(
                    self.dataset_cfgs[0], list) else len(self.dataset_cfgs)
                self.logger.info(
                    f'The Progress of This Task --> '
                    f'Models: {model_index}/{total_model_len}, '
                    f'Datasets: {dataset_index}/{total_dataset_len}')
                self.model_cfg = model_cfg
                self.dataset_cfg = dataset_cfg
                self.infer_cfg = self.dataset_cfg['infer_cfg']
                self.dataset = build_dataset_from_cfg(self.dataset_cfg)
                self.sub_cfg = {
                    'models': [self.model_cfg],
                    'datasets': [[self.dataset_cfg]],
                }
                out_path = get_infer_output_path(
                    self.model_cfg, self.dataset_cfg,
                    osp.join(self.work_dir, 'predictions'))
                if osp.exists(out_path):
                    continue
                task_name = task_abbr_from_cfg({
                    'models': [self.model_cfg],
                    'datasets': [[self.dataset_cfg]],
                })
                status_value = 'fail'
                inferencer = None
                self._last_inferencer = None
                try:
                    inferencer = self._inference()
                    status_value = 'done'
                finally:
                    current_inferencer = (inferencer if inferencer
                                          is not None else getattr(
                                              self, '_last_inferencer', None))
                    self._record_dataset_stats(
                        task_name,
                        self.model_cfg,
                        self.dataset_cfg,
                        status_value,
                        inferencer=current_inferencer,
                        out_path=out_path,
                        expected_total=len(self.dataset.test),
                    )

    def _inference(self):
        self.logger.info(
            f'Start inferencing {task_abbr_from_cfg(self.sub_cfg)}')

        assert hasattr(self.infer_cfg, 'ice_template') or hasattr(self.infer_cfg, 'prompt_template'), \
            'Both ice_template and prompt_template cannot be None simultaneously.'  # noqa: E501
        if hasattr(self.infer_cfg, 'ice_template'):
            ice_template = ICL_PROMPT_TEMPLATES.build(
                self.infer_cfg['ice_template'])

        if hasattr(self.infer_cfg, 'prompt_template'):
            prompt_template = ICL_PROMPT_TEMPLATES.build(
                self.infer_cfg['prompt_template'])

        retriever_cfg = self.infer_cfg['retriever'].copy()
        retriever_cfg['dataset'] = self.dataset
        retriever = ICL_RETRIEVERS.build(retriever_cfg)

        # set inferencer's default value according to model's config'
        inferencer_cfg = self.infer_cfg['inferencer']
        inferencer_cfg['model'] = self.model
        self._set_default_value(inferencer_cfg, 'max_out_len',
                                self.max_out_len)
        self._set_default_value(inferencer_cfg, 'min_out_len',
                                self.min_out_len)
        self._set_default_value(inferencer_cfg, 'batch_size', self.batch_size)
        inferencer_cfg['max_seq_len'] = self.model_cfg.get('max_seq_len')
        inferencer_cfg['dump_only_message_path'] = self.dump_only_message_path
        inferencer_cfg['dump_pred_details'] = self.dump_pred_details
        inferencer_cfg['raw_store'] = self.raw_store
        inferencer_cfg['on_infer_error'] = self.on_infer_error
        inferencer_cfg['max_error_rate'] = self.max_error_rate
        inferencer = ICL_INFERENCERS.build(inferencer_cfg)
        self._last_inferencer = inferencer
        try:
            from opencompass.utils.prediction import build_meta_context
            config_ref = self.cfg.get('config_ref')
            if not isinstance(config_ref, dict):
                config_ref = None
            inferencer.meta_context = build_meta_context(
                model_cfg=self.model_cfg,
                dataset_cfg=self.dataset_cfg,
                task_type=self.__class__.__name__,
                inferencer_name=(inferencer_cfg.get('type') if isinstance(
                    inferencer_cfg.get('type'), str) else getattr(
                        inferencer_cfg.get('type'), '__name__', None)),
                config_ref=config_ref,
                num_samples=len(self.dataset.test),
                think_tag=getattr(self.model, 'think_tag', None),
                max_out_len=self.model_cfg.get('max_out_len', None),
            )
            inferencer.pricing = self.model_cfg.get('pricing')
        except Exception as e:
            self.logger.warning(f'Failed to build prediction meta: {e}')

        out_path = get_infer_output_path(
            self.model_cfg, self.dataset_cfg,
            osp.join(self.work_dir, 'predictions'))
        out_dir, out_file = osp.split(out_path)
        mkdir_or_exist(out_dir)

        if hasattr(self.infer_cfg, 'prompt_template') and \
                hasattr(self.infer_cfg, 'ice_template'):
            inferencer.inference(retriever,
                                 ice_template=ice_template,
                                 prompt_template=prompt_template,
                                 output_json_filepath=out_dir,
                                 output_json_filename=out_file)
        elif hasattr(self.infer_cfg, 'prompt_template'):
            inferencer.inference(retriever,
                                 prompt_template=prompt_template,
                                 output_json_filepath=out_dir,
                                 output_json_filename=out_file)
        else:
            inferencer.inference(retriever,
                                 ice_template=ice_template,
                                 output_json_filepath=out_dir,
                                 output_json_filename=out_file)
        self._record_infer_manifest(out_path)
        return inferencer

    def _record_infer_manifest(self, out_path):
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
                    model_abbr_from_cfg(self.model_cfg),
                    'dataset':
                    dataset_abbr_from_cfg(self.dataset_cfg),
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

    def _set_default_value(self, cfg: ConfigDict, key: str, value: Any):
        if key not in cfg:
            cfg[key] = value


def parse_args():
    parser = argparse.ArgumentParser(description='Model Inferencer')
    parser.add_argument('config', help='Config file path')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    cfg = Config.fromfile(args.config)
    start_time = time.time()
    inferencer = OpenICLInferTask(cfg)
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
