import argparse
import os
import os.path as osp
import random
import sys
import time
from typing import Any

from mmengine.config import Config, ConfigDict
from mmengine.utils import mkdir_or_exist

from opencompass.registry import (ICL_INFERENCERS, ICL_PROMPT_TEMPLATES,
                                  ICL_RETRIEVERS, TASKS)
from opencompass.tasks.base import BaseTask
from opencompass.utils import (build_dataset_from_cfg, build_model_from_cfg,
                               get_infer_output_path, get_logger,
                               model_abbr_from_cfg, task_abbr_from_cfg)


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
        self.dump_res_length = cfg.get('dump_res_length', False)
        self.dump_only_message_path = cfg.get('dump_only_message_path', None)
        self.dump_pred_details = cfg.get('dump_pred_details', True)
        self.prediction_format = cfg.get('prediction_format', 'v2')
        self.raw_store = cfg.get('raw_store', 'on')
        self.raw_store_retries = cfg.get('raw_store_retries', False)
        self.on_infer_error = cfg.get('on_infer_error', 'record')
        self.max_consecutive_errors = cfg.get('max_consecutive_errors', 50)
        self.max_error_rate = cfg.get('max_error_rate', None)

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
                self._inference()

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
        inferencer_cfg['dump_res_length'] = self.dump_res_length
        inferencer_cfg['dump_only_message_path'] = self.dump_only_message_path
        inferencer_cfg['dump_pred_details'] = self.dump_pred_details
        inferencer_cfg['prediction_format'] = self.prediction_format
        inferencer_cfg['raw_store'] = self.raw_store
        inferencer_cfg['raw_store_retries'] = self.raw_store_retries
        inferencer_cfg['on_infer_error'] = self.on_infer_error
        inferencer_cfg['max_consecutive_errors'] = self.max_consecutive_errors
        inferencer_cfg['max_error_rate'] = self.max_error_rate
        inferencer = ICL_INFERENCERS.build(inferencer_cfg)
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
    inferencer.run()
    end_time = time.time()
    get_logger().info(f'time elapsed: {end_time - start_time:.2f}s')
