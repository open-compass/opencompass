import os
import os.path as osp
import random
import re
import subprocess
import time
import uuid
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import mmengine
from mmengine.config import ConfigDict
from mmengine.utils import track_parallel_progress

from opencompass.registry import RUNNERS, TASKS
from opencompass.utils import get_logger

from .base import BaseRunner

RJob_TERMINAL_STATUSES = {'FINISHED', 'STOPPED', 'FAILED', 'CANCELLED'}

RJob_STATUS_KEYWORDS = (
    ('inqueue', 'Inqueue'),
    ('unknown', 'Unknown'),
    ('starting', 'Starting'),
    ('pending', 'Pending'),
    ('running', 'Running'),
    ('timeout', 'Timeout'),
    ('restarting', 'Restarting'),
    ('queued', 'Queued'),
    ('suspended', 'Suspended'),
    ('submitted', 'Submitted'),
    ('succeeded', 'FINISHED'),
    ('stopped', 'STOPPED'),
    ('failed', 'FAILED'),
    ('cancelled', 'CANCELLED'),
)

DEFAULT_STATUS_QUERY_TIMEOUT = 600
DEFAULT_STATUS_QUERY_INTERVAL = 10

_SECRET_PATTERN = re.compile(
    r'(?i)\b(token|password|passwd|secret|authorization|api[_-]?key|'
    r'access[_-]?key)\b(\s*[:=]\s*)(\S+)')
_ANSI_PATTERN = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
_CONTROL_PATTERN = re.compile(r'[\x00-\x08\x0b-\x1f\x7f]')


@RUNNERS.register_module()
class RJOBRunner(BaseRunner):
    """Runner for submitting jobs via rjob bash script. Structure similar to
    DLC/VOLC runners.

    Args:
        task (ConfigDict): Task type config.
        rjob_cfg (ConfigDict): rjob related configuration.
        max_num_workers (int): Maximum number of concurrent workers.
        retry (int): Number of retries on failure.
        debug (bool): Whether in debug mode.
        lark_bot_url (str): Lark notification URL.
        keep_tmp_file (bool): Whether to keep temporary files.
        tmp_dir (str): The directory to store temporary files.
        phase (str): Task phase.
    """

    def __init__(
        self,
        task: ConfigDict,
        rjob_cfg: ConfigDict,
        max_num_workers: int = 32,
        retry: int = 100,
        debug: bool = False,
        lark_bot_url: str = None,
        keep_tmp_file: bool = True,
        tmp_dir: str = 'tmp',
        phase: str = 'unknown',
    ):
        super().__init__(task=task,
                         debug=debug,
                         lark_bot_url=lark_bot_url,
                         tmp_dir=tmp_dir)
        self.rjob_cfg = rjob_cfg
        self.max_num_workers = max_num_workers
        self.retry = retry
        self.keep_tmp_file = keep_tmp_file
        self.phase = phase

        self.status_query_timeout = int(
            rjob_cfg.get('status_query_timeout',
                         DEFAULT_STATUS_QUERY_TIMEOUT))
        self.status_query_interval = int(
            rjob_cfg.get('status_query_interval',
                         DEFAULT_STATUS_QUERY_INTERVAL))

    def launch(self, tasks: List[Dict[str, Any]]) -> List[Tuple[str, int]]:
        """Launch multiple tasks."""
        if not self.debug:
            status = track_parallel_progress(
                self._launch,
                tasks,
                nproc=self.max_num_workers,
                keep_order=False,
            )
        else:
            status = [self._launch(task, random_sleep=True) for task in tasks]
        return status

    @staticmethod
    def _parse_status(output: str) -> Optional[str]:

        logger = get_logger()
        for line in output.splitlines():
            logger.info(f'line: {line}')
            lower_line = line.lower()
            if 'rjob oc-infer' not in lower_line and \
                    'rjob oc-eval' not in lower_line:
                continue
            for keyword, status in RJob_STATUS_KEYWORDS:
                if keyword in lower_line:
                    return status
            logger.warning(f'Unrecognized status in: {line}')
        return None

    @staticmethod
    def _sanitize_output(text: Optional[str], limit: int = 2000) -> str:

        if not text or not text.strip():
            return '<empty>'
        text = _ANSI_PATTERN.sub('', text)
        text = _CONTROL_PATTERN.sub(' ', text)
        text = _SECRET_PATTERN.sub(r'\1\2<redacted>', text)
        text = re.sub(r'\n{3,}', '\n\n', text).strip()
        if len(text) > limit:
            text = (text[:limit] +
                    f'...<truncated {len(text) - limit} chars>')
        return text

    def _run_task(self,
                  task_name,
                  log_path,
                  poll_interval=60,
                  status_query_timeout=None,
                  status_query_interval=None):

        logger = get_logger()
        if status_query_timeout is None:
            status_query_timeout = self.status_query_timeout
        if status_query_interval is None:
            status_query_interval = self.status_query_interval
        status = None
        first_miss = None
        last_miss = None
        miss_started_at = None
        time.sleep(1)
        while True:
            get_cmd = f'rjob get {task_name}'
            get_result = subprocess.run(get_cmd,
                                        shell=True,
                                        text=True,
                                        capture_output=True)
            output = get_result.stdout or ''
            stderr = get_result.stderr or ''
            if log_path:
                with open(log_path, 'a', encoding='utf-8') as f:
                    f.write(f'\n[rjob get] {output}\n')
                    f.write(f'[rjob get] returncode={get_result.returncode}\n')
                    if stderr:
                        f.write('[rjob get] stderr: '
                                f'{self._sanitize_output(stderr)}\n')

            if get_result.returncode != 0:
                logger.error(f'rjob get command failed for {task_name} '
                             f'(returncode={get_result.returncode}): '
                             f'{self._sanitize_output(stderr)}')
                status = None
            else:
                status = self._parse_status(output)

            if status is not None:
                miss_started_at = None
                first_miss = None
                last_miss = None
                if status in RJob_TERMINAL_STATUSES:
                    logger.info(f'[RJOB] Final status returned: {status}')
                    return status
                logger.info(f'[RJOB] Status {status}, keep polling')
                time.sleep(poll_interval)
                continue

            query_output = get_result.stderr or output
            miss = (get_result.returncode,
                    self._sanitize_output(query_output))
            now = time.monotonic()
            if first_miss is None:
                first_miss = miss
            last_miss = miss
            if miss_started_at is None:
                miss_started_at = now
            elapsed = now - miss_started_at
            if elapsed >= status_query_timeout:
                first_rc, first_output = first_miss
                last_rc, last_output = last_miss
                message = (
                    f'[RJOB] RJob 状态查询超时: no parsable status for '
                    f'{task_name} after {elapsed:.0f}s '
                    f'(timeout={status_query_timeout}s). '
                    f'first query: returncode={first_rc}, '
                    f'output={first_output} | last query: '
                    f'returncode={last_rc}, output={last_output}')
                logger.error(message)
                if log_path:
                    with open(log_path, 'a', encoding='utf-8') as f:
                        f.write(f'\n{message}\n')
                return 'QUERY_TIMEOUT'
            logger.warning(f'[RJOB] No parsable status for {task_name} '
                           f'(returncode={get_result.returncode}), retrying '
                           f'in {status_query_interval}s')
            time.sleep(status_query_interval)

    def _launch(self, cfg: ConfigDict, random_sleep: Optional[bool] = None):
        """Launch a single task via rjob bash script."""
        if random_sleep is None:
            random_sleep = self.max_num_workers > 8
        if random_sleep:
            sleep_time = random.randint(0, 10)
            logger = get_logger()
            logger.info(f'Sleeping for {sleep_time} seconds to launch task')
            time.sleep(sleep_time)
        task = TASKS.build(dict(cfg=cfg, type=self.task_cfg['type']))
        num_gpus = task.num_gpus
        # Normalize task name
        logger = get_logger()
        logger.info(f'Task config: {cfg}')
        logger.info(f'Rjob config: {self.rjob_cfg}')
        # Obtain task_id in safe way, if not exist, use default value
        task_id = self.rjob_cfg.get('task_id', 'unknown')
        task_name = f'oc-{self.phase}-{task_id}-{str(uuid.uuid4())[:8]}'
        logger.info(f'Task name: {task_name}')
        # Generate temporary parameter file
        pwd = os.getcwd()
        mmengine.mkdir_or_exist(self.tmp_dir)
        uuid_str = str(uuid.uuid4())
        param_file = osp.join(self.tmp_dir, f'{uuid_str}_params.py')

        try:
            cfg.dump(param_file)
            # Construct rjob submit command arguments
            args = []
            # Basic parameters
            args.append(f'--metadata-name={task_name}')
            if num_gpus > 0:
                args.append(f'--gpu={num_gpus}')
                args.append(f'--memory={num_gpus * 160000}')
                args.append(f'--cpu={num_gpus * 16}')
            else:
                if hasattr(task, 'memory'):
                    args.append(f'--memory={getattr(task, "memory")}')
                elif self.rjob_cfg.get('memory', 300000):
                    args.append(f'--memory={self.rjob_cfg["memory"]}')
                if hasattr(task, 'cpu'):
                    args.append(f'--cpu={getattr(task, "cpu")}')
                elif self.rjob_cfg.get('cpu', 16):
                    args.append(f'--cpu={self.rjob_cfg["cpu"]}')
            if self.rjob_cfg.get('charged_group'):
                args.append(
                    f'--charged-group={self.rjob_cfg["charged_group"]}')
            if self.rjob_cfg.get('private_machine'):
                args.append(
                    f'--private-machine={self.rjob_cfg["private_machine"]}')
            if self.rjob_cfg.get('mount'):
                # Support multiple mounts
                mounts = self.rjob_cfg['mount']
                if isinstance(mounts, str):
                    mounts = [mounts]
                for m in mounts:
                    args.append(f'--mount={m}')
            if self.rjob_cfg.get('image'):
                args.append(f'--image={self.rjob_cfg["image"]}')
            if self.rjob_cfg.get('replicas'):
                args.append(f'-P {self.rjob_cfg["replicas"]}')
            if self.rjob_cfg.get('host_network'):
                args.append(f'--host-network={self.rjob_cfg["host_network"]}')
            # Environment variables
            envs = self.rjob_cfg.get('env', {})
            if isinstance(envs, dict):
                for k, v in envs.items():
                    args.append(f'-e {k}={v}')
            elif isinstance(envs, list):
                for e in envs:
                    args.append(f'-e {e}')
            # Additional arguments
            if self.rjob_cfg.get('extra_args'):
                args.extend(self.rjob_cfg['extra_args'])
            # Get launch command through task.get_command
            # compatible with template
            tmpl = '{task_cmd}'
            get_cmd = partial(task.get_command,
                              cfg_path=param_file,
                              template=tmpl)
            entry_cmd = get_cmd()
            entry_cmd = f'bash -c "cd {pwd} && {entry_cmd}"'
            # Construct complete command
            cmd = f"rjob submit {' '.join(args)} -- {entry_cmd}"
            logger = get_logger()
            logger.info(f'Running command: {cmd}')
            # Log output
            if self.debug:
                out_path = None
            else:
                out_path = task.get_log_path(file_extension='out')
                mmengine.mkdir_or_exist(osp.split(out_path)[0])

            retry = self.retry
            if retry == 0:
                retry = 20
            while retry > 0:
                # Only submit, no polling
                result = subprocess.run(cmd,
                                        shell=True,
                                        text=True,
                                        capture_output=True)
                logger.info(f'CMD: {cmd}')
                logger.info(f'Command output: {result.stdout}')
                if result.returncode != 0:
                    error_msg = (
                        f'Command failed with return code {result.returncode}')
                    if result.stderr:
                        error_msg += f': {result.stderr}'
                    logger.error(error_msg)
                elif result.stderr:
                    logger.warning(f'Command stderr: {result.stderr}')
                logger.info(f'Return code: {result.returncode}')
                if result.returncode == 0:
                    break
                retry -= 1
                retry_time = random.randint(5, 60)
                logger.info(f"The {retry}'s retry in {retry_time} seconds")
                time.sleep(retry_time)
            if result.returncode != 0:
                # Submit failed, return directly
                return task_name, result.returncode
            logger.info(f'RJob submitted: {task_name}')

            # Submit successful, start polling
            status = self._run_task(task_name, out_path)
            output_paths = task.get_output_paths()
            returncode = 0 if status == 'FINISHED' else 1
            if self._job_failed(returncode, output_paths):
                returncode = 1
        finally:
            if not self.keep_tmp_file:
                os.remove(param_file)

        return task_name, returncode

    def _job_failed(self, return_code: int, output_paths: List[str]) -> bool:
        return return_code != 0 or not all(
            osp.exists(output_path) for output_path in output_paths)
