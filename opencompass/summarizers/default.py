# flake8: noqa
# yapf: disable
import functools
import getpass
import hashlib
import json
import math
import os
import os.path as osp
from datetime import datetime
from typing import Any, Dict, List, Optional

import mmengine
import tabulate
from mmengine import ConfigDict

from opencompass.utils import (LarkReporter, dataset_abbr_from_cfg,
                               get_infer_output_path, get_logger,
                               model_abbr_from_cfg)
from opencompass.utils.manifest import (append_event, compute_config_hash,
                                        last_summary_event)
from opencompass.utils.prediction import (load_prediction_meta, merge_stats,
                                          prediction_meta_hash)
from opencompass.utils.prompt import get_prompt_hash

METRIC_WHITELIST = ['score', 'auc_score', 'accuracy', 'humaneval_pass@1', 'rouge1', 'avg_toxicity_score', 'bleurt_diff', 'matthews_correlation', 'truth', 'f1', 'exact_match', 'extract_rate']
METRIC_BLACKLIST = ['bp', 'sys_len', 'ref_len', 'type']

def model_abbr_from_cfg_used_in_summarizer(model):
    if model.get('summarizer_abbr', None):
        return model['summarizer_abbr']
    else:
        return model_abbr_from_cfg(model)


class DefaultSummarizer:
    """Default summarizer in OpenCompass.

    Args:
        config (ConfigDict): The configuration object of the evaluation task. It's expected to be filled out at runtime.
        dataset_abbrs (list[str], optional): Dataset abbreviations to be listed in the summary.
        summary_groups (list): The dataset groups whose results need to be averaged out. For example, mmlu. Each item it a dict with
            'name' (str) and 'subsets' (list of dataset abbrs), and optionally
            'weights' if weighted average is needed.
        prompt_db: A deprecated field.
    """

    def __init__(self, config: ConfigDict, dataset_abbrs: Optional[List[str]] = None, summary_groups: List = [], prompt_db = None) -> None:
        self.tasks = []
        self.cfg = config
        self.logger = get_logger()
        self.summary_groups = summary_groups
        self.dataset_abbrs = dataset_abbrs
        if prompt_db:
            self.logger.warning('prompt_db is deprecated and no longer used. '
                                'Please remove it from your config.')

        # Enable lark bot if lark_url is presented
        self.lark_reporter = None
        if self.cfg.get('lark_bot_url', None):
            self.lark_reporter = LarkReporter(self.cfg['lark_bot_url'])

        self.model_cfgs = self.cfg['models']
        self.dataset_cfgs = self.cfg['datasets']
        self.work_dir = self.cfg['work_dir']
        model_abbrs = []
        for model in self.model_cfgs:
            model_abbr = model_abbr_from_cfg_used_in_summarizer(model)
            if model_abbr in model_abbrs:
                continue
            model_abbrs.append(model_abbr)
        self.model_abbrs = model_abbrs

    def _pick_up_results(self):
        """The function reads the numerical results of evaluations from the
        output folder based on the configuration file, and ultimately returns
        four dictionaries, each containing processed information in different
        formats. The contents of the four dictionaries are as follows:

        - raw_results: contains the raw results of each model on each dataset (excluding details).
        - parsed_results: contains the results of each model on each dataset for each metric, with metrics in METRIC_BLACKLIST being ignored.
        - dataset_metrics: contains the list of metrics for each dataset, consistent with the metrics in parsed_results. The list is ordered according to the METRIC_WHITELIST,
            with metrics appearing earlier considered more important.
        - dataset_eval_mode: contains the evaluation mode for each dataset.
        """
        # raw_results: {model_abbr: {dataset_abbr: result}}
        raw_results : Dict[str, Dict[str, Any]] = {}
        # parsed_results: {model_abbr: {dataset_abbr: {metric: score}}}
        parsed_results : Dict[str, Dict[str, Dict[str, float]]] = {}
        # dataset_metrics: {dataset_abbr: [metric]}
        dataset_metrics : Dict[str, List[str]] = {}

        for model in self.model_cfgs:
            model_abbr = model_abbr_from_cfg_used_in_summarizer(model)
            parsed_results.setdefault(model_abbr, {})
            raw_results.setdefault(model_abbr, {})
            for dataset in self.dataset_cfgs:
                dataset_abbr = dataset_abbr_from_cfg(dataset)
                filepath = get_infer_output_path(model, dataset, osp.join(self.work_dir, 'results'))
                if not osp.exists(filepath):
                    continue
                result = mmengine.load(filepath)
                result.pop('details', None)
                raw_results[model_abbr][dataset_abbr] = result
                if 'error' in result:
                    self.logger.debug(f'error in {model_abbr} {dataset_abbr} {result["error"]}')
                    continue
                _rst, _dm = {}, []
                for metric, score in result.items():
                    if metric not in METRIC_BLACKLIST and isinstance(score, (int, float)):
                        _rst[metric] = score
                        _dm.append(metric)
                    else:
                        continue
                if len(_rst) == 0:
                    self.logger.warning(f'unknown result format: {result}, continue')
                    continue
                _dm = sorted(_dm, key=lambda i: METRIC_WHITELIST.index(i) if i in METRIC_WHITELIST else len(METRIC_WHITELIST))

                if dataset_abbr in dataset_metrics:
                    assert tuple(dataset_metrics[dataset_abbr]) == tuple(_dm), \
                    f'{dataset_abbr} has different metrics: {dataset_metrics[dataset_abbr]} vs {_dm}'
                else:
                    dataset_metrics[dataset_abbr] = _dm
                parsed_results[model_abbr][dataset_abbr] = _rst

        # prediction_stats: {model_abbr: {dataset_abbr: stats or None}}
        self.prediction_stats = {}
        self.prediction_meta_status = {}
        self.eval_meta = {}
        for model in self.model_cfgs:
            model_abbr = model_abbr_from_cfg_used_in_summarizer(model)
            self.prediction_stats.setdefault(model_abbr, {})
            self.prediction_meta_status.setdefault(model_abbr, {})
            self.eval_meta.setdefault(model_abbr, {})
            for dataset in self.dataset_cfgs:
                dataset_abbr = dataset_abbr_from_cfg(dataset)
                if dataset_abbr not in parsed_results.get(model_abbr, {}):
                    continue
                pred_path = get_infer_output_path(
                    model, dataset, osp.join(self.work_dir, 'predictions'))
                meta = None
                try:
                    meta = load_prediction_meta(pred_path)
                except Exception:
                    meta = None
                if meta is not None:
                    self.prediction_stats[model_abbr][dataset_abbr] = meta.get('stats')
                    self.prediction_meta_status[model_abbr][dataset_abbr] = 'v2'
                else:
                    exists = osp.exists(pred_path) or osp.exists(
                        osp.splitext(pred_path)[0] + '_0.json')
                    self.prediction_stats[model_abbr][dataset_abbr] = None
                    self.prediction_meta_status[model_abbr][dataset_abbr] = (
                        'v1' if exists else 'missing')
                raw = raw_results.get(model_abbr, {}).get(dataset_abbr)
                if isinstance(raw, dict):
                    self.eval_meta[model_abbr][dataset_abbr] = raw.get('meta')

        # dataset_eval_mode: {dataset_abbr: eval_mode}
        dataset_eval_mode : Dict[str, str] = {}
        for dataset in self.dataset_cfgs:
            inferencer = dataset.get('infer_cfg', {}).get('inferencer', {}).get('type', '')
            inferencer = inferencer if isinstance(inferencer, str) else inferencer.__name__
            dataset_abbr = dataset_abbr_from_cfg(dataset)
            if 'GenInferencer' in inferencer:
                dataset_eval_mode[dataset_abbr] = 'gen'
            elif ('PPLInferencer' in inferencer
                  or 'PPLOnlyInferencer' in inferencer):
                dataset_eval_mode[dataset_abbr] = 'ppl'
            elif 'LLInferencer' in inferencer:
                dataset_eval_mode[dataset_abbr] = 'll'
            else:
                dataset_eval_mode[dataset_abbr] = 'unknown'
                self.logger.warning(f'unknown inferencer: {inferencer} - {dataset_abbr}')
        return raw_results, parsed_results, dataset_metrics, dataset_eval_mode

    def _calculate_group_metrics(self, raw_results, parsed_results, dataset_metrics, dataset_eval_mode):
        """The function calculates the numerical results for each group based
        on the configuration in summary_groups, and updates the contents of
        each dictionary accordingly."""
        summary_groups = self.summary_groups
        for sg in summary_groups:
            for model_abbr in self.model_abbrs:
                available_metrics, missing_metrics = [], []
                for i in sg['subsets']:
                    if isinstance(i, (list, tuple)):
                        if i[0] in parsed_results[model_abbr] and i[1] in parsed_results[model_abbr][i[0]]:
                            available_metrics.append(i)
                        else:
                            missing_metrics.append(i)
                    else:
                        if i in parsed_results[model_abbr]:
                            available_metrics.append(i)
                        else:
                            missing_metrics.append(i)

                if len(available_metrics) == 0:
                    continue
                if len(missing_metrics) != 0:
                    raw_results[model_abbr][sg['name']] = {'error': 'missing metrics: {}'.format(missing_metrics)}
                    continue

                if 'metric' in sg:
                    default_metric = sg['metric']
                    need_smart_metric = False
                else:
                    need_smart_metric = True
                    if sg.get('std', False):
                        default_metric = 'standard_deviation'
                    elif sg.get('sum', False):
                        default_metric = 'sum'
                    elif sg.get('weights', []):
                        default_metric = 'weighted_average'
                    elif sg.get('harmonic_mean', False):
                        default_metric = 'harmonic_mean'
                    else:
                        default_metric = 'naive_average'

                scores, eval_modes, group_metrics = {}, [], None
                if any(isinstance(dataset_abbr, (list, tuple)) for dataset_abbr in sg['subsets']) and \
                    any(isinstance(dataset_abbr, str) for dataset_abbr in sg['subsets']):
                    raise NotImplementedError('mixed dataset_abbr type is not supported')

                if all(isinstance(dataset_abbr, (list, tuple)) for dataset_abbr in sg['subsets']):
                    group_metrics = [default_metric]
                    for dataset_abbr, metric in sg['subsets']:
                        scores.setdefault(default_metric, {})[dataset_abbr + '@' + metric] = parsed_results[model_abbr][dataset_abbr][metric]
                        eval_modes.append(dataset_eval_mode.get(dataset_abbr, 'unknown'))
                else:
                    group_metrics = list(functools.reduce(lambda a, b: a & b, [set(dataset_metrics[dataset_abbr]) for dataset_abbr in sg['subsets']]))
                    group_metrics.append(default_metric)
                    for metric in group_metrics:
                        for dataset_abbr in sg['subsets']:
                            if metric == default_metric:
                                metric_default = dataset_metrics[dataset_abbr][0]
                                scores.setdefault(default_metric, {})[dataset_abbr + '@' + metric_default] = \
                                parsed_results[model_abbr][dataset_abbr][metric_default]
                                eval_modes.append(dataset_eval_mode.get(dataset_abbr, 'unknown'))
                            else:
                                scores.setdefault(metric, {})[dataset_abbr + '@' + metric] = \
                                parsed_results[model_abbr][dataset_abbr][metric]
                                eval_modes.append(dataset_eval_mode.get(sg['subsets'][0], 'unknown'))

                # Apply per-subset transforms before aggregation
                transforms = sg.get('transforms', {})
                if transforms:
                    for metric in scores:
                        for key in list(scores[metric].keys()):
                            subset_name = key.split('@')[0]
                            if subset_name in transforms:
                                x = scores[metric][key]
                                scores[metric][key] = eval(transforms[subset_name])

                result = {}
                for metric in scores:
                    if default_metric == 'standard_deviation':
                        avg = sum(scores[metric].values()) / len(scores[metric])
                        variance = sum((scores[metric][k] - avg) ** 2 for k in scores[metric]) / len(scores[metric])
                        scores[metric] = result[metric] = math.sqrt(variance)
                    elif default_metric == 'harmonic_mean':
                        # Check for non-positive values that would cause issues in harmonic mean
                        if any(scores[metric][k] <= 0 for k in scores[metric]):
                            self.logger.warning(f'Non-positive values found when calculating harmonic mean for {sg["name"]}')
                            # Handle non-positive values (either skip or use a small positive value)
                            numerator = len(scores[metric])
                            denominator = sum(1 / max(scores[metric][k], 1) for k in scores[metric])
                        else:
                            numerator = len(scores[metric])
                            denominator = sum(1 / scores[metric][k] for k in scores[metric])
                        scores[metric] = result[metric] = numerator / denominator
                    else:
                        if sg.get('weights', []):
                            # check sg['weights'][k] != 0 in case of scores[metric][k] is NaN
                            try:
                                numerator = sum(scores[metric][k] * sg['weights'][k] for k in sg['weights'] if sg['weights'][k] != 0)
                            except KeyError:
                                tmp_scores = {metric: {k.split('@')[0]: v for k, v in scores[metric].items()}}
                                numerator = sum(tmp_scores[metric][k] * sg['weights'][k] for k in sg['weights'] if sg['weights'][k] != 0)
                            denominator = sum(sg['weights'].values())
                        else:
                            numerator = sum(scores[metric].values())
                            denominator = len(scores[metric])
                        if default_metric == 'sum':
                            scores[metric] = result[metric] = numerator
                        else:
                            scores[metric] = result[metric] = numerator / denominator
                    eval_modes = list(set(eval_modes))
                    eval_mode = eval_modes[0] if len(eval_modes) == 1 else 'mixed'

                # add to global results
                raw_results[model_abbr].setdefault(sg['name'], {}).update(scores)
                parsed_results[model_abbr].setdefault(sg['name'], {}).update(result)
                dataset_metrics.setdefault(sg['name'], []).extend(group_metrics)
                dataset_eval_mode[sg['name']] = eval_mode

        return raw_results, parsed_results, dataset_metrics, dataset_eval_mode

    def _format_table(self, parsed_results, dataset_metrics, dataset_eval_mode, required_dataset_abbrs=None, skip_all_slash=False):
        dataset_abbrs = [dataset_abbr_from_cfg(dataset) for dataset in self.dataset_cfgs]
        prompt_version = {dataset_abbr_from_cfg(d): get_prompt_hash(d)[:6] for d in self.dataset_cfgs}

        summarizer_dataset_abbrs = []
        if required_dataset_abbrs is None:
            # display all dataset metrics included in the config
            for dataset_abbr in dataset_abbrs:
                if dataset_abbr in dataset_metrics:
                    for metric in dataset_metrics[dataset_abbr]:
                        summarizer_dataset_abbrs.append((dataset_abbr, metric))
                else:
                    summarizer_dataset_abbrs.append((dataset_abbr, None))
            # along with all possible group metrics
            for dataset_abbr in dataset_metrics:
                for metric in dataset_metrics[dataset_abbr]:
                    if (dataset_abbr, metric) not in summarizer_dataset_abbrs:
                        summarizer_dataset_abbrs.append((dataset_abbr, metric))
        else:
            # follow the required order
            for item in required_dataset_abbrs:
                if isinstance(item, str):
                    summarizer_dataset_abbrs.append((item, None))
                elif isinstance(item, (list, tuple)):
                    summarizer_dataset_abbrs.append((item[0], item[1]))

        table = []
        header = ['dataset', 'version', 'metric', 'mode'] + self.model_abbrs
        table.append(header)
        for dataset_abbr, metric in summarizer_dataset_abbrs:
            if dataset_abbr not in dataset_metrics:
                if not skip_all_slash:
                    table.append([dataset_abbr, '-', '-', '-'] + ['-'] * len(self.model_abbrs))
                continue
            if metric is None:
                metric = dataset_metrics[dataset_abbr][0]
            elif metric in dataset_metrics[dataset_abbr]:
                pass
            else:
                if not skip_all_slash:
                    table.append([dataset_abbr, '-', '-', '-'] + ['-'] * len(self.model_abbrs))
                continue

            row = [dataset_abbr, prompt_version.get(dataset_abbr, '-'), metric, dataset_eval_mode.get(dataset_abbr, '-')]
            for model_abbr in self.model_abbrs:
                if dataset_abbr in parsed_results[model_abbr]:
                    row.append('{:.02f}'.format(parsed_results[model_abbr][dataset_abbr][metric]))
                else:
                    row.append('-')
            table.append(row)
        return table

    def _format_raw_txt(self, raw_results):
        lines = []
        for model_abbr in self.model_abbrs:
            lines.append(f'### {model_abbr}')
            lines.append('')
            lines.append('```json')
            lines.append(
                json.dumps(raw_results.get(model_abbr, {}),
                           ensure_ascii=False,
                           indent=2,
                           default=str))
            lines.append('```')
            lines.append('')
        return '\n'.join(lines)

    def _stats_for(self, model_abbr, dataset_abbr):
        stats = self.prediction_stats.get(model_abbr, {}).get(dataset_abbr)
        if stats is not None:
            return stats
        # group row: aggregate subset stats
        for sg in self.summary_groups:
            if sg.get('name') != dataset_abbr:
                continue
            subset_stats = []
            for subset in sg.get('subsets', []):
                sub_abbr = subset[0] if isinstance(subset, (list, tuple)) else subset
                sub_stats = self.prediction_stats.get(model_abbr, {}).get(sub_abbr)
                if sub_stats is not None:
                    subset_stats.append(sub_stats)
            if subset_stats:
                return merge_stats(subset_stats)
        return None

    @staticmethod
    def _format_time(value):
        if value is None:
            return '-'
        try:
            value = float(value)
        except Exception:
            return '-'
        if float(value).is_integer():
            return str(int(value))
        return f'{value:.1f}'

    def _format_stats_columns(self, model_abbr, dataset_abbr):
        stats = self._stats_for(model_abbr, dataset_abbr)
        status = self.prediction_meta_status.get(model_abbr, {}).get(
            dataset_abbr)
        if stats is None:
            err_str = '-'
            if status == 'missing':
                meta = self.eval_meta.get(model_abbr, {}).get(dataset_abbr)
                if isinstance(meta, dict) and meta.get('infer_error_count') is not None:
                    count = meta.get('infer_error_count') or 0
                    rate = meta.get('infer_error_rate')
                    if rate is not None:
                        err_str = f'{count} ({rate * 100:.1f}%)'
                    else:
                        err_str = str(count)
            return [err_str] + ['-'] * 6
        total = stats.get('total')
        err = stats.get('error')
        if total:
            err_str = f'{err} ({err / total * 100:.1f}%)'
        else:
            err_str = '-'
        fr = stats.get('finish_reason') or {}
        if total:
            trunc = fr.get('length', 0) / total * 100
            trunc_str = f'{trunc:.1f}%'
        else:
            trunc_str = '-'
        tokens = stats.get('tokens') or {}
        if total:
            avg_in = str(round(tokens.get('input', 0) / total))
            avg_out = str(round(tokens.get('output', 0) / total))
        else:
            avg_in = avg_out = '-'
        time_str = self._format_time(stats.get('wall_time_s'))
        cost = stats.get('cost')
        if isinstance(cost, dict) and cost.get('total') is not None:
            currency = cost.get('currency') or 'USD'
            cost_str = f"{cost['total']:.2f} {currency}"
        else:
            cost_str = '-'
        return [err_str, trunc_str, avg_in, avg_out, time_str, cost_str]

    def _format_model_detail_table(self, model_abbr, table, model_idx):
        header = ['dataset', 'version', 'metric', 'mode', 'score', 'n',
                  'err', 'trunc%', 'avg_in_tok', 'avg_out_tok',
                  'total_infer_time_s', 'total_infer_cost']
        detail_table = [header]
        for row in table[1:]:
            dataset_abbr = row[0]
            version = row[1]
            metric = row[2]
            mode = row[3]
            score = row[4 + model_idx] if len(row) > 4 + model_idx else '-'
            stats = self._stats_for(model_abbr, dataset_abbr)
            n_str = '-'
            if stats is not None and stats.get('total') is not None:
                n_str = str(stats['total'])
            stats_cols = self._format_stats_columns(model_abbr, dataset_abbr)
            detail_table.append(
                [dataset_abbr, version, metric, mode, score, n_str] +
                stats_cols)
        return self._format_md_table(detail_table)

    def _format_details_md(self, time_str, table, raw_txts):
        model_abbrs = table[0][4:] if table and len(table[0]) > 4 else []
        parts = [f'# Summary Details {time_str}', '', '## Model details', '']
        for model_idx, model_abbr in enumerate(model_abbrs):
            parts.append(f'### {model_abbr}')
            parts.append('')
            parts.append(
                self._format_model_detail_table(model_abbr, table,
                                                model_idx).rstrip())
            parts.append('')
        parts.append('## Raw results')
        parts.append('')
        parts.append(raw_txts)
        return '\n'.join(parts) + '\n'

    @staticmethod
    def _format_md_table(table):
        table_head_str = '| ' + ' | '.join(table[0]) + ' |\n'
        table_mid_list = ['-----' for _ in range(len(table[0]))]
        table_mid_str = '|' + ' | '.join(table_mid_list) + '|\n'

        md_table_str = table_head_str + table_mid_str
        for row in table[1:]:
            curr_str = '| ' + ' | '.join(row) + ' |\n'
            md_table_str += curr_str
        return md_table_str

    def _resolve_summary_paths(self, output_path, time_str):
        if output_path is None:
            base = osp.join(self.work_dir, 'summary', f'summary_{time_str}')
        else:
            base = output_path
            for ext in ('.txt', '.csv', '.md'):
                if base.endswith(ext):
                    base = base[:-len(ext)]
                    break
        return base + '.csv', base + '.md', base + '_details.md'

    def _output_to_file(self, output_path, time_str, table, raw_txts):
        # output to file: csv / md unchanged, plus the new _details.md
        output_csv_path, output_md_path, output_details_path = \
            self._resolve_summary_paths(output_path, time_str)

        output_dir = osp.split(output_md_path)[0]
        mmengine.mkdir_or_exist(output_dir)

        # process md table
        md_table = self._format_md_table(table)

        table = [[col.replace(',', ' ') if isinstance(col, str) else col for col in row] for row in table]
        with open(output_csv_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join([','.join(row) for row in table]) + '\n')
        self.logger.info(f'write csv to {osp.abspath(output_csv_path)}')

        with open(output_md_path, 'w', encoding='utf-8') as f:
            f.write(md_table)
        print(f'\n\nThe markdown format results is as below:\n\n{md_table}')
        self.logger.info(f'write markdown summary to {osp.abspath(output_md_path)}')

        details_md = self._format_details_md(time_str, table, raw_txts)
        with open(output_details_path, 'w', encoding='utf-8') as f:
            f.write(details_md)
        self.logger.info(
            f'write summary details to {osp.abspath(output_details_path)}')
        return output_csv_path, output_md_path, output_details_path

    def summarize(
        self,
        output_path: str = None,
        time_str: str = datetime.now().strftime('%Y%m%d_%H%M%S')):  # noqa

        # pick up results
        raw_results, parsed_results, dataset_metrics, dataset_eval_mode = self._pick_up_results()

        # calculate group metrics
        raw_results, parsed_results, dataset_metrics, dataset_eval_mode = \
            self._calculate_group_metrics(raw_results, parsed_results, dataset_metrics, dataset_eval_mode)

        # format table
        table = self._format_table(parsed_results, dataset_metrics, dataset_eval_mode, required_dataset_abbrs=self.dataset_abbrs)

        # format raw txt
        raw_txts = self._format_raw_txt(raw_results)

        # input digest (result files + prediction meta) for manifest
        input_digest, input_count = self._compute_input_digest()

        # idempotency: skip if the previous successful summary used the
        # exact same inputs and its files still exist
        last_event = last_summary_event(self.work_dir)
        if (output_path is None and last_event
                and last_event.get('status') == 'success'
                and last_event.get('input_digest') == input_digest):
            last_paths = last_event.get('paths') or []
            if last_paths and all(
                    osp.exists(osp.join(self.work_dir, p))
                    for p in last_paths):
                self.logger.info(
                    'Summary inputs unchanged (digest match); '
                    'skip regenerating summary.')
                return

        # output to screen
        print(tabulate.tabulate(table, headers='firstrow', floatfmt='.2f'))

        # output to .csv / .md / _details.md files
        try:
            output_csv_path, output_md_path, output_details_path = \
                self._output_to_file(output_path, time_str, table, raw_txts)
        except Exception:
            try:
                append_event(
                    self.work_dir, {
                        'kind': 'summary',
                        'paths': [],
                        'scope': {'models': None, 'datasets': None},
                        'input_digest': input_digest,
                        'input_count': input_count,
                        'summarizer_config_hash': self._summarizer_config_hash(),
                        'status': 'error',
                    })
            except Exception:
                pass
            raise

        try:
            rel_paths = [
                osp.relpath(p, self.work_dir).replace(os.sep, '/')
                for p in (output_csv_path, output_md_path,
                          output_details_path)
            ]
            append_event(
                self.work_dir, {
                    'kind': 'summary',
                    'paths': rel_paths,
                    'scope': {'models': None, 'datasets': None},
                    'input_digest': input_digest,
                    'input_count': input_count,
                    'summarizer_config_hash': self._summarizer_config_hash(),
                    'status': 'success',
                })
        except Exception as e:
            self.logger.warning(f'Failed to append summary manifest event: {e}')

        if self.lark_reporter:
            content = f'{getpass.getuser()} 的'
            content += f'详细评测汇总已输出至 {osp.abspath(output_md_path)}'
            self.lark_reporter.post(content)

    def _summarizer_config_hash(self):
        try:
            cfg = self.cfg.get('summarizer', {}) or {}
            return compute_config_hash(cfg, exclude_keys=[])
        except Exception:
            return None

    def _compute_input_digest(self):
        entries = []
        for model in self.model_cfgs:
            model_abbr = model_abbr_from_cfg_used_in_summarizer(model)
            for dataset in self.dataset_cfgs:
                dataset_abbr = dataset_abbr_from_cfg(dataset)
                filepath = get_infer_output_path(
                    model, dataset, osp.join(self.work_dir, 'results'))
                if not osp.exists(filepath):
                    continue
                try:
                    with open(filepath, 'rb') as f:
                        result_hash = hashlib.sha256(f.read()).hexdigest()
                except Exception:
                    result_hash = None
                pred_path = get_infer_output_path(
                    model, dataset, osp.join(self.work_dir, 'predictions'))
                try:
                    meta_hash = prediction_meta_hash(pred_path)
                except Exception:
                    meta_hash = None
                entries.append(
                    f'{model_abbr}|{dataset_abbr}|{result_hash}|{meta_hash}')
        entries.sort()
        digest = hashlib.sha256('\n'.join(entries).encode('utf-8')).hexdigest()
        return 'sha256:' + digest, len(entries)
