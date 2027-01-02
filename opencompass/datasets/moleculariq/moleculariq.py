import json
import os
import re
import sys

from datasets import Dataset

from opencompass.datasets.base import BaseDataset
from opencompass.openicl.icl_evaluator.icl_base_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET
from opencompass.utils import get_data_path

# moleculariq_core 与本文件同目录，需手动加入 sys.path
_DATASET_DIR = os.path.dirname(os.path.abspath(__file__))
if _DATASET_DIR not in sys.path:
    sys.path.insert(0, _DATASET_DIR)

from moleculariq_core.rewards.constraint_reward import \
    multi_constraint_generation_reward  # noqa: E402
from moleculariq_core.rewards.count_reward import \
    multi_count_dict_reward  # noqa: E402
from moleculariq_core.rewards.index_reward import \
    multi_index_identification_reward  # noqa: E402


class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _reject_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(f'Duplicate JSON key: {key!r}')
        obj[key] = value
    return obj


def _strip_think_tags(text):
    """Remove reasoning <think>...</think> blocks before answer extraction."""
    cleaned = re.sub(r'<think>.*?</think>',
                     '',
                     text,
                     flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'<think>.*',
                     '',
                     cleaned,
                     flags=re.DOTALL | re.IGNORECASE)
    close_matches = list(re.finditer(r'</think>', cleaned, re.IGNORECASE))
    if close_matches:
        cleaned = cleaned[close_matches[-1].end():]
    return cleaned


def _loads_unique_json_dict(raw):
    parsed = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    return parsed if isinstance(parsed, dict) else None


def extract_json(prediction):
    """从模型输出的 <answer>...</answer> 标签中提取内容。

    模型输出格式示例：
      <answer>"ring count": 2, "halogen indices": [3, 7]</answer>
      <answer>"smiles": "CC(O)C"</answer>

    返回值：
      - dict：内容可解析为无重复键的 JSON 对象时
      - str：内容为裸数字或 SMILES 等纯字符串时
      - None：未找到标签、内容为空、或 JSON 含重复键时
    """
    if not isinstance(prediction, str):
        return None
    cleaned = _strip_think_tags(prediction)
    matches = re.findall(r'<answer>(.*?)</answer>', cleaned,
                         re.DOTALL | re.IGNORECASE)
    if not matches:
        return None
    content = matches[-1].strip()
    if not content:
        return None

    candidates = []
    if content.startswith('{'):
        candidates.append(content)
    candidates.append('{' + content + '}')
    if not content.startswith('{') and content.endswith('}'):
        candidates.append('{' + content[:-1] + '}')

    for candidate in candidates:
        try:
            parsed = _loads_unique_json_dict(candidate)
            if parsed is not None:
                return parsed
        except _DuplicateKeyError:
            return None
        except json.JSONDecodeError:
            continue

    # 兜底：返回原始字符串（裸数字、SMILES 等）
    return content


@LOAD_DATASET.register_module()
class MoleculariqDataset(BaseDataset):

    @staticmethod
    def load(path: str, name: str, **kwargs):
        new_data = []
        filename = name if name.endswith('.jsonl') else name + '.jsonl'
        filepath = os.path.join(get_data_path(path), filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                # generation 任务 target 为 null，ground_truth 取 constraints
                target = item.get('target')
                ground_truth = (target if target is not None else
                                item.get('constraints'))
                new_data.append({
                    'id': item['uid'],
                    'prompt': item['question'],
                    'ground_truth': ground_truth,
                })
        return Dataset.from_list(new_data)


@ICL_EVALUATORS.register_module()
class MoleculariqCountEvaluator(BaseEvaluator):
    """Count 任务评测：所有属性计数完全正确才得 1 分。

    输出指标：
      score  – 精确匹配准确率 (%)
      valid  – 可解析为 JSON 的预测比例 (%)
    """

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different length'
            }

        scores, valids, details = [], [], []
        for pred_raw, ref in zip(predictions, references):
            pred = extract_json(pred_raw)
            if pred is None:
                scores.append(0.0)
                valids.append(0)
                details.append({
                    'pred': None,
                    'answer': ref,
                    'score': 0,
                    'correct': 0
                })
                continue

            valids.append(1 if isinstance(pred, dict) else 0)
            reward = multi_count_dict_reward(pred, ref)
            scores.append(reward)
            details.append({
                'pred': pred,
                'answer': ref,
                'score': reward,
                'correct': int(reward == 1.0)
            })

        n = len(scores)
        return {
            'score': sum(scores) / n * 100 if n > 0 else 0.0,
            'valid': sum(valids) / n * 100 if n > 0 else 0.0,
            'details': details,
        }


@ICL_EVALUATORS.register_module()
class MoleculariqIndexEvaluator(BaseEvaluator):
    """Index 任务评测：所有属性的原子索引集合完全正确才得 1 分。

    输出指标：
      score  – 精确匹配准确率 (%)
      valid  – 可解析为 JSON 的预测比例 (%)
    """

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different length'
            }

        scores, valids, details = [], [], []
        for pred_raw, ref in zip(predictions, references):
            pred = extract_json(pred_raw)
            if pred is None:
                scores.append(0.0)
                valids.append(0)
                details.append({
                    'pred': None,
                    'answer': ref,
                    'score': 0,
                    'correct': 0
                })
                continue

            valids.append(1 if isinstance(pred, dict) else 0)
            reward = multi_index_identification_reward(pred, ref)
            scores.append(reward)
            details.append({
                'pred': pred,
                'answer': ref,
                'score': reward,
                'correct': int(reward == 1.0)
            })

        n = len(scores)
        return {
            'score': sum(scores) / n * 100 if n > 0 else 0.0,
            'valid': sum(valids) / n * 100 if n > 0 else 0.0,
            'details': details,
        }


@ICL_EVALUATORS.register_module()
class MoleculariqGenerationEvaluator(BaseEvaluator):
    """Generation 任务评测：生成分子满足全部约束才得 1 分。

    输出指标：
      score  – 全约束满足准确率 (%)
      valid  – 合法 SMILES 比例 (%)
    """

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different length'
            }

        scores, valids, details = [], [], []
        for pred_raw, ref in zip(predictions, references):
            pred = extract_json(pred_raw)
            if pred is None:
                scores.append(0.0)
                valids.append(0)
                details.append({
                    'pred': None,
                    'constraints': ref,
                    'score': 0,
                    'correct': 0
                })
                continue

            result = multi_constraint_generation_reward(pred,
                                                        ref,
                                                        return_details=True)
            reward = result.get('reward', 0.0)
            valid_smiles = result.get('valid_smiles', False)

            scores.append(reward)
            valids.append(1 if valid_smiles else 0)
            details.append({
                'pred': pred,
                'constraints': ref,
                'score': reward,
                'correct': int(reward == 1.0),
                'valid_smiles': valid_smiles,
            })

        n = len(scores)
        return {
            'score': sum(scores) / n * 100 if n > 0 else 0.0,
            'valid': sum(valids) / n * 100 if n > 0 else 0.0,
            'details': details,
        }
