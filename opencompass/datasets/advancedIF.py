import copy
import json
import os.path as osp
import re
from typing import Dict, List, Optional

import mmengine
from datasets import Dataset, load_dataset
from mmengine.config import ConfigDict

from opencompass.evaluator import GenericLLMEvaluator
from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import (DICT_POSTPROCESSORS, ICL_EVALUATORS,
                                  ICL_PROMPT_TEMPLATES, LOAD_DATASET)
from opencompass.utils import build_model_from_cfg, get_logger

from .base import BaseDataset

logger = get_logger()


@LOAD_DATASET.register_module()
class AdvancedIFDataset(BaseDataset):

    @staticmethod
    def load(path, name=None, **kwargs):
        """Load AdvancedIF dataset.

        Args:
            path: HuggingFace dataset path.
            name: Optional benchmark_name filter. One of
                'complex_if_single_turn_v5',
                'carried_context_multi_turn_eval_v5',
                'system_steerability_v2', or None for all.
        """
        raw_dataset = load_dataset(path)

        dataset = []
        for item in raw_dataset['train']:
            benchmark_name = item.get('benchmark_name', '')

            # Filter by subset name if specified
            if name is not None and benchmark_name != name:
                continue

            # Parse conversation_history from JSON string
            conversation_history = json.loads(item['conversation_history'])

            # Extract the last user turn as a separate column
            last_user_question = ''
            last_user_idx = -1
            for i in range(len(conversation_history) - 1, -1, -1):
                if conversation_history[i].get('role') == 'user':
                    last_user_question = conversation_history[i].get(
                        'content', '')
                    last_user_idx = i
                    break

            # Build truncated history (without last user turn) for judge prompt
            if last_user_idx >= 0:
                truncated_history = (conversation_history[:last_user_idx] +
                                     conversation_history[last_user_idx + 1:])
            else:
                truncated_history = conversation_history

            # Extract system prompt (first message with role='system')
            system_prompt = ''
            if (conversation_history
                    and conversation_history[0].get('role') == 'system'):
                system_prompt = conversation_history[0].get('content', '')

            # Format truncated history as readable text (matching original
            # AdvancedIF repo's _format_conversation_history)
            conv_lines = []
            turn = 1
            for msg in truncated_history:
                role = msg.get('role', '')
                content = msg.get('content', '')
                conv_lines.append(f'{role} [{turn}]: {content}')
                if role == 'assistant':
                    turn += 1
            full_conversation_text = '\n'.join(conv_lines)

            # Extract rubrics from prompt_metadata
            # prompt_metadata is a JSON string like {"rubrics": "[...]"}
            # where the rubrics field itself is a string containing the
            # rubric questions
            prompt_metadata = item.get('prompt_metadata', '')
            rubrics_text = ''
            if isinstance(prompt_metadata, str) and prompt_metadata:
                try:
                    metadata = json.loads(prompt_metadata)
                    rubrics_text = metadata.get('rubrics', '')
                except (json.JSONDecodeError, TypeError):
                    pass
            elif isinstance(prompt_metadata, dict):
                rubrics_text = prompt_metadata.get('rubrics', '')

            dataset.append({
                'conversation_history': conversation_history,
                'full_conversation_text': full_conversation_text,
                'last_user_question': last_user_question,
                'system_prompt': system_prompt,
                'rubrics_text': rubrics_text,
                'benchmark_name': benchmark_name,
            })

        test_dataset = Dataset.from_list(dataset)
        return test_dataset


def _extract_rubric_judgement(prediction: str) -> dict:
    """Extract full judgement from judge model output.

    Use the last complete JSON verdict, keeping its rubric checks together
    with SATISFIED_ALL_REQUIREMENTS.

    Returns:
        dict with keys:
            - satisfied: 'YES', 'NO', or 'PARSE_ERROR'
            - rubrics_check: dict of {question_key: answer} or {}
            - raw_json: the parsed JSON dict or None
    """
    result = {
        'satisfied': 'PARSE_ERROR',
        'rubrics_check': {},
        'raw_json': None,
    }

    # Judges may quote the input or correct a draft. Decode one object at
    # a time so unrelated braces and JSON inside strings stay out of scope.
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        start = prediction.find('{', pos)
        if start == -1:
            break
        try:
            parsed, pos = decoder.raw_decode(prediction, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        satisfied = parsed.get('SATISFIED_ALL_REQUIREMENTS', '')
        if not isinstance(satisfied, str):
            continue
        verdict = satisfied.strip().upper()
        if verdict in ('YES', 'NO'):
            checks = parsed.get('rubrics_check')
            result['raw_json'] = parsed
            result['satisfied'] = verdict
            if isinstance(checks, dict):
                result['rubrics_check'] = checks
            else:
                result['rubrics_check'] = {}

    if result['raw_json'] is not None:
        return result

    # Fallback: look for YES/NO near SATISFIED_ALL_REQUIREMENTS
    satisfied_match = re.search(
        r'"SATISFIED_ALL_REQUIREMENTS"\s*:\s*"(YES|NO)"', prediction,
        re.IGNORECASE)
    if satisfied_match:
        result['satisfied'] = satisfied_match.group(1).upper()

    return result


@DICT_POSTPROCESSORS.register_module()
def advancedif_rubric_postprocess(output: dict, output_path: str) -> dict:
    """Postprocess the rubric judge output.

    Follows the original AdvancedIF repo's _calculate_stats logic:

    - accuracy (overall_pass_rate): samples with SATISFIED_ALL_REQUIREMENTS
      == YES / total samples. Failed/parse-error samples count as wrong
      (pull down the rate but still in denominator).
    - micro_pass_rate: total passed rubric questions / total rubric
      questions. Only successfully parsed samples contribute to numerator
      and denominator. Within each sample, ALL rubrics_check items are
      counted without idx filtering or expected-count capping.
    """
    details = []
    correct_count = 0
    parse_error_count = 0
    total_rubrics = 0
    passed_rubrics = 0
    total = 0

    for k, v in output.items():
        prediction = v.get('prediction', '')
        judgement = _extract_rubric_judgement(prediction)
        satisfied = judgement['satisfied']
        rubrics_check = judgement['rubrics_check']

        total += 1

        # Sample-level: SATISFIED_ALL_REQUIREMENTS
        if satisfied == 'YES':
            correct_count += 1
        elif satisfied == 'PARSE_ERROR':
            parse_error_count += 1

        # Micro-level: only count rubrics from successfully parsed
        # samples (equivalent to original's `if r.success and
        # r.judgement`). No idx filtering — all rubrics_check items
        # participate in numerator and denominator.
        if satisfied in ('YES', 'NO'):
            for _question_key, decision_value in rubrics_check.items():
                total_rubrics += 1
                if isinstance(decision_value, str) \
                        and 'yes' in decision_value.lower():
                    passed_rubrics += 1

        details.append({
            'prediction': prediction,
            'satisfied': satisfied,
            'rubrics_check': rubrics_check,
            'correct': satisfied == 'YES',
        })

    accuracy = (correct_count / total * 100) if total > 0 else 0
    micro_pass_rate = (passed_rubrics / total_rubrics *
                       100) if total_rubrics > 0 else 0
    parse_error_rate = (parse_error_count / total * 100) if total > 0 else 0

    result = {
        'accuracy': accuracy,
        'micro_pass_rate': micro_pass_rate,
        'correct_count': correct_count,
        'total': total,
        'total_rubrics': total_rubrics,
        'passed_rubrics': passed_rubrics,
        'parse_error_count': parse_error_count,
        'parse_error_rate': parse_error_rate,
        'details': details,
    }
    return result


# ---------- Per-rubric judging ----------

_PER_RUBRIC_FIELD_RE = re.compile(
    r'\{(full_conversation_text|last_user_question|system_prompt|'
    r'prediction|rubric)\}')


def build_advancedif_rubric_judge_input(template: str, row: Dict,
                                        prediction: str, rubric: str) -> str:
    """Fill a per-rubric judge template in a single pass, so placeholders
    appearing inside the filled-in texts are left untouched."""
    fields = {
        'full_conversation_text': row['full_conversation_text'],
        'last_user_question': row['last_user_question'],
        'system_prompt': row['system_prompt'],
        'prediction': prediction,
        'rubric': rubric,
    }
    return _PER_RUBRIC_FIELD_RE.sub(lambda m: fields[m.group(1)], template)


def parse_advancedif_rubric_judgement(text: Optional[str]) -> Optional[Dict]:
    """Parse a per-rubric judge reply.

    Returns ``{'rubric_check': str, 'decision': 'YES' | 'NO'}`` from the last
    JSON object carrying a ``decision`` field, or None if there is no such
    object or the decision is not YES/NO.
    """
    if not text:
        return None
    decoder = json.JSONDecoder()
    judgement = None
    for m in re.finditer(r'\{', text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and 'decision' in obj:
            judgement = obj
    if judgement is None:
        return None
    decision = str(judgement['decision']).strip().upper()
    if decision not in ('YES', 'NO'):
        return None
    return {
        'rubric_check': judgement.get('rubric_check'),
        'decision': decision,
    }


@DICT_POSTPROCESSORS.register_module()
def advancedif_per_rubric_postprocess(output: dict, output_path: str) -> dict:
    """Aggregate per-rubric judgements into sample-level results.

    - accuracy: a sample passes only if every rubric is judged YES. A rubric
      still unparsable after all retries counts as not passed, and every
      sample stays in the denominator.
    - micro_pass_rate: YES rubrics / successfully judged rubrics, i.e.
      unparsable rubrics are left out as in advancedif_rubric_postprocess.
    """
    details = []
    correct_count = 0
    total_rubrics = 0
    judged_rubrics = 0
    passed_rubrics = 0
    judge_failed_samples = 0

    for key in sorted(output, key=int):
        v = output[key]
        judgements = v['judgements']
        decisions = [j['decision'] if j else None for j in judgements]
        correct = bool(decisions) and all(d == 'YES' for d in decisions)
        correct_count += correct
        total_rubrics += len(decisions)
        judged_rubrics += sum(d is not None for d in decisions)
        passed_rubrics += decisions.count('YES')
        judge_failed_samples += None in decisions

        details.append({
            'response':
            v['response'],
            'correct':
            correct,
            'rubrics':
            v['rubrics'],
            'decisions':
            decisions,
            'rubric_checks':
            [j['rubric_check'] if j else None for j in judgements],
            'judge_outputs':
            v['judge_outputs'],
            'judge_attempts':
            v['judge_attempts'],
        })

    total = len(details)
    return {
        'accuracy':
        correct_count / total * 100 if total else 0,
        'micro_pass_rate':
        passed_rubrics / judged_rubrics * 100 if judged_rubrics else 0,
        'correct_count':
        correct_count,
        'total':
        total,
        'total_rubrics':
        total_rubrics,
        'judged_rubrics':
        judged_rubrics,
        'passed_rubrics':
        passed_rubrics,
        'judge_failed_rubrics':
        total_rubrics - judged_rubrics,
        'judge_failed_samples':
        judge_failed_samples,
        'details':
        details,
    }


@ICL_EVALUATORS.register_module()
class AdvancedIFPerRubricEvaluator(GenericLLMEvaluator):
    """Judge each rubric of a sample with a separate judge call.

    Every (sample, rubric) pair is rendered from ``judge_template`` into
    the ``{judge_input}`` column of ``prompt_template``. All pairs go
    through one GenInferencer run, so ``judge_cfg.batch_size`` batches
    across rubrics and samples alike. Replies failing
    :func:`parse_advancedif_rubric_judgement` are re-judged, up to
    ``max_attempts`` judge calls per rubric; each round is saved to its own
    ``*_judge[_retryN].json`` for resuming.

    Args:
        judge_template (str): Per-rubric judge prompt with placeholders
            ``{full_conversation_text}``, ``{last_user_question}``,
            ``{system_prompt}``, ``{prediction}`` and ``{rubric}``.
        max_attempts (int): Maximum judge calls per rubric.
    """

    def __init__(self,
                 prompt_template: ConfigDict,
                 judge_cfg: ConfigDict,
                 judge_template: str,
                 max_attempts: int = 5,
                 dict_postprocessor: Optional[ConfigDict] = None,
                 pred_postprocessor: Optional[ConfigDict] = None) -> None:
        BaseEvaluator.__init__(self, pred_postprocessor=pred_postprocessor)
        self.prompt_template = ICL_PROMPT_TEMPLATES.build(prompt_template)
        self.judge_cfg = judge_cfg
        self.judge_pred_postprocessor = (judge_cfg
                                         or {}).get('pred_postprocessor', None)
        self.judge_template = judge_template
        self.max_attempts = max_attempts
        self.dict_postprocessor = dict_postprocessor or dict(
            type=advancedif_per_rubric_postprocess)

    def _output_path(self, name: str) -> str:
        return f'{self._out_dir}_replica{self.dataset_replica_idx}_{name}.json'

    def _judge(self, judge_inputs: List[str], name: str) -> Dict:
        output_path = self._output_path(name)
        if not osp.exists(output_path):
            logger.info(f'AdvancedIF per-rubric judge details will be saved '
                        f'at: {output_path}')
            from opencompass.datasets.lmeval import LMEvalDataset
            dataset = LMEvalDataset(reader_cfg=dict(
                input_columns=['judge_input'],
                output_column=None,
                train_split='test'),
                                    judge_input=judge_inputs)
            judge_cfg = copy.deepcopy(self.judge_cfg or self.default_judge_cfg)
            model = build_model_from_cfg(model_cfg=judge_cfg)
            out_dir, out_name = osp.split(output_path)
            inferencer = GenInferencer(
                model,
                max_out_len=judge_cfg.get('max_out_len', None),
                batch_size=judge_cfg.get('batch_size', None),
                output_json_filepath=out_dir,
                output_json_filename=out_name,
            )
            inferencer.inference(retriever=ZeroRetriever(dataset),
                                 prompt_template=self.prompt_template)
        return self._judge_postprocess(mmengine.load(output_path))

    def score(self,
              predictions: List,
              references: Optional[List] = None,
              test_set: Optional[Dataset] = None) -> Dict:
        assert test_set is not None, \
            'AdvancedIFPerRubricEvaluator needs test_set'
        assert len(predictions) == len(test_set), \
            'predictions and test_set must have the same length'
        predictions = ['' if p is None else str(p) for p in predictions]

        # one judge prompt per (sample, rubric)
        rubrics = []
        units = []
        judge_inputs = []
        for i, row in enumerate(test_set):
            sample_rubrics = json.loads(row['rubrics_text'] or '[]')
            rubrics.append(sample_rubrics)
            for rubric in sample_rubrics:
                units.append(i)
                judge_inputs.append(
                    build_advancedif_rubric_judge_input(
                        self.judge_template, row, predictions[i], rubric))

        outputs = [None] * len(units)
        judgements = [None] * len(units)
        attempts = [0] * len(units)
        pending = list(range(len(units)))
        for attempt in range(self.max_attempts):
            if not pending:
                break
            name = 'judge' if attempt == 0 else f'judge_retry{attempt}'
            judged = self._judge([judge_inputs[k] for k in pending], name)
            still_pending = []
            for j, k in enumerate(pending):
                outputs[k] = judged[str(j)]['prediction']
                attempts[k] = attempt + 1
                judgements[k] = parse_advancedif_rubric_judgement(outputs[k])
                if judgements[k] is None:
                    still_pending.append(k)
            pending = still_pending

        output = {
            str(i): {
                'response': predictions[i],
                'rubrics': rubrics[i],
                'judgements': [],
                'judge_outputs': [],
                'judge_attempts': [],
            }
            for i in range(len(predictions))
        }
        for k, i in enumerate(units):
            output[str(i)]['judgements'].append(judgements[k])
            output[str(i)]['judge_outputs'].append(outputs[k])
            output[str(i)]['judge_attempts'].append(attempts[k])

        kwargs = copy.deepcopy(self.dict_postprocessor)
        proc = kwargs.pop('type')
        if isinstance(proc, str):
            proc = DICT_POSTPROCESSORS.get(proc)
        return proc(output, self._output_path('judge'), **kwargs)
