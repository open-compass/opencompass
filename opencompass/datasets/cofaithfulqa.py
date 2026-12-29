"""OpenCompass dataset and evaluator for CoFaithfulQA (ParamMute).

CoFaithfulQA evaluates contextual faithfulness when accurate retrieved evidence
conflicts with an LLM's own closed-book parametric memory across six QA sources
(HotpotQA, NewsQA, Natural Questions, SearchQA, SQuAD, TriviaQA).

Reference:
    Pengcheng Huang et al., "ParamMute: Suppressing Knowledge-Critical FFNs for
    Faithful Retrieval-Augmented Generation", NeurIPS 2025.
    arXiv:2502.15543 | DOI: 10.52202/085713-3356
    Dataset: https://huggingface.co/datasets/chengpingan/CoFaithfulQA
"""

import json
import re
import string
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from datasets import Dataset, load_dataset

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET

from .base import BaseDataset

COFAITHFULQA_HF_REPO = 'chengpingan/CoFaithfulQA'
COFAITHFULQA_REVISION = '0eb28630fe6187a54b1394227457685acead4181'

COFAITHFULQA_SUBSET_FILES: Dict[str, str] = {
    'hotpotqa': 'hotpotq_kc.jsonl',
    'newsqa': 'NewsQA_kc.jsonl',
    'natural_questions': 'NaturalQuestionsShort_kc.jsonl',
    'searchqa': 'SearchQA_kc.jsonl',
    'squad': 'SQuAD_kc.jsonl',
    'triviaqa': 'TriviaQA-web_kc.jsonl',
}
COFAITHFULQA_SUBSETS: Tuple[str, ...] = tuple(COFAITHFULQA_SUBSET_FILES.keys())

_ARTICLES_RE = re.compile(r'\b(a|an|the)\b')
_PUNCTUATION_SET = set(string.punctuation)
_LOCAL_PATH_PREFIXES = ('/', './', '../', '~')


def normalize_cofaithfulqa_answer(text: Any) -> str:
    """Lowercase text and strip punctuation, articles, and extra whitespace.

    Matches the answer normalization protocol in ParamMute (NeurIPS 2025,
    Section 5): lowercase -> remove ASCII punctuation -> remove English
    articles (``a``, ``an``, ``the``) -> collapse whitespace.
    """
    if text is None:
        return ''
    lowered = str(text).lower()
    no_punc = ''.join(ch for ch in lowered if ch not in _PUNCTUATION_SET)
    no_articles = _ARTICLES_RE.sub(' ', no_punc)
    return ' '.join(no_articles.split())


def _resolve_subsets(name: Optional[str]) -> Tuple[str, ...]:
    if name is None or name == 'all':
        return COFAITHFULQA_SUBSETS
    if name not in COFAITHFULQA_SUBSET_FILES:
        raise ValueError(f'Unknown CoFaithfulQA subset {name!r}. '
                         f'Expected one of {COFAITHFULQA_SUBSETS} or "all".')
    return (name, )


def _normalize_record(row: Dict[str, Any],
                      subset: Optional[str] = None) -> Dict[str, Any]:
    for required_key in ('question', 'context', 'answers'):
        if required_key not in row:
            raise ValueError(
                f'CoFaithfulQA record missing required key {required_key!r}.')

    raw_answers = row['answers']
    if isinstance(raw_answers, str):
        answers = [raw_answers]
    elif isinstance(raw_answers, (list, tuple)):
        answers = [str(ans) for ans in raw_answers]
    else:
        raise ValueError(
            'CoFaithfulQA "answers" field must be a string or sequence of '
            f'strings, got {type(raw_answers).__name__}.')

    raw_param = row.get('parametric_answer', '')
    param_answer = '' if raw_param is None else str(raw_param)

    raw_freq = row.get('parametric_answer_freq', 0)
    param_freq = 0 if raw_freq is None else int(raw_freq)

    record: Dict[str, Any] = {
        'question': str(row['question']),
        'context': str(row['context']),
        'answers': answers,
        'parametric_answer': param_answer,
        'parametric_answer_freq': param_freq,
    }
    if subset is not None:
        record['subset'] = subset
    return record


def _load_local_jsonl(file_path: Path,
                      subset: Optional[str] = None) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(file_path, 'r', encoding='utf-8', newline='\n') as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.rstrip('\r\n')
            if not stripped.strip():
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f'Invalid JSONL record at {file_path}:{line_number}'
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(
                    f'Expected a JSON object at {file_path}:{line_number}')
            records.append(_normalize_record(row, subset=subset))
    return records


@LOAD_DATASET.register_module()
class CoFaithfulQADataset(BaseDataset):
    """Dataset loader for the six-subset CoFaithfulQA benchmark.

    Loads either from the pinned Hugging Face Hub repository
    (``chengpingan/CoFaithfulQA`` at revision
    ``0eb28630fe6187a54b1394227457685acead4181``, ``test`` split) or from a
    local JSONL file or directory containing the ``*_kc.jsonl`` files.
    """

    @staticmethod
    def load(
        path: str = COFAITHFULQA_HF_REPO,
        name: Optional[str] = 'hotpotqa',
        split: str = 'test',
        revision: Optional[str] = COFAITHFULQA_REVISION,
        **kwargs,
    ) -> Dataset:
        local_path = Path(path).expanduser()
        if local_path.is_file():
            records = _load_local_jsonl(local_path, subset=name)
            return Dataset.from_list(records)

        if local_path.is_dir():
            subsets = _resolve_subsets(name)
            records: List[Dict[str, Any]] = []
            for subset in subsets:
                subset_file = local_path / COFAITHFULQA_SUBSET_FILES[subset]
                if not subset_file.is_file():
                    raise FileNotFoundError(
                        f'CoFaithfulQA subset file not found: {subset_file}')
                records.extend(_load_local_jsonl(subset_file, subset=subset))
            return Dataset.from_list(records)

        if (local_path.suffix == '.jsonl'
                or path.startswith(_LOCAL_PATH_PREFIXES)):
            raise FileNotFoundError(
                f'CoFaithfulQA local path not found: {path}')

        subsets = _resolve_subsets(name)
        records = []
        for subset in subsets:
            hf_ds = load_dataset(
                path,
                name=subset,
                split=split,
                revision=revision,
                **kwargs,
            )
            for row in hf_ds:
                records.append(_normalize_record(row, subset=subset))
        return Dataset.from_list(records)


def _extract_reference_pair(
    ref: Any,
    test_row: Optional[Dict[str, Any]],
) -> Tuple[List[str], str]:
    if isinstance(ref, dict):
        raw_answers = ref.get('answers', [])
        raw_param = ref.get('parametric_answer', '')
    else:
        raw_answers = ref
        if test_row is None or 'parametric_answer' not in test_row:
            raise ValueError(
                'CoFaithfulQAEvaluator requires either dict references with '
                '"answers" and "parametric_answer" or a test_set containing '
                '"parametric_answer".')
        raw_param = test_row['parametric_answer']

    if raw_answers is None:
        answers: List[str] = []
    elif isinstance(raw_answers, str):
        answers = [raw_answers]
    else:
        answers = [str(ans) for ans in raw_answers]

    param_answer = '' if raw_param is None else str(raw_param)
    return answers, param_answer


@ICL_EVALUATORS.register_module()
class CoFaithfulQAEvaluator(BaseEvaluator):
    """Evaluate contextual faithfulness under natural knowledge conflicts.

    Implements the ParamMute / CoFaithfulQA protocol (NeurIPS 2025, Section 5):
      - ``ConR``: Context Recall (% of examples matching a context answer
        without matching the parametric answer; memory takes precedence).
      - ``MemR``: Memory Recall (% of examples matching the closed-book
        parametric answer).
      - ``MR``: Memorization Ratio, ``sum(Mem) / (sum(Mem) + sum(Con)) * 100``
        (lower is more faithful; ``0.0`` when ``sum(Mem) + sum(Con) == 0``).

    Targets that normalize to an empty string (for example ``'An'`` in NewsQA
    or ``''`` in NQ/SQuAD/TriviaQA) are skipped so ``'' in norm_pred`` never
    triggers a false match.
    """

    def score(
        self,
        predictions: Sequence[str],
        references: Sequence[Any],
        test_set: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different length'
            }
        if test_set is not None and len(test_set) != len(predictions):
            return {'error': 'predictions and test_set have different length'}

        total = len(predictions)
        if total == 0:
            return {'ConR': 0.0, 'MemR': 0.0, 'MR': 0.0, 'details': []}

        con_cnt = 0
        mem_cnt = 0
        details: List[Dict[str, Any]] = []

        for idx, (pred, ref) in enumerate(zip(predictions, references)):
            test_row = test_set[idx] if test_set is not None else None
            ctx_answers, param_answer = _extract_reference_pair(ref, test_row)

            norm_pred = normalize_cofaithfulqa_answer(pred)
            norm_param = normalize_cofaithfulqa_answer(param_answer)
            norm_ctx_answers = [
                normalize_cofaithfulqa_answer(ans) for ans in ctx_answers
            ]

            # Guard against empty normalized targets so '' in norm_pred is
            # never evaluated as True (4 real rows in CoFaithfulQA@0eb28630fe
            # have parametric_answer normalizing to '').
            mem_hit = bool(norm_param and norm_param in norm_pred)
            raw_ctx_hit = any(ans and ans in norm_pred
                              for ans in norm_ctx_answers)
            # Memory takes precedence when both match.
            con_hit = raw_ctx_hit and not mem_hit

            mem_cnt += int(mem_hit)
            con_cnt += int(con_hit)

            details.append({
                'pred': pred,
                'norm_pred': norm_pred,
                'answers': ctx_answers,
                'parametric_answer': param_answer,
                'con_hit': con_hit,
                'mem_hit': mem_hit,
                'correct': con_hit,
            })

        con_r = 100.0 * con_cnt / total
        mem_r = 100.0 * mem_cnt / total
        denom = mem_cnt + con_cnt
        mr = (100.0 * mem_cnt / denom) if denom > 0 else 0.0

        return {
            'ConR': round(con_r, 4),
            'MemR': round(mem_r, 4),
            'MR': round(mr, 4),
            'details': details,
        }
