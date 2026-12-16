"""RevOps metrics: calculate a sales or revenue metric from small tables."""

import re
from decimal import Decimal

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS
from opencompass.utils.text_postprocessors import extract_non_reasoning_content

# Half of the last digit that the question asks for, so any correctly rounded
# or more precise answer is accepted and the next rounding step is not.
TOLERANCE = {
    'percent': Decimal('0.05'),
    'ratio': Decimal('0.005'),
    'money': Decimal('0.5'),
}
# What may follow the number, besides a full stop.
SUFFIX = {
    'percent': r'(?:%|percent)?',
    'ratio': r'(?:x|×|times)?',
    'money': r'(?:USD|dollars)?',
}
# "Final answer" counts as the marker only when an answer should follow, so a
# later remark such as "the final answer above is rounded" is plain text.
MARKER = re.compile(r'final answer[*_` \t]*(?:[:：=]|is\b|$|(?=[-+$\\]*[0-9]))',
                    re.IGNORECASE | re.MULTILINE)
# A number that stands alone, unlike the digits in labels such as A05 or Q3.
LOOSE_NUMBER = re.compile(r'(?<![A-Za-z0-9])[0-9]')
NUMBER = r'[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?'


def _clean(line):
    """Remove Markdown and LaTeX wrapping from one line."""
    line = line.replace('{,}', ',').replace('−', '-')
    line = re.sub(r'\\(?:boxed|text|mathbf|mathrm)\b', '', line)
    line = re.sub(r'\\[\[\](),;! ]', '', line)
    return re.sub(r'[\\*_`${}≈~]', '', line).strip(' \t:：')


def _parse_number(line, unit):
    label = r'(?:[A-Za-z ]+=\s*)?'  # as in "NRR = 97.2%"
    prefix = r'(?:USD?\s*)?' if unit == 'money' else ''
    match = re.fullmatch(
        rf'{label}{prefix}({NUMBER})\s*{SUFFIX[unit]}\s*(?:\(rounded\))?\.?',
        line, re.IGNORECASE)
    return Decimal(match.group(1).replace(',', '')) if match else None


def extract_final_answer(text, unit):
    """Return the number on the final answer line as a Decimal, or None.

    None means there is no such line, it holds anything but one number, two
    such lines disagree, or more numbers follow the last one.
    """
    if not isinstance(text, str):
        return None
    text = extract_non_reasoning_content(text)
    if '<think>' in text:  # the reasoning was cut off before any answer
        return None
    values, rest = [], []
    for marker in MARKER.finditer(text):
        lines = [_clean(line) for line in text[marker.end():].splitlines()]
        lines = [line for line in lines if line]
        values.append(_parse_number(lines[0], unit) if lines else None)
        rest = lines[1:]
    if not values or values[-1] is None or LOOSE_NUMBER.search(' '.join(rest)):
        return None
    if any(value not in (None, values[-1]) for value in values):
        return None
    return values[-1]


def _matches(value, target, unit):
    return value is not None and abs(value -
                                     Decimal(target)) <= TOLERANCE[unit]


@ICL_EVALUATORS.register_module()
class RevOpsMetricsEvaluator(BaseEvaluator):
    """Score the number on the final answer line against the right value.

    Besides accuracy, overall and by metric and difficulty, it reports
    ``trap_rate``: the share of replies that equal one of the wrong values
    stored with the item, each of which comes from ignoring one stated rule.
    """

    def score(self, predictions, references, test_set):
        if not len(predictions) == len(references) == len(test_set):
            return {'error': 'preds, refs and test set have different length'}
        details, groups = [], {}
        for pred, answer, item in zip(predictions, references, test_set):
            unit = item['unit']
            value = extract_final_answer(pred, unit)
            correct = _matches(value, answer, unit)
            ignored = [
                trap['rule_ignored'] for trap in item['traps']
                if _matches(value, trap['answer'], unit)
            ]
            details.append({
                'pred': None if value is None else str(value),
                'answer': answer,
                'correct': correct,
                'rule_ignored': ignored[0] if ignored else None,
            })
            for group in (item['metric'], item['difficulty']):
                groups.setdefault(group, []).append(correct)
        if not details:
            return {'error': 'no predictions'}

        def percent(flags):
            return 100 * sum(flags) / len(flags)

        result = {
            'accuracy': percent([d['correct'] for d in details]),
            'trap_rate': percent([bool(d['rule_ignored']) for d in details]),
            'no_answer_rate': percent([d['pred'] is None for d in details]),
        }
        result.update({
            f'accuracy/{group}': percent(flags)
            for group, flags in groups.items()
        })
        result['details'] = details
        return result
