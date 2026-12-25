"""Tests for the FLORES dataset config scoring."""

import unittest
from pathlib import Path

from mmengine.config import Config

import opencompass.datasets  # noqa: F401, registers flores postprocessors
from opencompass.registry import ICL_EVALUATORS, TEXT_POSTPROCESSORS

CONFIG_DIR = (Path(__file__).resolve().parents[2] / 'opencompass' / 'configs' /
              'datasets' / 'flores')

# FLORES-200 devtest sentences (zho_Hans) and the same sentences with one
# word removed.
ZH_REFS = [
    '他补充道：“我们现在有 4 个月大没有糖尿病的老鼠，但它们曾经得过该病。”',
    '和其他一些专家一样，他对糖尿病能否治愈持怀疑态度。'
    '他指出，这些发现与已患有 1 型糖尿病的人无关。',
]
ZH_PREDS = [
    '他补充道：“我们现在有 4 个月大没有糖尿病的老鼠，但它们得过该病。”',
    '和其他一些专家一样，他对糖尿病能否治愈持怀疑态度。'
    '他指出，这些发现与患有 1 型糖尿病的人无关。',
]


def _datasets(name):
    cfg = Config.fromfile(str(CONFIG_DIR / name))
    return {d['abbr']: d for d in cfg['flores_datasets']}


def _score(eval_cfg, predictions, references):

    def postprocessor(key):
        if key not in eval_cfg:
            return lambda text: text
        return TEXT_POSTPROCESSORS.get(eval_cfg[key]['type'])

    pred_pp = postprocessor('pred_postprocessor')
    ref_pp = postprocessor('dataset_postprocessor')
    evaluator = ICL_EVALUATORS.build(eval_cfg['evaluator'])
    return evaluator.score([pred_pp(p) for p in predictions],
                           [ref_pp(r) for r in references])['score']


class TestFloresConfig(unittest.TestCase):

    def test_chinese_target_is_segmented_before_bleu(self):
        for name in ['flores_gen_806ede.py', 'flores_gen_aad4fd.py']:
            eval_cfg = _datasets(name)['flores_100_eng-zho_simpl']['eval_cfg']
            # One missing word per sentence must not cost over a third of
            # the BLEU score; unsegmented Chinese is scored as a few long
            # tokens per sentence.
            self.assertGreater(_score(eval_cfg, ZH_PREDS, ZH_REFS), 60)

    def test_only_first_line_is_scored(self):
        for name in ['flores_gen_806ede.py', 'flores_gen_aad4fd.py']:
            eval_cfg = _datasets(name)['flores_100_eng-fra']['eval_cfg']
            score = _score(eval_cfg, [
                'Le chat dort sur le lit.\nEnglish: The cat sleeps on the bed.'
            ], ['Le chat dort sur le lit.'])
            self.assertAlmostEqual(score, 100.0)


if __name__ == '__main__':
    unittest.main()
