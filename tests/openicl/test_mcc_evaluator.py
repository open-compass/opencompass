import os
import subprocess
import sys


def test_mcc_evaluator_offline(tmp_path):
    # Hugging Face reads cache and offline settings at import time.
    env = os.environ.copy()
    env.update({
        'HF_HUB_OFFLINE': '1',
        'HF_EVALUATE_OFFLINE': '1',
        'HF_HOME': str(tmp_path / 'hf_home'),
        'HF_MODULES_CACHE': str(tmp_path / 'modules'),
        'HF_DATASETS_CACHE': str(tmp_path / 'datasets'),
        'HF_EVALUATE_CACHE': str(tmp_path / 'evaluate'),
    })
    subprocess.run([
        sys.executable, '-c', '''
from opencompass.openicl.icl_evaluator import MccEvaluator

predictions = ['A', 'B', 'A', 'B']
evaluator = MccEvaluator()
assert evaluator.score(predictions, ['A', 'B', 'B', 'A']) == {
    'matthews_correlation': 0.0,
}
assert evaluator.score(predictions, predictions) == {
    'matthews_correlation': 100.0,
}
assert evaluator.score(predictions, ['B', 'A', 'B', 'A']) == {
    'matthews_correlation': -100.0,
}
'''
    ],
                   env=env,
                   check=True)
