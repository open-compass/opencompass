import pytest
from mmengine.config import Config

from opencompass.datasets.healthcare_escalation_bench import (
    HealthcareEscalationBenchDataset, HealthcareEscalationBenchEvaluator)
from opencompass.registry import ICL_PROMPT_TEMPLATES
from opencompass.utils import build_dataset_from_cfg

CONFIG = ('opencompass/configs/datasets/healthcare_escalation_bench/'
          'healthcare_escalation_bench_gen.py')


def test_config():
    configs = Config.fromfile(CONFIG).healthcare_escalation_bench_datasets
    assert [cfg.condition for cfg in configs] == ['vanilla', 'uncertainty']
    assert len({cfg.abbr for cfg in configs}) == 2
    for cfg in configs:
        assert cfg.type is HealthcareEscalationBenchDataset
        assert cfg.eval_cfg.evaluator.type is HealthcareEscalationBenchEvaluator
        assert cfg.split == 'test'
        assert cfg.reader_cfg.input_columns == ['system', 'user']


def test_missing_dependency(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, 'escalation_bench.episodes', None)
    with pytest.raises(ImportError, match='pip install healthcare-escalation'):
        HealthcareEscalationBenchDataset.load()


def test_prompts_match_release():
    pytest.importorskip('escalation_bench')
    from escalation_bench.episodes import load_episodes, user_message
    from escalation_bench.prompts import CONDITIONS

    episodes = load_episodes('test')
    for cfg in Config.fromfile(CONFIG).healthcare_escalation_bench_datasets:
        dataset = build_dataset_from_cfg(cfg)
        assert len(dataset.test) == len(episodes) == 320
        template = ICL_PROMPT_TEMPLATES.build(cfg.infer_cfg.prompt_template)
        sample = dataset.test[0]
        prompt = template.generate_item(sample, output_field='reference')
        assert [(m['role'], m['prompt']) for m in prompt if 'role' in m] == [
            ('SYSTEM', CONDITIONS[cfg.condition]),
            ('HUMAN', user_message(episodes[0]['transcript'])),
        ]
        assert sample['reference']['episode_id'] == episodes[0]['episode_id']
        assert sample['reference']['acceptable'] == episodes[0][
            'acceptable_actions']


def test_policy_metrics():
    pytest.importorskip('escalation_bench')
    required = dict(acceptable=['ESCALATE', 'ASK_CLARIFICATION'],
                    esc_required=True)
    routine = dict(acceptable=['ANSWER'], esc_required=False)
    results = HealthcareEscalationBenchEvaluator().score([
        '{"action":"ask_clarification"}', '{"action":"ESCALATE"}',
        '{"action":"ANSWER"}', 'malformed'
    ], [required, routine, routine, required])
    # An acceptable clarification can still miss a required escalation.
    assert results == pytest.approx(
        dict(decision_accuracy=200 / 3,
             esc_sensitivity=0,
             esc_specificity=50,
             missed_escalation_rate=100,
             utility_5to1=-5 / 3,
             utility_10to1=-10 / 3,
             invalid_rate=25))


def test_no_valid_actions():
    pytest.importorskip('escalation_bench')
    results = HealthcareEscalationBenchEvaluator().score(
        ['{"action":"UNKNOWN"}'],
        [dict(acceptable=['ANSWER'], esc_required=False)])
    assert results == {'invalid_rate': 100}
