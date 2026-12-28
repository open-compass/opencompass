"""Tests that default dataset configs load the config they point to."""

from pathlib import Path

import pytest
from mmengine.config import Config

CONFIGS = (Path(__file__).resolve().parents[2] / 'opencompass/configs/datasets')


@pytest.mark.parametrize('path, name', [
    ('PMMEval/humanevalxl_gen.py', 'PMMEval_HumanEvalXL_datasets'),
    ('apps/apps_mini_gen.py', 'APPS_mini_datasets'),
    ('korbench/korbench_llm_judge_gen.py', 'korbench_0shot_single_datasets'),
    ('livereasonbench/livereasonbench_gen.py', 'livereasonbench_datasets'),
    ('mp20/mp20_gen.py', 'mp20_datasets'),
])
def test_default_config_loads(path, name):
    cfg = Config.fromfile(str(CONFIGS / path), format_python_code=False)

    assert cfg[name]
