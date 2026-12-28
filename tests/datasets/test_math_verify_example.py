"""The standalone math-verify example uses the supported MATH-500 config."""

import json
from pathlib import Path

from mmengine.config import Config

from opencompass.datasets import MATHDataset
from opencompass.evaluator import MATHVerifyEvaluator


def test_math_verify_example_loads_math_500(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    cfg = Config.fromfile(root / 'examples/eval_math_verify.py')
    dataset, = cfg.datasets
    assert dataset.type is MATHDataset
    assert dataset.path == 'opencompass/math'
    assert dataset.file_name == 'test_prm800k_500.json'
    assert dataset.reader_cfg.input_columns == ['problem']
    assert dataset.reader_cfg.output_column == 'solution'
    assert dataset.eval_cfg.evaluator.type is MATHVerifyEvaluator

    # Exercise the real loader without the published dataset or a model.
    monkeypatch.delenv('DATASET_SOURCE', raising=False)
    content = {'sample': {'problem': 'What is 2 + 2?', 'solution': r'\boxed{4}'}}
    (tmp_path / dataset.file_name).write_text(json.dumps(content), encoding='utf-8')
    row = dataset.type.load(str(tmp_path), file_name=dataset.file_name)['test'][0]
    assert row == {'problem': 'What is 2 + 2?', 'solution': '4'}

    prompt_cfg = dataset.infer_cfg.prompt_template
    prompt = prompt_cfg.type(template=prompt_cfg.template).generate_item(row)
    assert any(row['problem'] in item.get('prompt', '') for item in prompt)
