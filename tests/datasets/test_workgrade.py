import hashlib
import json
from unittest.mock import patch

import pytest
from mmengine.config import Config

from opencompass.datasets import workgrade
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate

KEY = {'part': ['B', 4, 'local'], 'bill': ['B', 725, 'email']}
REFERENCE = json.dumps(KEY)


def score(text):
    return workgrade.WorkgradeEvaluator().score([text], [REFERENCE])


@pytest.mark.parametrize('text, expected', [
    (REFERENCE, 100),
    ('```json\n' + REFERENCE + '\n```', 100),
    ('{"part":["B",3,"local"],"bill":["B",725,"email"]}', 50),
    ('{"part":["B",4,"local"]}', 50),
    ('{"part":["W",4,"local"],"bill":["B",725,"call"]}', 0),
    (REFERENCE[:-1] + ',"other":null}', 0),
    (REFERENCE[:-1] + ',"part":["B",4,"local"]}', 0),
    ('{"part":["B",4,"local"],"bill":NaN}', 0),
    ('invalid', 0),
    ('[]', 0),
    ('', 0),
])
def test_order_accuracy(text, expected):
    result = score(text)
    assert result['work_order_accuracy'] == expected
    assert sum(result['details'][0]['by_job'].values()) == expected / 50


def test_null_and_boolean_quantities():
    ref = '{"a":["none",null,"ask"],"b":["B",1,"local"]}'
    pred = '{"a":["none",null,"ask"],"b":["B",true,"local"]}'
    result = workgrade.WorkgradeEvaluator().score([pred], [ref])
    assert result['details'][0]['by_job'] == {'a': True, 'b': False}


def test_missing_response():
    with pytest.raises(ValueError):
        score(None)
    with pytest.raises(ValueError):
        workgrade.WorkgradeEvaluator().score([REFERENCE], [])


def test_config_and_input_isolation(tmp_path, monkeypatch):
    cfg = Config.fromfile(
        'opencompass/configs/datasets/workgrade/workgrade_rawprompt_gen.py')
    ds = cfg.workgrade_datasets[0]
    assert ds.reader_cfg.input_columns == ['prompt']
    assert ds.reader_cfg.output_column == 'expected_json'
    assert ds.path == workgrade.DATASET_ID
    messages = ds.infer_cfg.prompt_template.messages
    template = RawPromptTemplate(messages=messages)
    row = dict(condition='history',
               prompt='Order {parts}.\nNext line.',
               expected_json=REFERENCE)
    path = tmp_path / 'prompts.jsonl'
    path.write_text(json.dumps(row) + '\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(workgrade, 'DIGEST', digest)
    monkeypatch.setenv('COMPASS_DATA_CACHE', str(tmp_path))
    with patch.object(workgrade, 'hf_hub_download',
                      return_value=str(path)) as download:
        online = workgrade.WorkgradeDataset.load(ds.path)
        download.assert_called_once_with(repo_type='dataset',
                                         repo_id=ds.path,
                                         filename='data/prompts.jsonl',
                                         revision=workgrade.REVISION)
        local = workgrade.WorkgradeDataset.load(str(path))
        cache = tmp_path / 'data' / 'workgrade' / 'prompts.jsonl'
        cache.parent.mkdir(parents=True)
        cache.write_bytes(path.read_bytes())
        cached = workgrade.WorkgradeDataset.load(ds.path)
        assert download.call_count == 1
    assert online[0] == local[0] == cached[0] == row
    assert template.generate_item(
        online[0]) == [dict(role='user', content=row['prompt'])]
    path.write_text('changed\n')
    with pytest.raises(ValueError, match='digest'):
        workgrade.WorkgradeDataset.load(path)
