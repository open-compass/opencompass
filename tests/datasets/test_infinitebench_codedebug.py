"""Tests for the InfiniteBench Code.Debug prompt."""

import json
from pathlib import Path

from mmengine.config import Config

from opencompass.datasets.infinitebench.infinitebench_codedebug import \
    InfiniteBenchcodedebugDataset
from opencompass.openicl.icl_prompt_template import PromptTemplate

CONFIG = (Path(__file__).resolve().parents[2] /
          'opencompass/configs/datasets/infinitebench/infinitebenchcodedebug/'
          'infinitebench_codedebug_gen.py')


def test_codedebug_prompt_shows_the_options(tmp_path):
    options = ['load_cfg', 'save_cfg', 'run_all', 'main_loop']
    row = {
        'context': 'def run_all(): pass',
        'input': '',
        'options': options,
        'answer': ['run_all', options],
    }
    data_file = tmp_path / 'code_debug.jsonl'
    data_file.write_text(json.dumps(row) + '\n', encoding='utf-8')
    entry = InfiniteBenchcodedebugDataset.load(str(data_file))[0]

    cfg = Config.fromfile(str(CONFIG))
    dataset_cfg = cfg['InfiniteBench_codedebug_datasets'][0]
    template = dataset_cfg['infer_cfg']['prompt_template']['template']
    prompt = str(PromptTemplate(template=template).generate_item(entry))

    for letter, option in zip('ABCD', options):
        assert f'{letter}. {option}' in prompt
