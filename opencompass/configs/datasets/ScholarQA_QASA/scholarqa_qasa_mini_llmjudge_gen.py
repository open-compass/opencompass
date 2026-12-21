from copy import deepcopy

from mmengine.config import read_base

with read_base():
    from .scholarqa_qasa_llmjudge_gen import scholarqa_qasa_datasets

mini_scholarqa_qasa_datasets = []
for _dataset in scholarqa_qasa_datasets:
    _dataset = deepcopy(_dataset)
    _dataset['abbr'] = _dataset['abbr'] + '_mini'
    _dataset['reader_cfg']['test_range'] = 300
    mini_scholarqa_qasa_datasets.append(_dataset)

del _dataset
