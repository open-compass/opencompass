from copy import deepcopy

from mmengine.config import read_base

with read_base():
    from .molculariq_rawprompt_gen import moleculariq_datasets

mini_moleculariq_datasets = []
for _dataset in moleculariq_datasets:
    _dataset = deepcopy(_dataset)
    _dataset['abbr'] = _dataset['abbr'] + '_mini'
    _dataset['reader_cfg']['test_range'] = 300
    mini_moleculariq_datasets.append(_dataset)

del _dataset
