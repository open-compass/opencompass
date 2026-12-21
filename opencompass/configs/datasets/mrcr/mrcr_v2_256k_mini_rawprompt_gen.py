from copy import deepcopy

from mmengine.config import read_base

with read_base():
    from .mrcr_v2_256k_rawprompt_gen import mrcr_256k_datasets

mini_mrcr_256k_datasets = []
for _dataset in mrcr_256k_datasets:
    _dataset = deepcopy(_dataset)
    _dataset['abbr'] = _dataset['abbr'] + '_mini'
    _dataset['reader_cfg']['test_range'] = 100
    mini_mrcr_256k_datasets.append(_dataset)

del _dataset
