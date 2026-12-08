from copy import deepcopy

from mmengine.config import read_base

with read_base():
    from .rpcbench_open_llmjudge_rawprompt_gen import rpcbench_open_datasets
    from .rpcbench_cv_llmjudge_rawprompt_gen import rpcbench_cv_datasets

SAMPLE_NUMS = dict(open=487, cv=113)

mini_rpcbench_datasets = []
for _dataset in rpcbench_open_datasets + rpcbench_cv_datasets:
    _dataset = deepcopy(_dataset)
    _sample_num = SAMPLE_NUMS[_dataset['subset']]
    _dataset['abbr'] = _dataset['abbr'] + '_mini'
    _dataset['reader_cfg']['test_range'] = _sample_num
    _dataset_cfg = _dataset['eval_cfg']['evaluator']['dataset_cfg']
    _dataset_cfg['reader_cfg'] = deepcopy(_dataset_cfg['reader_cfg'])
    _dataset_cfg['reader_cfg']['test_range'] = _sample_num
    mini_rpcbench_datasets.append(_dataset)

del _dataset, _dataset_cfg, _sample_num
