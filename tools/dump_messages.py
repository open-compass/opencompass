"""Dump rendered model inputs for the datasets in an OpenCompass config.

The script loads a Python configuration file, constructs each dataset and
retriever, renders the prompt that would be sent to the model, and writes one
JSONL file per model/dataset pair without running any inference.

Output layout::

    <dump_path>/
    └── <model abbr>/
        └── <dataset abbr>.jsonl

Each line is a JSON object ``{"message": ..., "gold": ...}``.
"""

import argparse
import copy
import inspect
import json
import os
import sys

from mmengine.config import Config

from opencompass.openicl.icl_inferencer.icl_gen_inferencer import \
    get_generation_prompt_list_from_retriever_indices
from opencompass.registry import ICL_PROMPT_TEMPLATES, ICL_RETRIEVERS
from opencompass.utils import (build_dataset_from_cfg, build_model_from_cfg,
                               dataset_abbr_from_cfg, model_abbr_from_cfg)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Dump rendered messages for an OpenCompass config')
    parser.add_argument('--config-path',
                        type=str,
                        required=True,
                        help='Path to an OpenCompass Python config file')
    parser.add_argument('--dump-path',
                        type=str,
                        required=True,
                        help='Directory to write dumped JSONL files')
    return parser.parse_args()


def _flatten(items):
    flat = []
    for item in items:
        if isinstance(item, (list, tuple)):
            flat.extend(_flatten(item))
        else:
            flat.append(item)
    return flat


def _collect_models(cfg):
    if 'models' in cfg:
        return _flatten(list(cfg.models))
    return [None]


def _collect_datasets(cfg):
    if 'datasets' in cfg:
        return _flatten(list(cfg.datasets))
    datasets = []
    for key in cfg.keys():
        if key.endswith('_datasets'):
            datasets.extend(_flatten(list(cfg[key])))
    return datasets


def _build_model(model_cfg):
    if model_cfg is None:
        return None
    model_cfg = copy.deepcopy(model_cfg)
    model_type = model_cfg.get('type')
    is_api = getattr(model_type, 'is_api', False)
    if not is_api:
        try:
            params = inspect.signature(model_type).parameters
        except (TypeError, ValueError):
            params = {}
        if 'tokenizer_only' in params:
            model_cfg['tokenizer_only'] = True
    return build_model_from_cfg(model_cfg)


def _parse_model_template(model, prompts):
    if model is None:
        return prompts
    parsed = model.parse_template(prompts, mode='gen')
    if isinstance(parsed, list):
        return parsed
    return [parsed]


def dump_dataset(model, model_cfg, dataset_cfg, model_abbr, dump_path):
    infer_cfg = dataset_cfg.get('infer_cfg')
    if infer_cfg is None:
        print(f'[skip] dataset {dataset_abbr_from_cfg(dataset_cfg)} '
              'has no infer_cfg')
        return

    dataset = build_dataset_from_cfg(dataset_cfg)

    ice_template = None
    if hasattr(infer_cfg, 'ice_template'):
        ice_template = ICL_PROMPT_TEMPLATES.build(infer_cfg['ice_template'])
    prompt_template = None
    if hasattr(infer_cfg, 'prompt_template'):
        prompt_template = ICL_PROMPT_TEMPLATES.build(
            infer_cfg['prompt_template'])

    retriever_cfg = infer_cfg['retriever'].copy()
    retriever_cfg['dataset'] = dataset
    retriever = ICL_RETRIEVERS.build(retriever_cfg)

    ice_idx_list = retriever.retrieve()
    inferencer_cfg = infer_cfg.get('inferencer', {})
    gen_field_replace_token = inferencer_cfg.get('gen_field_replace_token', '')
    max_seq_len = model_cfg.get('max_seq_len') if model_cfg else None
    prompt_list = get_generation_prompt_list_from_retriever_indices(
        model=model,
        ice_idx_list=ice_idx_list,
        retriever=retriever,
        gen_field_replace_token=gen_field_replace_token,
        max_seq_len=max_seq_len,
        ice_template=ice_template,
        prompt_template=prompt_template)

    ds_reader = retriever.dataset_reader
    if ds_reader.output_column:
        gold_ans = ds_reader.dataset['test'][ds_reader.output_column]
        prompt_list = list(zip(prompt_list, gold_ans))
        prompts = [item[0] for item in prompt_list]
        golds = [item[1] for item in prompt_list]
    else:
        prompts = prompt_list
        golds = [None for _ in range(len(prompts))]

    parsed_entries = _parse_model_template(model, prompts)

    dataset_abbr = dataset_abbr_from_cfg(dataset_cfg)
    out_dir = os.path.join(dump_path, model_abbr)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f'{dataset_abbr}.jsonl')
    with open(out_file, 'w', encoding='utf-8') as f:
        for i in range(len(parsed_entries)):
            f.write(
                json.dumps({
                    'message': parsed_entries[i],
                    'gold': golds[i]
                },
                           ensure_ascii=False) + '\n')
    print(f'[done] {out_file} ({len(parsed_entries)} samples)')


def main():
    args = parse_args()
    sys.path.append(os.getcwd())
    cfg = Config.fromfile(args.config_path)

    model_cfgs = _collect_models(cfg)
    dataset_cfgs = _collect_datasets(cfg)
    if not dataset_cfgs:
        raise ValueError('No datasets found in config '
                         f'{args.config_path}')

    for model_cfg in model_cfgs:
        model = _build_model(model_cfg)
        if model_cfg is None:
            model_abbr = 'None'
        else:
            model_abbr = model_abbr_from_cfg(model_cfg)
        for dataset_cfg in dataset_cfgs:
            dump_dataset(model, model_cfg, dataset_cfg, model_abbr,
                         args.dump_path)


if __name__ == '__main__':
    main()
