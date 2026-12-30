"""Direct Generation Inferencer."""
import inspect
import json
import os
import os.path as osp
import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm

from opencompass.models.base import BaseModel
from opencompass.registry import ICL_INFERENCERS
from opencompass.utils import batched
from opencompass.utils.raw_store import append_raw_record, raw_path_for

from ..icl_prompt_template import PromptTemplate
from ..icl_retriever import BaseRetriever
from ..utils.logging import get_logger
from .icl_base_inferencer import BaseInferencer, GenInferencerOutputHandler

from opencompass.utils.prediction import (  # isort: skip
    GenerationError, build_record_from_generation_result, compute_prompt_hash,
    compute_sample_uid, compute_stats, is_error_record, raw_record_from_result)

logger = get_logger(__name__)


@ICL_INFERENCERS.register_module()
class GenInferencer(BaseInferencer):
    """Generation Inferencer class to directly evaluate by generation.

    Attributes:
        model (:obj:`BaseModelWrapper`, optional): The module to inference.
        max_seq_len (:obj:`int`, optional): Maximum number of tokenized words
            allowed by the LM.
        min_out_len (:obj:`int`, optional): Minimum number of generated tokens
            by the LM
        batch_size (:obj:`int`, optional): Batch size for the
            :obj:`DataLoader`.
        output_json_filepath (:obj:`str`, optional): File path for output
            `JSON` file.
        output_json_filename (:obj:`str`, optional): File name for output
            `JSON` file.
        gen_field_replace_token (:obj:`str`, optional): Used to replace the
            generation field token when generating prompts.
        save_every (:obj:`int`, optional): Save intermediate results every
            `save_every` iters. Defaults to 1.
        generation_kwargs (:obj:`Dict`, optional): Parameters for the
            :obj:`model.generate()` method.
    """

    def __init__(
            self,
            model: BaseModel,
            max_out_len: int,
            stopping_criteria: List[str] = [],
            max_seq_len: Optional[int] = None,
            min_out_len: Optional[int] = None,
            batch_size: Optional[int] = 1,
            gen_field_replace_token: Optional[str] = '',
            output_json_filepath: Optional[str] = './icl_inference_output',
            output_json_filename: Optional[str] = 'predictions',
            save_every: Optional[int] = 1,
            multiround: bool = False,
            **kwargs) -> None:
        super().__init__(
            model=model,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            output_json_filename=output_json_filename,
            output_json_filepath=output_json_filepath,
            **kwargs,
        )

        self.gen_field_replace_token = gen_field_replace_token
        self.max_out_len = max_out_len
        self.min_out_len = min_out_len
        self.stopping_criteria = stopping_criteria
        self.multiround = multiround
        self.dump_timer = kwargs.get('dump_timer', False)
        self.dump_only_message_path = kwargs.get('dump_only_message_path',
                                                 None)
        # v2 prediction options
        self.dump_pred_details = kwargs.get('dump_pred_details', True)
        self.raw_store = kwargs.get('raw_store', 'on')
        self.on_infer_error = kwargs.get('on_infer_error', 'record')
        max_error_rate = kwargs.get('max_error_rate', 1.0)
        self.max_error_rate = (1.0
                               if max_error_rate is None else max_error_rate)
        self.meta_context: Optional[Dict[str, Any]] = None
        self.pricing: Optional[Dict[str, Any]] = None
        self.last_stats = None
        self.last_expected_total = None

        if self.model.is_api and save_every is None:
            save_every = 1
        self.save_every = save_every

    def _record_last_stats(self, output_handler, total_samples: int):
        records = list(output_handler.results_dict.values())
        stats = compute_stats(records, wall_time_s=output_handler.wall_time_s)
        if output_handler.duplicate_uid_count:
            stats['duplicate_uid_count'] = output_handler.duplicate_uid_count
        self.last_stats = stats
        self.last_expected_total = total_samples
        return stats

    def _sample_uid_prefix(self, output_json_filename: str = '') -> str:
        dataset_abbr = None
        if self.meta_context:
            dataset_abbr = (self.meta_context.get('dataset') or {}).get('abbr')
            partition = ((self.meta_context.get('task') or {}).get('partition')
                         or {})
            if dataset_abbr and partition.get('partition_total') is None:
                dataset_abbr = re.sub(r'_\d+$', '', dataset_abbr)
        if not dataset_abbr:
            dataset_abbr = re.sub(r'\.json$', '', output_json_filename)
        return dataset_abbr or ''

    def _build_v2_record(self,
                         result,
                         idx: int,
                         origin_prompt,
                         gold,
                         prompt_template=None,
                         dataset_row=None,
                         input_columns=None,
                         output_column=None,
                         raw_path: Optional[str] = None,
                         wall_ms: Optional[float] = None,
                         queue_ms: Optional[float] = None,
                         output_json_filename: str = ''):
        dataset_abbr = self._sample_uid_prefix(output_json_filename)
        sample_uid = None
        try:
            sample_uid = compute_sample_uid(dataset_abbr, dataset_row,
                                            input_columns, output_column)
        except Exception:
            sample_uid = None
        prompt_hash = compute_prompt_hash(
            prompt_template if prompt_template is not None else origin_prompt)
        raw_ref = None
        if raw_path is not None and self.is_main_process:
            try:
                raw_record = raw_record_from_result(result,
                                                    idx,
                                                    sample_uid=sample_uid)
                raw_ref = append_raw_record(raw_path, raw_record)
            except Exception as e:  # pragma: no cover
                logger.warning(
                    f'Failed to write raw record for idx {idx}: {e}')
        return build_record_from_generation_result(
            result,
            idx,
            origin_prompt=origin_prompt,
            gold=gold,
            model=self.model,
            prompt_template=prompt_template,
            pricing=self.pricing,
            dataset_abbr=dataset_abbr,
            dump_details=self.dump_pred_details,
            raw_ref=raw_ref,
            wall_ms=wall_ms,
            queue_ms=queue_ms,
            sample_uid=sample_uid,
            prompt_hash=prompt_hash,
        )

    def inference(self,
                  retriever: BaseRetriever,
                  ice_template: Optional[PromptTemplate] = None,
                  prompt_template: Optional[PromptTemplate] = None,
                  output_json_filepath: Optional[str] = None,
                  output_json_filename: Optional[str] = None) -> List:
        # 1. Preparation for output logs
        output_handler = GenInferencerOutputHandler()
        output_handler.meta_context = self.meta_context
        output_handler.created_at = datetime.now().astimezone().isoformat(
            timespec='seconds')

        if output_json_filepath is None:
            output_json_filepath = self.output_json_filepath
        if output_json_filename is None:
            output_json_filename = self.output_json_filename

        # 2. Get results of retrieval process
        ice_idx_list = retriever.retrieve()

        # 3. Generate prompts for testing input
        prompt_list = self.get_generation_prompt_list_from_retriever_indices(
            ice_idx_list,
            retriever,
            self.gen_field_replace_token,
            max_seq_len=self.max_seq_len,
            ice_template=ice_template,
            prompt_template=prompt_template)

        # 3.1 Fetch and zip prompt & gold answer if output column exists
        ds_reader = retriever.dataset_reader
        if ds_reader.output_column:
            gold_ans = ds_reader.dataset['test'][ds_reader.output_column]
            prompt_list = list(zip(prompt_list, gold_ans))

        # Create tmp json file for saving intermediate results and future
        # resuming
        total_samples = len(prompt_list)
        self.last_stats = None
        self.last_expected_total = total_samples
        tmp_jsonl_filename = Path('tmp_' + output_json_filename).with_suffix(
            '.jsonl').name
        tmp_jsonl_filepath = Path(output_json_filepath) / tmp_jsonl_filename
        tmp_result_dict = output_handler.restore_from_jsonl(
            output_json_filepath, tmp_jsonl_filename)
        restored_errors = sum(1 for record in tmp_result_dict.values()
                              if is_error_record(record))
        todo = [
            i for i in range(total_samples) if str(i) not in tmp_result_dict
        ]
        todo_prompt_list = [prompt_list[i] for i in todo]

        # 4. Wrap prompts with Dataloader
        logger.info('Starting build dataloader')
        dataloader = self.get_dataloader(todo_prompt_list, self.batch_size)

        # 5. Inference for prompts in each batch
        logger.info('Starting inference process...')

        start_time_stamp = time.time()
        num_sample = 0
        processed = 0
        total_errors = restored_errors
        error_rate_exceeded = False
        todo_pos = 0
        first_dump = True
        raw_path = None
        if (self.raw_store != 'off' and not self.dump_only_message_path
                and self.is_main_process):
            view_path = osp.join(output_json_filepath, output_json_filename)
            raw_path = raw_path_for(view_path)

        def _max_error_rate_exceeded() -> bool:
            if self.max_error_rate is None or not total_samples:
                return False
            return (total_errors / total_samples) > self.max_error_rate

        error_rate_exceeded = _max_error_rate_exceeded()

        for datum in tqdm(dataloader, disable=not self.is_main_process):
            if error_rate_exceeded:
                break
            batch_indices = todo[todo_pos:todo_pos + len(datum)]
            todo_pos += len(datum)
            if ds_reader.output_column:
                entry, golds = list(zip(*datum))
            else:
                entry = datum
                golds = [None for _ in range(len(entry))]
            # 5-1. Inference with local model
            extra_gen_kwargs = {}
            sig = inspect.signature(self.model.generate)
            if 'stopping_criteria' in sig.parameters:
                extra_gen_kwargs['stopping_criteria'] = self.stopping_criteria
            if 'min_out_len' in sig.parameters:
                extra_gen_kwargs['min_out_len'] = self.min_out_len
            num_return_sequences = getattr(self.model, 'generation_kwargs',
                                           {}).get('num_return_sequences', 1)
            gen_results = None
            generated = None
            with torch.no_grad():
                parsed_entries = self.model.parse_template(entry, mode='gen')
                if self.dump_only_message_path:
                    save_path = os.path.basename(
                        output_json_filepath.rstrip('/'))
                    os.makedirs(os.path.join(self.dump_only_message_path,
                                             save_path),
                                exist_ok=True)
                    save_name = re.sub(r'_(\d+)?(?=\.\w+$)',
                                       '', output_json_filename).rsplit(
                                           '.', 1)[0] + '.jsonl'
                    with open(os.path.join(self.dump_only_message_path,
                                           save_path, save_name),
                              'w' if first_dump else 'a',
                              encoding='utf-8') as f:
                        for i in range(len(parsed_entries)):
                            f.write(
                                json.dumps(
                                    {
                                        'message': parsed_entries[i],
                                        'gold': golds[i]
                                    },
                                    ensure_ascii=False) + '\n')
                    first_dump = False
                    logger.info('Save message successfully')
                    continue
                if self.multiround:
                    generated = self._generate_multiround(
                        entry, extra_gen_kwargs)
                elif num_return_sequences == 1 and isinstance(
                        self.model, BaseModel) and hasattr(
                            self.model, 'generate_results_from_template'):
                    gen_results = self.model.generate_results_from_template(
                        entry,
                        max_out_len=self.max_out_len,
                        **extra_gen_kwargs)
                else:
                    results = self.model.generate_from_template(
                        entry,
                        max_out_len=self.max_out_len,
                        **extra_gen_kwargs)
                    generated = results

            # 5-3. Save current output
            if gen_results is not None:
                for batch_idx, (prompt, result, gold) in enumerate(
                        zip(parsed_entries, gen_results, golds)):
                    record_idx = batch_indices[batch_idx]
                    if result.error is not None:
                        if self.on_infer_error == 'raise':
                            raise GenerationError.from_error_dict(result.error)
                        total_errors += 1
                    dataset_row = None
                    try:
                        dataset_row = ds_reader.dataset['test'][record_idx]
                    except Exception:
                        dataset_row = None
                    record = self._build_v2_record(
                        result,
                        record_idx,
                        prompt,
                        gold,
                        prompt_template=entry[batch_idx],
                        dataset_row=dataset_row,
                        input_columns=getattr(ds_reader, 'input_columns',
                                              None),
                        output_column=getattr(ds_reader, 'output_column',
                                              None),
                        raw_path=raw_path,
                        output_json_filename=output_json_filename,
                    )
                    output_handler.save_record(record)
                    processed += 1
                    if _max_error_rate_exceeded():
                        error_rate_exceeded = True
                        break
            else:
                for batch_idx, (prompt, prediction, gold) in enumerate(
                        zip(parsed_entries,
                            batched(generated, num_return_sequences), golds)):
                    record_idx = batch_indices[batch_idx]
                    if num_return_sequences == 1:
                        prediction = prediction[0]

                    sample_uid = None
                    prompt_hash = None
                    try:
                        dataset_row = ds_reader.dataset['test'][record_idx]
                        sample_uid = compute_sample_uid(
                            self._sample_uid_prefix(output_json_filename),
                            dataset_row,
                            getattr(ds_reader, 'input_columns', None),
                            getattr(ds_reader, 'output_column', None))
                    except Exception:
                        pass
                    try:
                        prompt_hash = compute_prompt_hash(entry[batch_idx])
                    except Exception:
                        pass

                    output_handler.save_results(prompt,
                                                prediction,
                                                record_idx,
                                                gold=gold,
                                                sample_uid=sample_uid,
                                                prompt_hash=prompt_hash)
                    processed += 1

            if error_rate_exceeded:
                break

            # 5-4. Save intermediate results
            if (self.save_every is not None
                    and processed % self.save_every == 0
                    and self.is_main_process):
                output_handler.write_to_jsonl(output_json_filepath,
                                              tmp_jsonl_filename)
            num_sample += len(datum)

        end_time_stamp = time.time()
        output_handler.wall_time_s = end_time_stamp - start_time_stamp

        if error_rate_exceeded:
            self._record_last_stats(output_handler, total_samples)
            if self.is_main_process:
                os.makedirs(output_json_filepath, exist_ok=True)
                output_handler.write_to_jsonl(output_json_filepath,
                                              tmp_jsonl_filename)
            error_rate = total_errors / total_samples
            raise RuntimeError(
                f'Inference aborted for {output_json_filename}: '
                f'total_errors={total_errors}, total_samples={total_samples}, '
                f'error_rate={error_rate:.4f}, '
                f'max_error_rate={self.max_error_rate}')

        if self.dump_only_message_path:
            return []

        self._record_last_stats(output_handler, total_samples)

        # 6. Output
        if self.is_main_process:
            os.makedirs(output_json_filepath, exist_ok=True)
            output_handler.write_to_json(output_json_filepath,
                                         output_json_filename)
            if osp.exists(tmp_jsonl_filepath):
                os.remove(tmp_jsonl_filepath)

        if self.dump_timer and self.is_main_process:
            timer_filepath = os.path.join(output_json_filepath, 'timer',
                                          'time.jsonl')
            os.makedirs(os.path.dirname(timer_filepath), exist_ok=True)
            time_dict = {
                'dataset_name': output_json_filename.removesuffix('.json'),
                'time': end_time_stamp - start_time_stamp,
                'num_sample': num_sample
            }
            with open(timer_filepath, 'a') as f:
                f.write(json.dumps(time_dict) + '\n')

        return [
            sample['prediction']
            for sample in output_handler.results_dict.values()
        ]

    def _compute_multiround_input_lengths(self, chat: List) -> List[int]:
        """Compute cumulative input token length at each generation turn.

        Expects ``chat`` to be the filled multi-round conversation where
        assistant slots already contain the generated responses. Returns a
        list of cumulative token counts, one per generation turn, i.e. the
        input length the model actually sees when generating each turn.
        """
        input_lengths = []
        cumulative = 0
        for msg in chat:
            if isinstance(msg, dict):
                role = msg.get('role', '')
                content = msg.get('content', msg.get('prompt', ''))
            else:
                role, content = '', msg
            if not isinstance(content, str):
                content = str(content)
            if role == 'assistant':
                input_lengths.append(cumulative)
            cumulative += self.model.get_token_len(content)
        return input_lengths

    @staticmethod
    def _prediction_from_turn_result(result) -> Dict[str, str]:
        """Extract ``content`` / ``reasoning`` for one multi-round turn."""
        return {
            'content': result.content or '',
            'reasoning': result.reasoning or '',
        }

    def _generate_turn_result(self, history: List, extra_gen_kwargs: dict):
        """Generate one multi-round turn via the single-turn result path.

        This keeps reasoning / content splitting identical to single-turn
        generation for both model-specific ``generate_results`` implementations
        and the generic ``generate`` wrapper.
        """
        if isinstance(self.model, BaseModel) and hasattr(
                self.model, 'generate_results_from_template'):
            result = self.model.generate_results_from_template(
                [history],
                max_out_len=self.max_out_len,
                **extra_gen_kwargs,
            )[0]
        else:
            output = self.model.generate_from_template(
                [history],
                max_out_len=self.max_out_len,
                **extra_gen_kwargs,
            )[0]
            result = BaseModel._wrap_generate_output(
                output, getattr(self.model, 'think_tag', '</think>'))
        if getattr(result, 'error', None) is not None:
            raise GenerationError.from_error_dict(result.error)
        return result

    def _multiround_predictions(self, chat: List, turn_results: Dict[int,
                                                                     Any]):
        """Build per-turn v2 prediction entries for a chat."""
        think_tag = getattr(self.model, 'think_tag', '</think>')
        predictions = []
        for i, msg in enumerate(chat):
            if not isinstance(msg, dict) or msg.get('role') != 'assistant':
                continue
            result = turn_results.get(i)
            if result is None:
                # Pre-existing assistant turns keep their text, split the same
                # way as a single-turn generation result.
                result = BaseModel._wrap_generate_output(
                    msg.get('content', ''), think_tag)
            predictions.append(self._prediction_from_turn_result(result))
        return predictions

    def _generate_multiround(self, entry: List,
                             extra_gen_kwargs: dict) -> List[List[Dict]]:
        """Multi-turn generation with dynamic turn-level scheduling.

        All chats advance through their turns independently. A shared
        ThreadPoolExecutor (max_workers from model) ensures concurrency
        matches non-multiround mode. No turn-level synchronization barrier.
        """
        max_workers = self.batch_size

        chat_gen_indices = []
        for chat in entry:
            gen_indices = [
                i for i, msg in enumerate(chat)
                if isinstance(msg, dict) and msg.get('role') == 'assistant'
                and not msg.get('content', '')
            ]
            chat_gen_indices.append(gen_indices)

        think_tag = getattr(self.model, 'think_tag', '</think>')
        turn_results: List[Dict[int, Any]] = [{} for _ in entry]

        def _gen_turn(chat_idx, step):
            msg_idx = chat_gen_indices[chat_idx][step]
            history = entry[chat_idx][:msg_idx]
            result = self._generate_turn_result(history, extra_gen_kwargs)
            entry[chat_idx][msg_idx]['content'] = result.to_legacy_text(
                think_tag)
            turn_results[chat_idx][msg_idx] = result

        next_step = [0] * len(entry)
        in_flight = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for chat_idx in range(len(entry)):
                if chat_gen_indices[chat_idx]:
                    in_flight[executor.submit(_gen_turn, chat_idx,
                                              0)] = chat_idx
                    next_step[chat_idx] = 1

            while in_flight:
                done, _ = wait(set(in_flight), return_when=FIRST_COMPLETED)
                for f in done:
                    chat_idx = in_flight.pop(f)
                    f.result()
                    ns = next_step[chat_idx]
                    if ns < len(chat_gen_indices[chat_idx]):
                        in_flight[executor.submit(_gen_turn, chat_idx,
                                                  ns)] = chat_idx
                        next_step[chat_idx] = ns + 1

        return [
            self._multiround_predictions(chat, turn_results[chat_idx])
            for chat_idx, chat in enumerate(entry)
        ]

    def _fill_single_chat_turns(self, chat: List,
                                extra_gen_kwargs: dict) -> List[Dict]:
        """Fill all empty assistant slots in a single chat, sequentially."""
        gen_indices = [
            i for i, msg in enumerate(chat) if isinstance(msg, dict)
            and msg.get('role') == 'assistant' and not msg.get('content', '')
        ]
        think_tag = getattr(self.model, 'think_tag', '</think>')
        turn_results = {}
        for i in gen_indices:
            history = chat[:i]
            result = self._generate_turn_result(history, extra_gen_kwargs)
            chat[i]['content'] = result.to_legacy_text(think_tag)
            turn_results[i] = result
        return self._multiround_predictions(chat, turn_results)

    def get_generation_prompt_list_from_retriever_indices(
            self,
            ice_idx_list: List[List[int]],
            retriever: BaseRetriever,
            gen_field_replace_token: str,
            max_seq_len: Optional[int] = None,
            ice_template: Optional[PromptTemplate] = None,
            prompt_template: Optional[PromptTemplate] = None):
        prompt_list = []
        for idx, ice_idx in enumerate(ice_idx_list):
            ice = retriever.generate_ice(ice_idx, ice_template=ice_template)
            prompt = retriever.generate_prompt_for_generate_task(
                idx,
                ice,
                gen_field_replace_token=gen_field_replace_token,
                ice_template=ice_template,
                prompt_template=prompt_template)
            if max_seq_len is not None:
                prompt_token_num = self.model.get_token_len_from_template(
                    prompt, mode='gen')

                if isinstance(prompt_token_num, list):
                    total_prompt_token_num = sum(prompt_token_num)
                else:
                    total_prompt_token_num = prompt_token_num

                while len(
                        ice_idx) > 0 and total_prompt_token_num > max_seq_len:
                    ice_idx = ice_idx[:-1]
                    ice = retriever.generate_ice(ice_idx,
                                                 ice_template=ice_template)
                    prompt = retriever.generate_prompt_for_generate_task(
                        idx,
                        ice,
                        gen_field_replace_token=gen_field_replace_token,
                        ice_template=ice_template,
                        prompt_template=prompt_template)
                    prompt_token_num = self.model.get_token_len_from_template(
                        prompt, mode='gen')

                    if isinstance(prompt_token_num, list):
                        total_prompt_token_num = sum(prompt_token_num)
                    else:
                        total_prompt_token_num = prompt_token_num

            prompt_list.append(prompt)
        return prompt_list


@ICL_INFERENCERS.register_module()
class GLMChoiceInferencer(GenInferencer):

    def __init__(self, *args, choices=['A', 'B', 'C', 'D'], **kwargs):
        super().__init__(*args, **kwargs)
        self.choices = choices

    def inference(self,
                  retriever: BaseRetriever,
                  ice_template: Optional[PromptTemplate] = None,
                  prompt_template: Optional[PromptTemplate] = None,
                  output_json_filepath: Optional[str] = None,
                  output_json_filename: Optional[str] = None) -> List:
        # 1. Preparation for output logs
        output_handler = GenInferencerOutputHandler()
        output_handler.meta_context = self.meta_context
        output_handler.created_at = datetime.now().astimezone().isoformat(
            timespec='seconds')

        if output_json_filepath is None:
            output_json_filepath = self.output_json_filepath
        if output_json_filename is None:
            output_json_filename = self.output_json_filename

        # 2. Get results of retrieval process
        ice_idx_list = retriever.retrieve()

        # 3. Generate prompts for testing input
        prompt_list = self.get_generation_prompt_list_from_retriever_indices(
            ice_idx_list,
            retriever,
            self.gen_field_replace_token,
            max_seq_len=self.max_seq_len,
            ice_template=ice_template,
            prompt_template=prompt_template)

        # 4. Wrap prompts with Dataloader
        dataloader = self.get_dataloader(prompt_list, self.batch_size)
        index = 0

        # 5. Inference for prompts in each batch
        logger.info('Starting inference process...')
        for entry in tqdm(dataloader, disable=not self.is_main_process):
            # 5-1. Inference with local model
            with torch.no_grad():
                parsed_entries = self.model.parse_template(entry, mode='gen')
                results = self.model.choice(entry, choices=self.choices)
                generated = results

            # 5-3. Save current output
            for prompt, prediction in zip(parsed_entries, generated):
                output_handler.save_results(prompt, prediction, index)
                index = index + 1

        # 6. Output
        if self.is_main_process:
            os.makedirs(output_json_filepath, exist_ok=True)
            output_handler.write_to_json(output_json_filepath,
                                         output_json_filename)
        return [
            sample['prediction']
            for sample in output_handler.results_dict.values()
        ]
