"""Parallel Generation Inferencer."""
import inspect
import json
import os
import os.path as osp
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from opencompass.models.base import BaseModel
from opencompass.registry import ICL_INFERENCERS
from opencompass.utils import batched
from opencompass.utils.raw_store import append_raw_record, raw_path_for

from ..icl_prompt_template import PromptTemplate
from ..icl_retriever import BaseRetriever
from ..utils.logging import get_logger
from .icl_base_inferencer import GenInferencerOutputHandler
from .icl_gen_inferencer import GenInferencer

from opencompass.utils.prediction import (  # isort: skip
    GenerationError, GenerationResult, build_error_dict,
    build_record_from_generation_result, compute_prompt_hash,
    compute_sample_uid, compute_stats, is_error_record,
    legacy_text_from_prediction, raw_record_from_result)

logger = get_logger(__name__)


@ICL_INFERENCERS.register_module()
class ParallelGenInferencer(GenInferencer):
    """Parallel generation inferencer with thread pool over samples."""

    def __init__(
            self,
            model,
            max_out_len: int,
            stopping_criteria: List[str] = [],
            max_seq_len: Optional[int] = None,
            min_out_len: Optional[int] = None,
            gen_field_replace_token: Optional[str] = '',
            output_json_filepath: Optional[str] = './icl_inference_output',
            output_json_filename: Optional[str] = 'predictions',
            save_every: Optional[int] = 1,
            max_infer_workers: Optional[int] = None,
            **kwargs) -> None:
        super().__init__(
            model=model,
            max_out_len=max_out_len,
            stopping_criteria=stopping_criteria,
            max_seq_len=max_seq_len,
            min_out_len=min_out_len,
            batch_size=1,
            gen_field_replace_token=gen_field_replace_token,
            output_json_filepath=output_json_filepath,
            output_json_filename=output_json_filename,
            save_every=save_every,
            **kwargs,
        )
        self.max_infer_workers = max_infer_workers
        self.progress_tracker = None
        self.last_stats = None
        self.last_expected_total = None

    def _resolve_max_workers(self) -> int:
        if self.max_infer_workers is not None:
            return self.max_infer_workers
        max_workers = getattr(self.model, 'max_workers', None)
        if max_workers is not None:
            return max_workers
        cpu_count = os.cpu_count() or 1
        return min(32, cpu_count + 4)

    def _progress_update(self, count: int = 1) -> None:
        if self.progress_tracker is not None:
            self.progress_tracker.incr(count)

    def _record_last_stats(self, output_handler, total_samples: int):
        records = list(output_handler.results_dict.values())
        stats = compute_stats(records, wall_time_s=output_handler.wall_time_s)
        if output_handler.duplicate_uid_count:
            stats['duplicate_uid_count'] = output_handler.duplicate_uid_count
        self.last_stats = stats
        self.last_expected_total = total_samples
        return stats

    def inference(self,
                  retriever: BaseRetriever,
                  ice_template: Optional[PromptTemplate] = None,
                  prompt_template: Optional[PromptTemplate] = None,
                  output_json_filepath: Optional[str] = None,
                  output_json_filename: Optional[str] = None) -> List:
        output_handler = GenInferencerOutputHandler()
        output_handler.meta_context = self.meta_context
        output_handler.created_at = datetime.now().astimezone().isoformat(
            timespec='seconds')

        if output_json_filepath is None:
            output_json_filepath = self.output_json_filepath
        if output_json_filename is None:
            output_json_filename = self.output_json_filename

        ice_idx_list = retriever.retrieve()

        prompt_list = self.get_generation_prompt_list_from_retriever_indices(
            ice_idx_list,
            retriever,
            self.gen_field_replace_token,
            max_seq_len=self.max_seq_len,
            ice_template=ice_template,
            prompt_template=prompt_template)

        ds_reader = retriever.dataset_reader
        gold_ans = None
        if ds_reader.output_column:
            gold_ans = ds_reader.dataset['test'][ds_reader.output_column]

        total_samples = len(prompt_list)
        self.last_stats = None
        self.last_expected_total = total_samples
        if self.progress_tracker is not None:
            self.progress_tracker.set_total(total_samples)

        todo = list(range(total_samples))
        tmp_jsonl_filename = Path('tmp_' + output_json_filename).with_suffix(
            '.jsonl').name
        tmp_jsonl_filepath = Path(output_json_filepath) / tmp_jsonl_filename
        tmp_result_dict = output_handler.restore_from_jsonl(
            output_json_filepath, tmp_jsonl_filename)
        restored_errors = sum(1 for record in tmp_result_dict.values()
                              if is_error_record(record))
        todo = [i for i in todo if str(i) not in tmp_result_dict.keys()]
        if self.progress_tracker is not None:
            self.progress_tracker.set_completed(total_samples - len(todo))

        entries = [prompt_list[i] for i in todo]
        if gold_ans is not None:
            golds = [gold_ans[i] for i in todo]
        else:
            golds = [None for _ in range(len(entries))]

        logger.info('Starting parallel inference process...')

        extra_gen_kwargs = {}
        sig = inspect.signature(self.model.generate)
        if 'stopping_criteria' in sig.parameters:
            extra_gen_kwargs['stopping_criteria'] = self.stopping_criteria
        if 'min_out_len' in sig.parameters:
            extra_gen_kwargs['min_out_len'] = self.min_out_len

        num_return_sequences = getattr(self.model, 'generation_kwargs',
                                       {}).get('num_return_sequences', 1)

        raw_path = None
        if self.raw_store != 'off' and self.is_main_process:
            raw_path = raw_path_for(
                osp.join(output_json_filepath, output_json_filename))

        dataset_abbr = self._sample_uid_prefix(output_json_filename)
        input_columns = getattr(ds_reader, 'input_columns', None)
        output_column = getattr(ds_reader, 'output_column', None)
        dataset_test = None
        try:
            dataset_test = ds_reader.dataset['test']
        except Exception:
            dataset_test = None

        def _sample_meta(idx):
            sample_uid = None
            try:
                row = dataset_test[idx] if dataset_test is not None else None
                sample_uid = compute_sample_uid(dataset_abbr, row,
                                                input_columns, output_column)
            except Exception:
                sample_uid = None
            return sample_uid

        def _infer_one(entry, gold, idx):
            t0 = time.perf_counter()
            try:
                parsed_entry = self.model.parse_template(entry, mode='gen')
                if self.multiround:
                    prediction = self._fill_single_chat_turns(
                        entry, extra_gen_kwargs)
                    result = GenerationResult(content='',
                                              legacy_value=prediction)
                elif num_return_sequences == 1 and isinstance(
                        self.model, BaseModel) and hasattr(
                            self.model, 'generate_results_from_template'):
                    results = self.model.generate_results_from_template(
                        [entry],
                        max_out_len=self.max_out_len,
                        **extra_gen_kwargs)
                    result = results[0]
                else:
                    generated = self.model.generate_from_template(
                        [entry],
                        max_out_len=self.max_out_len,
                        **extra_gen_kwargs)
                    if num_return_sequences == 1:
                        prediction = generated[0]
                    else:
                        prediction = list(
                            batched(generated, num_return_sequences))[0]
                    result = BaseModel._wrap_generate_output(
                        prediction, getattr(self.model, 'think_tag',
                                            '</think>'))
            except GenerationError as e:
                result = GenerationResult(error=e.to_dict())
            except Exception as e:
                logger.error('\n'.join(
                    traceback.format_exc().splitlines()[:20]))
                result = GenerationResult(
                    error=build_error_dict(e, error_type='unknown'))
            wall_ms = (time.perf_counter() - t0) * 1000
            return {
                'idx': idx,
                'result': result,
                'origin_prompt':
                parsed_entry if 'parsed_entry' in locals() else None,
                'prompt_template': entry,
                'gold': gold,
                'wall_ms': wall_ms,
                'sample_uid': _sample_meta(idx),
            }

        def _save_payload(payload):
            result = payload['result']
            idx = payload['idx']
            raw_ref = None
            if raw_path is not None and self.is_main_process:
                try:
                    raw_record = raw_record_from_result(
                        result, idx, sample_uid=payload.get('sample_uid'))
                    raw_ref = append_raw_record(raw_path, raw_record)
                except Exception as e:  # pragma: no cover
                    logger.warning(
                        f'Failed to write raw record for idx {idx}: {e}')
            record = build_record_from_generation_result(
                result,
                idx,
                origin_prompt=payload.get('origin_prompt'),
                gold=payload.get('gold'),
                model=self.model,
                prompt_template=payload.get('prompt_template'),
                pricing=self.pricing,
                dataset_abbr=dataset_abbr,
                dump_details=self.dump_pred_details,
                raw_ref=raw_ref,
                wall_ms=payload.get('wall_ms'),
                sample_uid=payload.get('sample_uid'),
                prompt_hash=compute_prompt_hash(payload.get('prompt_template'))
                if payload.get('prompt_template') is not None else None,
            )
            output_handler.save_record(record)

        start_time_stamp = time.time()
        num_sample = 0
        max_workers = self._resolve_max_workers()
        total_errors = restored_errors
        error_rate_exceeded = False
        completed = total_samples - len(todo)

        def _max_error_rate_exceeded() -> bool:
            if self.max_error_rate is None or not total_samples:
                return False
            return (total_errors / total_samples) > self.max_error_rate

        error_rate_exceeded = _max_error_rate_exceeded()

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            future_meta = {}
            if not error_rate_exceeded:
                for idx, entry, gold in zip(todo, entries, golds):
                    future = executor.submit(_infer_one, entry, gold, idx)
                    futures.append(future)
                    future_meta[future] = {
                        'idx': idx,
                        'entry': entry,
                        'gold': gold,
                        't0': time.perf_counter(),
                    }

            for future in as_completed(futures):
                meta = future_meta.pop(future)
                try:
                    payload = future.result()
                except Exception as e:
                    # _infer_one normally catches all inference errors and
                    # returns an error result. Keep the same record shape if
                    # an unexpected exception escapes the worker.
                    logger.error('\n'.join(
                        traceback.format_exc().splitlines()[:20]))
                    payload = {
                        'idx':
                        meta['idx'],
                        'result':
                        GenerationResult(
                            error=build_error_dict(e, error_type='unknown')),
                        'origin_prompt':
                        meta['entry'],
                        'prompt_template':
                        meta['entry'],
                        'gold':
                        meta['gold'],
                        'wall_ms': (time.perf_counter() - meta['t0']) * 1000,
                        'sample_uid':
                        _sample_meta(meta['idx']),
                    }

                result = payload['result']
                if result.error is not None:
                    if self.on_infer_error == 'raise':
                        raise GenerationError.from_error_dict(result.error)
                    total_errors += 1

                _save_payload(payload)
                completed += 1
                self._progress_update(1)
                num_sample += 1

                if (self.save_every is not None
                        and completed % self.save_every == 0
                        and self.is_main_process):
                    output_handler.write_to_jsonl(output_json_filepath,
                                                  tmp_jsonl_filename)

                if _max_error_rate_exceeded():
                    logger.error(
                        f'Error rate {total_errors}/{total_samples} '
                        f'exceeds max_error_rate={self.max_error_rate}, '
                        'aborting dataset inference.')
                    error_rate_exceeded = True
                    for f in futures:
                        f.cancel()
                    break

        end_time_stamp = time.time()
        output_handler.wall_time_s = end_time_stamp - start_time_stamp

        # Detect duplicate sample_uid (append #k suffix)
        seen_uids = {}
        for record in output_handler.results_dict.values():
            uid = record.get('sample_uid') if isinstance(record,
                                                         dict) else None
            if not uid:
                continue
            if uid in seen_uids:
                seen_uids[uid] += 1
                record['sample_uid'] = f'{uid}#{seen_uids[uid]}'
                output_handler.duplicate_uid_count += 1
            else:
                seen_uids[uid] = 0

        if error_rate_exceeded:
            # Aborted: keep the successful records in the tmp jsonl for the
            # next run; do not publish a partial final prediction file.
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

        self._record_last_stats(output_handler, total_samples)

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

        think_tag = getattr(self.model, 'think_tag', '</think>')
        return [
            legacy_text_from_prediction(sample['prediction'], think_tag)
            for sample in output_handler.results_dict.values()
        ]
