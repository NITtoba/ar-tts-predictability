#!/usr/bin/env python3
"""Teacher-forcing NLL for Kanade heldout text/local_tokens datasets.

Primary: semantic payload plus end-semantic, nat/token, token weighted.
Start-semantic and EOS are reported separately. Ruby dropout is fixed at zero.
Run from the repository root: python -m evaluation.nll.evaluate --help
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import gzip
import hashlib
import json
from numbers import Integral
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import aggregate, summarize_utterance

N_SEMANTIC = 12800
START_SEMANTIC = '<|start_semantic_token|>'
END_SEMANTIC = '<|end_semantic_token|>'
DEFAULT_AXOLOTL_SRC = Path(__file__).resolve().parents[2] / 'axolotl/src'


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def token_categories(tok) -> dict[int, str]:
    vocabulary = tok.get_vocab()
    try:
        groups = {
            'semantic': [vocabulary[f'<|semantic_{index}|>'] for index in range(N_SEMANTIC)],
            'marker': [vocabulary[START_SEMANTIC]],
            'end_semantic': [vocabulary[END_SEMANTIC]],
            'eos': [tok.eos_token_id],
        }
    except KeyError as exc:
        raise ValueError(f'tokenizer is missing Kanade token {exc.args[0]}') from exc
    ids = [value for group in groups.values() for value in group]
    if None in ids or tok.unk_token_id in ids or len(set(ids)) != len(ids):
        raise ValueError('Kanade semantic, boundary and EOS tokens must be distinct known IDs')
    return {value: category for category, values in groups.items() for value in values}


def build_example(tokenizer, text, local_tokens, analyzer):
    """Match Axolotl semantic-only training, with all ruby spans retained."""
    if not isinstance(text, str) or not text or not len(local_tokens):
        raise ValueError('text and local_tokens must be nonempty')
    for value in local_tokens:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not 0 <= value < N_SEMANTIC:
            raise ValueError('local_tokens must contain integer Kanade IDs in 0..12799')
    parts, cursor = [], 0
    for span in analyzer.analyze(text).spans:
        start, end, reading = getattr(span, 'start', None), getattr(span, 'end', None), getattr(span, 'reading', None)
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < cursor or start < 0 or end > len(text) or end <= start:
            continue
        surface = text[start:end]
        parts.extend((text[cursor:start], f'{reading}[{surface}]' if reading else surface))
        cursor = end
    rendered = ''.join([*parts, text[cursor:]])
    prompt = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': rendered}], tokenize=True, add_generation_prompt=True)
    prompt_ids = list(prompt['input_ids'] if isinstance(prompt, Mapping) else prompt)
    tags = [START_SEMANTIC, *(f'<|semantic_{int(value)}|>' for value in local_tokens), END_SEMANTIC]
    audio_ids = tokenizer.convert_tokens_to_ids(tags)
    if tokenizer.eos_token_id is None or any(value is None or value == tokenizer.unk_token_id for value in audio_ids):
        raise ValueError('tokenizer cannot represent the Kanade audio section')
    audio_ids = list(audio_ids) + [tokenizer.eos_token_id]
    if not prompt_ids:
        raise ValueError('chat template produced an empty prompt')
    ids = prompt_ids + audio_ids
    return {'input_ids': ids, 'labels': [-100] * len(prompt_ids) + audio_ids,
            'attention_mask': [1] * len(ids)}


@dataclass(frozen=True)
class ScoringItem:
    row: int
    input_ids: list[int]
    n_prompt: int


def make_batches(items, token_budget, max_batch):
    if token_budget < 1 or max_batch < 1:
        raise ValueError('token_budget and max_batch must be positive')
    batch = []
    for item in sorted(items, key=lambda item: -len(item.input_ids)):
        length = len(item.input_ids)
        if length > token_budget:
            raise ValueError(f'row {item.row}: sequence exceeds the padded token budget')
        if batch and (len(batch) >= max_batch or (len(batch) + 1) * len(batch[0].input_ids) > token_budget):
            yield batch
            batch = []
        batch.append(item)
    if batch:
        yield batch


@torch.inference_mode()
def score_batch(model, items, pad_id, chunk_size=128):
    """Score every supervised token against full-vocabulary Llama logits.

    Project only causal label positions through the LM head, in small chunks;
    never materialize a batch x sequence x vocabulary logit tensor.
    """
    if not items or chunk_size < 1:
        raise ValueError('a nonempty batch and positive chunk_size are required')
    if model.config.model_type != 'llama':
        raise ValueError('chunked heldout scoring requires the trained Llama architecture')
    if any(not 0 < item.n_prompt < len(item.input_ids) for item in items):
        raise ValueError('each item requires a nonempty prompt and supervised suffix')
    device = model.device
    width = max(len(item.input_ids) for item in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for row, item in enumerate(items):
        ids[row, :len(item.input_ids)] = torch.tensor(item.input_ids, device=device)
        mask[row, :len(item.input_ids)] = 1
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    selected = torch.cat([hidden[row, item.n_prompt - 1:len(item.input_ids) - 1] for row, item in enumerate(items)])
    targets = torch.cat([ids[row, item.n_prompt:len(item.input_ids)] for row, item in enumerate(items)])
    losses = torch.empty(len(targets), dtype=torch.float32, device=device)
    head = model.get_output_embeddings()
    for start in range(0, len(targets), chunk_size):
        stop = start + chunk_size
        losses[start:stop] = F.cross_entropy(head(selected[start:stop]).float(), targets[start:stop], reduction='none')
    values = losses.double().cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError('nonfinite heldout NLL')
    cuts = np.cumsum([len(item.input_ids) - item.n_prompt for item in items])[:-1]
    return list(np.split(values, cuts))


def output_paths(out_dir, run):
    if not run or Path(run).name != run or run in {'.', '..'}:
        raise ValueError('run must be a nonempty filename label')
    paths = (Path(out_dir) / f'{run}.jsonl.gz', Path(out_dir) / f'{run}_summary.json')
    for path in paths:
        if path.exists():
            raise FileExistsError(f'output already exists: {path}')
    return paths


def prepare_items(dataset, tok, analyzer, max_len):
    if not len(dataset) or not {'text', 'local_tokens'}.issubset(dataset.column_names):
        raise ValueError('expected a nonempty heldout Dataset with text/local_tokens columns')
    items, skipped = [], []
    for row_index, row in enumerate(dataset.select_columns(['text', 'local_tokens'])):
        try:
            example = build_example(tok, row['text'], row['local_tokens'], analyzer)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'row {row_index}: {exc}') from exc
        ids, labels = example['input_ids'], example['labels']
        n_prompt = next((index for index, value in enumerate(labels) if value != -100), len(labels))
        if not 0 < n_prompt < len(ids) or labels[n_prompt:] != ids[n_prompt:] or len(labels) != len(ids):
            raise ValueError(f'row {row_index}: expected a contiguous masked prompt and supervised suffix')
        if len(ids) > max_len:
            skipped.append(row_index)
        else:
            items.append(ScoringItem(row_index, ids, n_prompt))
    if not items:
        raise ValueError(f'no scored utterances: all {len(skipped)} rows exceed max_len={max_len}')
    return items, skipped


def build_summary(args, rows, skipped, seconds):
    manifest_path = args.heldout.parent.parent / 'split_manifest.json'
    return {
        'protocol': 'emilia_heldout_nll_v1',
        'run': args.run,
        'model': str(args.model),
        'heldout': str(args.heldout),
        'split_manifest_heldout_indices_sha256': (
            json.loads(manifest_path.read_text(encoding='utf-8')).get('heldout_indices_sha256')
            if manifest_path.exists() else None),
        'script_sha256': sha256_of(Path(__file__)),
        'limit': args.limit,
        'skipped_too_long': skipped,
        'seconds': round(seconds, 1),
        **aggregate(rows, n_boot=args.bootstrap_samples, seed=args.bootstrap_seed),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--run', required=True)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--heldout', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--axolotl-src', type=Path, default=DEFAULT_AXOLOTL_SRC, help='training reference source directory; checked but not imported')
    parser.add_argument('--token-budget', type=int, default=32000)
    parser.add_argument('--max-batch', type=int, default=16)
    parser.add_argument('--max-len', type=int, default=4096)
    parser.add_argument('--nll-chunk-size', type=int, default=128)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=0)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--dtype', choices=['auto', 'float32', 'bfloat16', 'float16'], default='auto')
    args = parser.parse_args(argv)
    for field in ('token_budget', 'max_batch', 'max_len', 'nll_chunk_size', 'bootstrap_samples'):
        if getattr(args, field) < 1:
            parser.error(f'--{field.replace("_", "-")} must be positive')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.bootstrap_seed < 0:
        parser.error('--bootstrap-seed must be nonnegative')
    return args


def main(argv=None):
    args = parse_args(argv)
    out_rows, out_summary = output_paths(args.out_dir, args.run)
    from datasets import Dataset, load_from_disk
    from furigana_spans import AnalyzerConfig, RubyAnalyzer
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    reference_files = [args.axolotl_src / 'axolotl/utils/data' / name
                       for name in ('semantic_only.py', 'dynamic_inline_reading_text.py', 'tts_shared.py')]
    for path in reference_files:
        if not path.is_file():
            raise FileNotFoundError(path)
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    categories = token_categories(tok)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if config.model_type != 'llama':
        raise ValueError('expected the trained Kanade Llama model')
    max_len = min(args.max_len, int(config.max_position_embeddings))
    ds = load_from_disk(str(args.heldout))
    if not isinstance(ds, Dataset):
        raise ValueError('--heldout must point to the heldout Dataset directory')
    available = len(ds)
    if args.limit is not None:
        ds = ds.select(range(min(args.limit, available)))
    analyzer = RubyAnalyzer(AnalyzerConfig(dictionary='core', split_mode='C', reading_script='hiragana'))
    items, skipped = prepare_items(ds, tok, analyzer, max_len)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    dtype = getattr(torch, args.dtype) if args.dtype != 'auto' else (
        torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation='sdpa', local_files_only=True).eval().to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    results = {}
    started = time.monotonic()
    batches = list(make_batches(items, args.token_budget, args.max_batch))
    print(f'[{args.run}] requested={len(ds)} scored={len(items)} skipped={len(skipped)} batches={len(batches)}', flush=True)
    for number, batch in enumerate(batches, 1):
        values = score_batch(model, batch, pad_id=pad_id, chunk_size=args.nll_chunk_size)
        for item, token_nll in zip(batch, values):
            row = summarize_utterance(token_nll, [categories[value] for value in item.input_ids[item.n_prompt:]])
            results[item.row] = dict(row, row=item.row, n_prompt=item.n_prompt)
        print(f'[{args.run}] scored batch {number}/{len(batches)}', flush=True)
    rows = [results[item.row] for item in items]
    summary = build_summary(args, rows, skipped, time.monotonic() - started)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.heldout-nll-', dir=args.out_dir) as temporary:
        staged_rows, staged_summary = Path(temporary) / out_rows.name, Path(temporary) / out_summary.name
        with gzip.open(staged_rows, 'wt', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
        staged_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False), encoding='utf-8')
        output_paths(args.out_dir, args.run)
        # Hard links publish complete files and refuse concurrent overwrites.
        import os
        os.link(staged_rows, out_rows)
        os.link(staged_summary, out_summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
