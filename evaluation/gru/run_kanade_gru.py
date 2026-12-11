#!/usr/bin/env python3
"""Train a small Kanade GRU probe on D0 and frozen reversible-dose conditions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset, load_from_disk
import numpy as np
import torch

from token_transforms.core import CODEBOOK_SIZE, LEVELS, token_ids
from token_transforms.tables import DEFAULT_TABLE_ROOT, DoseTransform
from token_transforms.search import token_metrics

from .. import REPRO_RESULTS
from .gru import train_one

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ('d0', 'd1', 'i1', 'i2', 'i3', 'd2', 'static')
MODES = ('flat', 'fact')


def load_sequences(path: Path, limit: int) -> list[np.ndarray]:
    """Read a selected prefix of D0 Kanade semantic IDs from a HF Dataset."""
    dataset = load_from_disk(str(path))
    if not isinstance(dataset, Dataset):
        raise ValueError(f'{path}: expected one HF Dataset')
    if 'local_tokens' not in dataset.column_names:
        raise ValueError(f'{path}: missing local_tokens column')
    dataset = dataset.select_columns(['local_tokens'])
    sequences = []
    for row in dataset.select(range(min(len(dataset), limit))):
        ids = token_ids(row['local_tokens'])
        if len(ids) < 2:
            raise ValueError(f'{path}: a sequence needs at least two tokens')
        sequences.append(ids)
    return sequences


def split_train_dev(sequences: list[np.ndarray], dev_count: int,
                    seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(sequences) < dev_count + 1:
        raise ValueError('not enough train sequences for a distinct dev split')
    order = np.random.default_rng(seed).permutation(len(sequences))
    return ([sequences[i] for i in order[:-dev_count]],
            [sequences[i] for i in order[-dev_count:]])


def parse_names(value: str, choices: tuple[str, ...], name: str,
                parser: argparse.ArgumentParser) -> list[str]:
    names = [part.strip() for part in value.split(',') if part.strip()]
    if not names or len(set(names)) != len(names) or any(item not in choices for item in names):
        parser.error(f'{name} must be unique values from {", ".join(choices)}')
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-data', type=Path, default=PROJECT_ROOT / 'emilia_split_v1/d0/train')
    parser.add_argument('--heldout-data', type=Path, default=PROJECT_ROOT / 'emilia_split_v1/d0/heldout')
    parser.add_argument('--table-dir', type=Path, default=DEFAULT_TABLE_ROOT)
    parser.add_argument('--conditions', default=','.join(CONDITIONS))
    parser.add_argument('--modes', default='flat', help='flat or flat,fact')
    parser.add_argument('--train-limit', type=int, default=90000)
    parser.add_argument('--dev-count', type=int, default=1000)
    parser.add_argument('--heldout-limit', type=int, default=500)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--out', type=Path, default=REPRO_RESULTS / 'gru/kanade_gru_results.json')
    args = parser.parse_args()

    conditions = parse_names(args.conditions, CONDITIONS, 'conditions', parser)
    modes = parse_names(args.modes, MODES, 'modes', parser)
    if min(args.train_limit, args.dev_count, args.heldout_limit, args.epochs) < 1:
        parser.error('train-limit, dev-count, heldout-limit and epochs must be positive')
    if args.train_limit <= args.dev_count:
        parser.error('train-limit must exceed dev-count')
    if args.train_data.resolve() == args.heldout_data.resolve():
        parser.error('train-data and heldout-data must be different datasets')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA requested but unavailable')
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device

    transforms = {}
    for name in conditions:
        if name != 'd0':
            transforms[name] = DoseTransform(name, args.table_dir).transform
    train_all = load_sequences(args.train_data, args.train_limit)
    heldout = load_sequences(args.heldout_data, args.heldout_limit)
    if not heldout:
        parser.error('heldout dataset is empty')
    train, dev = split_train_dev(train_all, args.dev_count, args.seed)

    output = {
        'data': {'train': len(train), 'dev': len(dev), 'heldout': len(heldout)},
        'seed': args.seed,
        'epochs': args.epochs,
        'device': device,
        'levels': LEVELS.tolist(),
        'vocab_size': CODEBOOK_SIZE,
        'results': {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for condition in conditions:
        transform = transforms.get(condition)
        if transform is None:
            train_condition, dev_condition, heldout_condition = train, dev, heldout
        else:
            for sequence in train[:3] + dev[:3] + heldout[:3]:
                if not np.array_equal(transform.inverse(transform.forward(sequence)), sequence):
                    raise AssertionError(f'{condition}: roundtrip failed')
            train_condition = [transform.forward(sequence) for sequence in train]
            dev_condition = [transform.forward(sequence) for sequence in dev]
            heldout_condition = [transform.forward(sequence) for sequence in heldout]

        plugin_ppl2 = token_metrics(heldout_condition)['bigram_cond_perplexity']
        entry = {'heldout_ppl2_plugin': plugin_ppl2}
        print(f'\n[{condition}] heldout plug-in PPL2={plugin_ppl2:.4f}', flush=True)
        for mode in modes:
            result = train_one(mode, train_condition, dev_condition, heldout_condition,
                               args.epochs, args.seed, device)
            entry[f'gru_{mode}'] = result
            print(f"  {mode}: NLL={result['held_nll']:.5f}, epochs={result['epochs_run']}", flush=True)
        output['results'][condition] = entry
        temporary = args.out.with_name(args.out.name + '.tmp')
        temporary.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        temporary.replace(args.out)
    print(f'\nSaved {args.out}')


if __name__ == '__main__':
    main()
