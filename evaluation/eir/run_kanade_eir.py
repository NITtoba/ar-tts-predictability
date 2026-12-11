#!/usr/bin/env python3
"""Validate inverse-transform error propagation on real Kanade semantic IDs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from datasets import Dataset, load_from_disk
import numpy as np

from token_transforms.core import CODEBOOK_SIZE, LEVELS, token_ids
from .. import REPRO_RESULTS
from .eir import evaluate, make_injections
from .transforms import load_experiment

ROOT = Path(__file__).resolve().parents[2]


def load_sequences(path: Path, limit: int) -> list[np.ndarray]:
    dataset = load_from_disk(str(path))
    if not isinstance(dataset, Dataset) or 'local_tokens' not in dataset.column_names:
        raise ValueError(f'{path}: expected one HF Dataset with local_tokens')
    dataset = dataset.select_columns(['local_tokens'])
    sequences = [token_ids(row['local_tokens'])
                 for row in dataset.select(range(min(len(dataset), limit)))]
    if not sequences:
        raise ValueError('input dataset is empty')
    return sequences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'emilia_split_v1/d0/heldout')
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('experiment.json'))
    parser.add_argument('--limit', type=int, default=500)
    parser.add_argument('--n_injections', type=int, default=400, help='Sampling attempts per injection mode')
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, default=REPRO_RESULTS / 'eir/tosp_real_results.json')
    args = parser.parse_args()
    if min(args.limit, args.n_injections, args.horizon) < 1:
        parser.error('limit, n_injections and horizon must be positive')

    definition, variants = load_experiment(args.config)
    sequences = load_sequences(args.data, args.limit)
    injections = {mode: make_injections(sequences, mode, args.n_injections, args.seed) for mode in ('A', 'B')}
    if any(not plan for plan in injections.values()):
        parser.error('no injections sampled; increase n_injections or inspect input lengths')
    output = {
        'token_spec': {'levels': LEVELS.tolist(), 'vocab_size': CODEBOOK_SIZE, 'rate_hz': 25},
        'experiment': definition,
        'data': {'path': str(args.data), 'loaded_sequences': len(sequences),
                 'total_tokens': sum(map(len, sequences))},
        'sampling': {
            'seed': args.seed,
            'attempts_per_mode': args.n_injections,
            'horizon': args.horizon,
            'rule': 'uniform sequence; skip length <8; uniform position in [2,T-4)',
            'paired_across_variants': True,
        },
        'metric_definitions': {
            'recovery': 'raw decoder histories on active axes match before decoding the next frame',
            'recovery_summaries': 'recovered trials only; censored l_rec remains null',
            'auc_hamming': 'sum over observed lags 0..min(horizon,T-t-1)',
            'unobserved_curve_bins': 'null, with zero curve_counts',
        },
        'injections': {mode: [asdict(injection) for injection in plan] for mode, plan in injections.items()},
        'results': [],
    }
    for transform in variants:
        for ids in sequences:
            encoded = transform.encode(ids)
            if not np.array_equal(transform.decode(encoded), ids):
                raise AssertionError(f'{transform.identifier}: roundtrip failed')
            if transform.reset_period is not None:
                if not np.array_equal(encoded[::transform.reset_period], ids[::transform.reset_period]):
                    raise AssertionError(f'{transform.identifier}: reset-frame mapping failed')
        entry = {
            'variant': transform.identifier,
            'axes': list(transform.axes),
            'coefficients': transform.coefficients.tolist(),
            'reset_period': transform.reset_period,
            'roundtrip_sequences': len(sequences),
        }
        for mode, plan in injections.items():
            entry[mode] = evaluate(sequences, transform, plan, mode, args.horizon)
            summary = entry[mode]
            print(f"{transform.identifier}/{mode}: recovered={summary['recovered_count']}/{summary['n']} "
                  f"median={summary['median_l_rec_recovered']} AUC={summary['mean_auc_hamming']:.3f}",
                  flush=True)
        output['results'].append(entry)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
