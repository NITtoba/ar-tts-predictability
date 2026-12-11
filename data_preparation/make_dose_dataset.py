#!/usr/bin/env python3
"""分割済みD0から選択した条件・分割のlocal_tokens全体を変換する。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk

from token_transforms.tables import DEFAULT_TABLE_ROOT, TABLES, DoseTransform


def convert_dataset(ds, source: Path, output: Path, tfm: DoseTransform, *, num_proc: int, check_rows: int, verify_rows: int) -> None:
    """1つのD0分割を1条件で変換し、検証・保存する。"""
    n = len(ds)
    for i in range(min(check_rows, n)):
        tfm.check_roundtrip(ds[i]['local_tokens'])
    print(f'[preflight OK] {tfm.condition}, rows={n}, {min(check_rows, n)} roundtrip', flush=True)

    def transform_batch(batch):
        return {'local_tokens': [tfm.forward_tokens(tokens) for tokens in batch['local_tokens']]}

    # Arrow Dataset.map retains all other columns and preserves sample order.
    converted = ds.map(transform_batch, batched=True, batch_size=128, num_proc=num_proc, desc=f'convert {tfm.condition}', load_from_cache_file=False)
    if len(converted) != n or converted.column_names != ds.column_names:
        raise RuntimeError('row count/column order changed')
    # Post-conversion verification samples spread across the full input order.
    rng = np.random.default_rng(20261008)
    probes = sorted(set(range(min(32, n))) | set(rng.choice(n, size=min(verify_rows, n), replace=False).tolist()))
    for i in probes:
        base, result = ds[i], converted[i]
        if base['text'] != result['text']:
            raise AssertionError(f'row={i}: text changed')
        if len(base['local_tokens']) != len(result['local_tokens']):
            raise AssertionError(f'row={i}: local_tokens length changed')
        if tfm.forward_tokens(base['local_tokens']) != result['local_tokens']:
            raise AssertionError(f'row={i}: unexpected local-token transform')
    output.parent.mkdir(parents=True, exist_ok=True)
    converted.save_to_disk(str(output))
    # Verify the persisted bytes are loadable, not only the in-memory Dataset.
    loaded = load_from_disk(str(output))
    if len(loaded) != n:
        raise AssertionError('saved dataset failed row-count check')
    for i in probes[:min(32, len(probes))]:
        if converted[i]['local_tokens'] != loaded[i]['local_tokens']:
            raise AssertionError(f'row={i}: saved dataset differs')
    table_file = tfm.table_file
    manifest = {
        'source_dataset': str(source), 'output_dataset': str(output),
        'condition': tfm.condition, 'table': str(table_file),
        'table_sha256': hashlib.sha256(table_file.read_bytes()).hexdigest(),
        'rows': n, 'verified_rows': len(probes), 'roundtrip_preflight_rows': min(check_rows, n),
        'text_unchanged_sampled': True,
    }
    sidecar = output.with_name(output.name + '.conversion_manifest.json')
    sidecar.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    print('[DONE] ' + str(output), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--split-root', required=True, type=Path)
    ap.add_argument('--conditions', nargs='+', choices=list(TABLES), default=list(TABLES))
    ap.add_argument('--splits', nargs='+', choices=['train', 'heldout'], default=['train', 'heldout'])
    ap.add_argument('--table-root', type=Path, default=DEFAULT_TABLE_ROOT)
    ap.add_argument('--num-proc', type=int, default=8)
    ap.add_argument('--check-rows', type=int, default=32, help='pre-flight roundtrip rows')
    ap.add_argument('--verify-rows', type=int, default=256, help='random verification rows, plus first 32 rows')
    args = ap.parse_args()
    if args.num_proc < 1 or args.check_rows < 0 or args.verify_rows < 0:
        ap.error('num-proc >=1 and check/verify rows >=0 required')
    conditions = list(dict.fromkeys(args.conditions))
    splits = list(dict.fromkeys(args.splits))

    manifest = args.split_root / 'split_manifest.json'
    if not manifest.is_file():
        ap.error(f'expected split_manifest.json in {args.split_root}')
    meta = json.loads(manifest.read_text(encoding='utf-8'))
    if meta.get('protocol') != 'emilia_heldout_v1':
        ap.error('split manifest must use emilia_heldout_v1')
    datasets = {}
    for split in splits:
        source = args.split_root / 'd0' / split
        if not source.is_dir():
            ap.error(f'input dataset does not exist: {source}')
        ds = load_from_disk(str(source))
        if not {'text', 'local_tokens'}.issubset(ds.column_names):
            ap.error(f'{source}: text/local_tokens columns missing: {ds.column_names}')
        if len(ds) < 1:
            ap.error(f'input dataset is empty: {source}')
        datasets[split] = ds
    for condition in conditions:
        for split in splits:
            output = args.split_root / condition / split
            sidecar = output.with_name(output.name + '.conversion_manifest.json')
            for destination in (output, sidecar):
                if destination.exists():
                    ap.error(f'output exists, refusing overwrite: {destination}')
    # Construct all transforms before writing: validates every selected frozen table.
    transforms = [DoseTransform(condition, args.table_root) for condition in conditions]
    for split, ds in datasets.items():
        source = args.split_root / 'd0' / split
        for tfm in transforms:
            output = args.split_root / tfm.condition / split
            convert_dataset(ds, source, output, tfm, num_proc=args.num_proc,
                            check_rows=args.check_rows, verify_rows=args.verify_rows)


if __name__ == '__main__':
    main()
