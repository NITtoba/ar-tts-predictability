"""Fit and verify Kanade dose tables from already encoded HF datasets."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import tempfile

from datasets import Dataset, DatasetDict, load_from_disk
import numpy as np

from .core import CONDITIONS, FORMAT, LEVELS, TokenTransform, _reset, token_ids
from .search import fit_ar, token_metrics

logger = logging.getLogger(__name__)


def load_token_sequences(path: Path, *, split: str, limit: int):
    """Read a bounded prefix of local_tokens without decoding audio columns."""
    if limit < 1:
        raise ValueError('sequence limit must be positive')
    path = Path(path).resolve()
    dataset = load_from_disk(str(path))
    selected_split = None
    if isinstance(dataset, DatasetDict):
        if split not in dataset:
            raise ValueError(f'{path}: split {split!r} missing; available: {list(dataset)}')
        dataset = dataset[split]
        selected_split = split
    if not isinstance(dataset, Dataset) or 'local_tokens' not in dataset.column_names:
        raise ValueError(f'{path}: expected a Kanade dataset with a local_tokens column')
    available = len(dataset)
    if not available:
        raise ValueError(f'{path}: empty dataset')
    subset = dataset.select_columns(['local_tokens']).select(range(min(limit, available)))
    sequences = []
    digest = hashlib.sha256()
    for index, row in enumerate(subset):
        try:
            ids = token_ids(row['local_tokens'])
        except ValueError as exc:
            raise ValueError(f'{path}: row {index}: {exc}') from exc
        digest.update(np.asarray([len(ids)], dtype='<i8').tobytes())
        digest.update(ids.astype('<i8', copy=False).tobytes())
        sequences.append(ids)
    return sequences, {
        'path': str(path), 'split': selected_split,
        'rows_available': available, 'rows_used': len(sequences),
        'tokens_sha256': digest.hexdigest(),
    }


def generate_tables(*, train_dataset: Path, validation_dataset: Path, output_dir: Path,
                    train_split='train', validation_split='validation',
                    train_limit=10000, validation_limit=500, reset_period=32,
                    coordinate_passes=2, static_seed=43):
    """Fit only training data, verify serialized tables, then write one bundle."""
    output_dir = Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f'output must be absent or empty: {output_dir}')
    reset_period = _reset(reset_period)
    if coordinate_passes < 1 or train_limit < 1 or validation_limit < 1 or static_seed < 0:
        raise ValueError('passes/limits must be positive and static seed nonnegative')
    logger.info('Loading training local_tokens from %s', train_dataset)
    train, train_source = load_token_sequences(train_dataset, split=train_split, limit=train_limit)
    logger.info('Loading validation local_tokens from %s', validation_dataset)
    validation, validation_source = load_token_sequences(validation_dataset, split=validation_split, limit=validation_limit)
    if (train_source['path'], train_source['split']) == (validation_source['path'], validation_source['split']):
        raise ValueError('training and validation must be distinct dataset sources or splits')
    fit = fit_ar(train, reset_period=reset_period, coordinate_passes=coordinate_passes)
    coefficients = np.asarray(fit['coefficients'], dtype=np.int64)
    transforms = {}
    for condition, axes in CONDITIONS.items():
        masked = np.zeros_like(coefficients)
        masked[list(axes)] = coefficients[list(axes)]
        transforms[condition] = TokenTransform(condition, coefficients=masked, reset_period=reset_period)
    transforms['static'] = TokenTransform(
        'static', permutation=np.random.default_rng(static_seed).permutation(int(LEVELS.prod())))

    manifest = {
        'format': FORMAT, 'levels': LEVELS.tolist(),
        'sources': {'train': train_source, 'validation': validation_source},
        'settings': {'reset_period': reset_period, 'coordinate_passes': coordinate_passes,
                     'static_seed': static_seed, 'fit_split': 'train',
                     'objective': 'empirical full-token bigram conditional entropy (natural log)'},
        'fit': fit, 'tables': {},
        'metrics': {'d0': {'train': token_metrics(train), 'validation': token_metrics(validation)}},
    }
    # No partially validated bundle is exposed as output; all files are small.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.kanade-tables-', dir=output_dir.parent) as temporary:
        stage = Path(temporary) / 'bundle'
        stage.mkdir()
        for condition, transform in transforms.items():
            path = stage / f'{condition}.json'
            transform.save(path)
            loaded = TokenTransform.load(path)
            for row, ids in enumerate(validation):
                remapped = loaded.forward(ids)
                if not np.array_equal(loaded.inverse(remapped), ids):
                    raise AssertionError(f'{condition}: validation row {row}: roundtrip failed')
                if condition != 'static' and not np.array_equal(remapped[::reset_period], ids[::reset_period]):
                    raise AssertionError(f'{condition}: validation row {row}: reset mismatch')
            manifest['tables'][condition] = {
                'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            manifest['metrics'][condition] = {
                'train': token_metrics([loaded.forward(ids) for ids in train]),
                'validation': token_metrics([loaded.forward(ids) for ids in validation]),
            }
            logger.info('Verified %s on %d validation utterances', condition, len(validation))
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        if output_dir.exists():
            output_dir.rmdir()  # Fails safely if another process made it nonempty.
        stage.rename(output_dir)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--train-dataset', type=Path, required=True)
    parser.add_argument('--validation-dataset', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--train-split', default='train', help='split for a DatasetDict input')
    parser.add_argument('--validation-split', default='validation', help='split for a DatasetDict input')
    parser.add_argument('--train-limit', type=int, default=10000)
    parser.add_argument('--validation-limit', type=int, default=500)
    parser.add_argument('--reset-period', type=int, default=32)
    parser.add_argument('--coordinate-passes', type=int, default=2)
    parser.add_argument('--static-seed', type=int, default=43)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    try:
        manifest = generate_tables(**vars(args))
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"Generated and verified {len(manifest['tables'])} Kanade tables: {args.output_dir}")


if __name__ == '__main__':
    main()
