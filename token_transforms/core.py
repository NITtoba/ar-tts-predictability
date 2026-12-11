"""Kanade's integer FSQ coordinates and reversible dose transforms."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

LEVELS = np.asarray([8, 8, 8, 5, 5], dtype=np.int64)
BASIS = np.asarray([1, 8, 64, 512, 2560], dtype=np.int64)
CODEBOOK_SIZE = int(LEVELS.prod())
FORMAT = 'kanade_dose_v1'
CONDITIONS = {
    'd1': (3, 4),
    'i1': (2, 3, 4),
    'i2': (1, 2, 3, 4),
    'i3': (0, 2, 3, 4),
    'd2': (0, 1, 2, 3, 4),
}


def _integers(values, name):
    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f'{name} must contain integers')
    return array


def token_ids(values):
    """Validate raw, nonempty Kanade IDs, without silently rounding floats."""
    ids = _integers(values, 'local_tokens')
    if ids.ndim != 1 or not ids.size or np.any(ids < 0) or np.any(ids >= CODEBOOK_SIZE):
        raise ValueError('local_tokens must be nonempty 1-D IDs in 0..12799')
    return ids.astype(np.int64, copy=False)


def ids_to_codes(ids):
    """Return uncentered integer digits; Kanade FSQ's decoded floats differ."""
    return (token_ids(ids)[:, None] // BASIS) % LEVELS


def _codes(values):
    codes = _integers(values, 'FSQ coordinates')
    if (codes.ndim != 2 or codes.shape[1] != len(LEVELS) or not len(codes)
            or np.any(codes < 0) or np.any(codes >= LEVELS)):
        raise ValueError('expected nonempty N x 5 coordinates within Kanade levels')
    return codes.astype(np.int64, copy=False)


def codes_to_ids(codes):
    return (_codes(codes) * BASIS).sum(axis=1)


def _coefficients(values):
    coefficients = _integers(values, 'AR coefficients')
    if coefficients.shape != (5, 2):
        raise ValueError('AR coefficients must have shape (5, 2)')
    # Canonical representatives also bound intermediate integer products.
    return np.asarray([[int(value) % int(level) for value in row]
                       for row, level in zip(coefficients, LEVELS)], dtype=np.int64)


def _reset(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError('reset_period must be a positive integer')
    return int(value)


def residual_codes(codes, coefficients, reset_period=32):
    """Subtract diagonal two-lag predictions within each reset block."""
    codes = _codes(codes)
    coefficients = _coefficients(coefficients)
    reset_period = _reset(reset_period)
    residual = codes.copy()
    for lag in (1, 2):
        positions = np.arange(lag, len(codes))
        positions = positions[positions % reset_period >= lag]
        residual[positions] -= codes[positions - lag] * coefficients[:, lag - 1]
    return residual % LEVELS


@dataclass
class TokenTransform:
    condition: str
    coefficients: np.ndarray | None = None
    reset_period: int = 32
    permutation: np.ndarray | None = None

    def __post_init__(self):
        self.reset_period = _reset(self.reset_period)
        if self.condition == 'static':
            if self.coefficients is not None:
                raise ValueError('static tables have no AR coefficients')
            permutation = _integers(self.permutation, 'permutation')
            if (permutation.shape != (CODEBOOK_SIZE,)
                    or not np.array_equal(np.sort(permutation), np.arange(CODEBOOK_SIZE))):
                raise ValueError('static permutation must be a bijection of 0..12799')
            self.permutation = permutation.astype(np.int64, copy=True)
            self._inverse_permutation = np.argsort(self.permutation)
        elif self.condition in CONDITIONS:
            if self.permutation is not None:
                raise ValueError('residual tables have no static permutation')
            self.coefficients = _coefficients(self.coefficients)
            excluded = sorted(set(range(5)) - set(CONDITIONS[self.condition]))
            if np.any(self.coefficients[excluded]):
                raise ValueError(f'{self.condition}: coefficients on excluded axes')
        else:
            raise ValueError(f'unknown condition: {self.condition}')

    def forward(self, ids):
        ids = token_ids(ids)
        if self.condition == 'static':
            return self.permutation[ids]
        return codes_to_ids(residual_codes(ids_to_codes(ids), self.coefficients, self.reset_period))

    def inverse(self, ids):
        ids = token_ids(ids)
        if self.condition == 'static':
            return self._inverse_permutation[ids]
        residual = ids_to_codes(ids)
        # Decode all reset blocks in parallel, sequentially within each block.
        width = min(self.reset_period, len(ids))
        blocks = (len(ids) + width - 1) // width
        decoded = np.zeros((blocks * width, 5), dtype=np.int64)
        decoded[:len(ids)] = residual
        decoded = decoded.reshape(blocks, width, 5)
        for offset in range(width):
            for lag in (1, 2):
                if offset >= lag:
                    decoded[:, offset] += decoded[:, offset - lag] * self.coefficients[:, lag - 1]
            decoded[:, offset] %= LEVELS
        return codes_to_ids(decoded.reshape(-1, 5)[:len(ids)])

    def save(self, path: Path):
        payload = {'format': FORMAT, 'condition': self.condition, 'levels': LEVELS.tolist()}
        if self.condition == 'static':
            payload['permutation'] = self.permutation.tolist()
        else:
            payload.update(reset_period=self.reset_period, coefficients=self.coefficients.tolist())
        Path(path).write_text(json.dumps(payload, ensure_ascii=False) + '\n', encoding='utf-8')

    @classmethod
    def load(cls, path: Path):
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        if payload.get('format') != FORMAT or payload.get('levels') != LEVELS.tolist():
            raise ValueError(f'{path}: expected Kanade {FORMAT} with levels {LEVELS.tolist()}')
        condition = payload.get('condition')
        if condition == 'static':
            return cls(condition, permutation=payload.get('permutation'))
        return cls(condition, coefficients=payload.get('coefficients'), reset_period=payload.get('reset_period'))
