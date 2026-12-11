"""Kanade diagonal AR(2) transforms for EIR, independent of dose labels."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from token_transforms.core import LEVELS, codes_to_ids, ids_to_codes


@dataclass(frozen=True)
class ResidualTransform:
    coefficients: np.ndarray
    axes: tuple[int, ...]
    reset_period: int | None = None

    def __post_init__(self):
        coefficients = np.asarray(self.coefficients)
        if coefficients.shape != (5, 2) or coefficients.dtype.kind not in 'iu':
            raise ValueError('coefficients must be a 5 x 2 integer array')
        if (any(type(axis) is not int or axis not in range(5) for axis in self.axes)
                or len(set(self.axes)) != len(self.axes)):
            raise ValueError('axes must be unique integers in 0..4')
        if self.reset_period is not None and (
                type(self.reset_period) is not int or self.reset_period < 1):
            raise ValueError('reset period must be null or a positive integer')
        coefficients = coefficients.astype(np.int64, copy=True) % LEVELS[:, None]
        coefficients[[axis for axis in range(5) if axis not in self.axes]] = 0
        coefficients.setflags(write=False)
        object.__setattr__(self, 'coefficients', coefficients)
        object.__setattr__(self, 'axes', tuple(sorted(self.axes)))

    @property
    def identifier(self) -> str:
        if not self.axes:
            return 'identity'
        period = 'none' if self.reset_period is None else str(self.reset_period)
        return 'axes_' + '_'.join(map(str, self.axes)) + '/reset_' + period

    @property
    def history_depths(self) -> np.ndarray:
        return np.where(self.coefficients[:, 1] != 0, 2,
                        np.where(self.coefficients[:, 0] != 0, 1, 0))

    def encode(self, ids: np.ndarray) -> np.ndarray:
        codes = ids_to_codes(ids)
        residual = codes.copy()
        for lag in (1, 2):
            positions = np.arange(lag, len(codes))
            if self.reset_period is not None:
                positions = positions[positions % self.reset_period >= lag]
            residual[positions] -= codes[positions - lag] * self.coefficients[:, lag - 1]
        return codes_to_ids(residual % LEVELS)

    def decode(self, ids: np.ndarray) -> np.ndarray:
        residual = ids_to_codes(ids)
        width = len(residual) if self.reset_period is None else min(self.reset_period, len(residual))
        blocks = (len(residual) + width - 1) // width
        decoded = np.zeros((blocks * width, 5), dtype=np.int64)
        decoded[:len(residual)] = residual
        decoded = decoded.reshape(blocks, width, 5)
        for offset in range(width):
            for lag in (1, 2):
                if offset >= lag:
                    decoded[:, offset] += decoded[:, offset - lag] * self.coefficients[:, lag - 1]
            decoded[:, offset] %= LEVELS
        return codes_to_ids(decoded.reshape(-1, 5)[:len(residual)])

    def state_matches(self, original: np.ndarray, decoded: np.ndarray, time: int) -> bool:
        """Raw histories retained for subsequent decoding, just before time."""
        floor = 0 if self.reset_period is None else time // self.reset_period * self.reset_period
        depths = self.history_depths
        for lag in (1, 2):
            if time - lag < floor:
                continue
            axes = depths >= lag
            if np.any(original[time - lag, axes] != decoded[time - lag, axes]):
                return False
        return True


def load_experiment(path: Path) -> tuple[dict, list[ResidualTransform]]:
    config = json.loads(path.read_text(encoding='utf-8'))
    if set(config) != {'coefficients', 'axis_scopes', 'reset_periods'}:
        raise ValueError('EIR config requires coefficients, axis_scopes and reset_periods')
    coefficients = np.asarray(config['coefficients'])
    scopes, periods = config['axis_scopes'], config['reset_periods']
    if not isinstance(scopes, list) or not scopes or not isinstance(periods, list) or not periods:
        raise ValueError('axis_scopes and reset_periods must be nonempty lists')
    variants = [ResidualTransform(coefficients, ())]
    for scope in scopes:
        if not isinstance(scope, list) or not scope:
            raise ValueError('each residual scope must be a nonempty axis list')
        for period in periods:
            variants.append(ResidualTransform(coefficients, tuple(scope), period))
    if len({variant.identifier for variant in variants}) != len(variants):
        raise ValueError('duplicate scope or reset period')
    return config, variants
