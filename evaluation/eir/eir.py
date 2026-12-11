"""Single-token error responses with paired, variable-window observations."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from token_transforms.core import CODEBOOK_SIZE, LEVELS, codes_to_ids, ids_to_codes, token_ids
from .transforms import ResidualTransform


@dataclass(frozen=True)
class Injection:
    sequence_index: int
    position: int
    value: int  # Alternative-ID rank for A, FSQ axis for B.


def make_injections(sequences: list[np.ndarray], mode: str, attempts: int,
                    seed: int) -> list[Injection]:
    """Preserve the original utterance/position sampling and RNG draw order."""
    if mode not in ('A', 'B') or attempts < 1:
        raise ValueError('mode must be A or B, and attempts must be positive')
    if not sequences or not any(len(sequence) >= 8 for sequence in sequences):
        raise ValueError('at least one sequence of eight or more frames is required')
    rng = np.random.default_rng(seed)
    injections = []
    for _ in range(attempts):
        index = int(rng.integers(0, len(sequences)))
        if len(sequences[index]) < 8:
            continue
        position = int(rng.integers(2, len(sequences[index]) - 4))
        value = int(rng.integers(CODEBOOK_SIZE - 1 if mode == 'A' else len(LEVELS)))
        injections.append(Injection(index, position, value))
    return injections


def inject_token(ids: np.ndarray, transform: ResidualTransform, injection: Injection,
                 mode: str) -> tuple[np.ndarray, int, int]:
    """Change only encoded[t], keeping the correct encoded future untouched."""
    encoded = transform.encode(ids)
    time = injection.position
    original_id = int(encoded[time])
    if mode == 'A':
        if not 0 <= injection.value < CODEBOOK_SIZE - 1:
            raise ValueError('invalid alternative-ID rank')
        replacement = injection.value + (injection.value >= original_id)
    elif mode == 'B':
        if not 0 <= injection.value < len(LEVELS):
            raise ValueError('invalid FSQ axis')
        changed_codes = ids_to_codes(ids)
        axis = injection.value
        changed_codes[time, axis] = (changed_codes[time, axis] + 1) % LEVELS[axis]
        replacement = int(transform.encode(codes_to_ids(changed_codes))[time])
    else:
        raise ValueError('mode must be A or B')
    corrupted = encoded.copy()
    corrupted[time] = replacement
    return corrupted, original_id, int(replacement)


def measure_response(ids: np.ndarray, transform: ResidualTransform,
                     injection: Injection, mode: str, horizon: int) -> dict:
    ids = token_ids(ids)
    time = injection.position
    if horizon < 1 or not 0 <= time < len(ids) - 1:
        raise ValueError('a positive horizon and at least one future frame are required')
    corrupted, original_id, replacement = inject_token(ids, transform, injection, mode)
    original = ids_to_codes(ids)
    decoded = ids_to_codes(transform.decode(corrupted))
    measured = min(horizon, len(ids) - time - 1)
    window = slice(time, time + measured + 1)
    errors = (decoded - original) % LEVELS
    hamming = np.count_nonzero(errors[window], axis=1)
    distance = (np.abs(decoded[window] - original[window]) / (LEVELS - 1)).mean(axis=1)
    recovery = next((lag for lag in range(1, measured + 1)
                     if transform.state_matches(original, decoded, time + lag)), None)
    if recovery is not None and np.any(errors[time + recovery:]):
        raise AssertionError('decoder state matched but later errors reappeared')
    censor_reason = None
    if recovery is None:
        at_end = time + measured == len(ids) - 1
        censor_reason = ('sequence_end_and_horizon' if at_end and measured == horizon
                         else 'sequence_end' if at_end else 'horizon')
    boundary_lag = None
    next_block_unchanged = None
    if transform.reset_period is not None:
        boundary = (time // transform.reset_period + 1) * transform.reset_period
        boundary_lag = boundary - time
        if boundary_lag <= measured:
            next_block_unchanged = not bool(np.any(errors[boundary:time + measured + 1]))
            if not next_block_unchanged or recovery is None or recovery > boundary_lag:
                raise AssertionError('error or decoder state crossed a reset boundary')
    return {
        'original_encoded_id': original_id,
        'injected_encoded_id': replacement,
        'initial_codec_error': errors[time].tolist(),
        'hamming': hamming.tolist(),
        'norm_dist': distance.tolist(),
        'auc_hamming': int(hamming.sum()),
        'observed_end_lag': measured,
        'l_rec': recovery,
        'recovered': recovery is not None,
        'censor_reason': censor_reason,
        'reset_boundary_lag': boundary_lag,
        'next_block_unchanged': next_block_unchanged,
    }


def evaluate(sequences: list[np.ndarray], transform: ResidualTransform,
             injections: list[Injection], mode: str, horizon: int) -> dict:
    if not injections:
        raise ValueError('no injections were sampled; increase attempts or inspect sequence lengths')
    hamming_sum = np.zeros(horizon + 1)
    distance_sum = np.zeros(horizon + 1)
    counts = np.zeros(horizon + 1, dtype=np.int64)
    records = []
    for index, injection in enumerate(injections):
        response = measure_response(sequences[injection.sequence_index], transform, injection, mode, horizon)
        size = response['observed_end_lag'] + 1
        hamming_sum[:size] += response['hamming']
        distance_sum[:size] += response['norm_dist']
        counts[:size] += 1
        records.append({'injection_index': index, **{
            key: value for key, value in response.items() if key not in ('hamming', 'norm_dist')}})
    recovery = [record['l_rec'] for record in records if record['recovered']]
    checked = [record['next_block_unchanged'] for record in records
               if record['next_block_unchanged'] is not None]
    return {
        'n': len(records),
        'recovered_count': len(recovery),
        'censored_count': len(records) - len(recovery),
        'censored_rate': (len(records) - len(recovery)) / len(records),
        'mean_l_rec_recovered': float(np.mean(recovery)) if recovery else None,
        'median_l_rec_recovered': float(np.median(recovery)) if recovery else None,
        'p90_l_rec_recovered': float(np.percentile(recovery, 90)) if recovery else None,
        'mean_hamming_curve': [
            float(value / count) if count else None for value, count in zip(hamming_sum, counts)],
        'mean_norm_dist_curve': [
            float(value / count) if count else None for value, count in zip(distance_sum, counts)],
        'curve_counts': counts.tolist(),
        'mean_auc_hamming': float(np.mean([record['auc_hamming'] for record in records])),
        'next_block_checked_count': len(checked),
        'next_block_error_count': sum(not value for value in checked),
        'records': records,
    }
