"""Train-only diagonal AR search on full-token empirical bigram entropy."""
from itertools import product
import logging
import math

import numpy as np

from .core import BASIS, CODEBOOK_SIZE, LEVELS, ids_to_codes, token_ids

LOGGER = logging.getLogger(__name__)


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _coefficients(value):
    value = np.asarray(value)
    if value.shape != (5, 2) or value.dtype.kind not in "iu":
        raise ValueError("coefficients must be a 5x2 integer array")
    return np.array([[int(v) % int(level) for v in row] for row, level in zip(value, LEVELS)], dtype=np.int64)


def _token_metrics(ids, lengths, valid_transition):
    previous = ids[:-1][valid_transition]
    following = ids[1:][valid_transition]
    entropy = None
    if len(previous):
        pairs, pair_counts = np.unique(previous * CODEBOOK_SIZE + following, return_counts=True)
        previous_counts = np.bincount(previous, minlength=CODEBOOK_SIZE)
        conditional = pair_counts / previous_counts[pairs // CODEBOOK_SIZE]
        entropy = float(-np.sum(pair_counts / len(previous) * np.log(conditional)))
    counts = np.bincount(ids, minlength=CODEBOOK_SIZE)
    probabilities = counts[counts > 0] / len(ids)
    unigram_entropy = float(-np.sum(probabilities * np.log(probabilities)))
    return {
        "active_codes": int(np.count_nonzero(counts)),
        "unigram_entropy": unigram_entropy,
        "unigram_perplexity": math.exp(unigram_entropy),
        "bigram_cond_entropy": entropy,
        "bigram_cond_perplexity": math.exp(entropy) if entropy is not None else None,
        "same_transition_rate": float(np.mean(previous == following)) if len(previous) else None,
        "mean_sequence_length": float(lengths.mean()),
        "num_sequences": int(len(lengths)),
        "total_tokens": int(len(ids)),
        "total_bigrams": int(len(previous)),
    }


def token_metrics(sequences):
    """Describe token streams; transition statistics are None without pairs."""
    if not sequences:
        raise ValueError("at least one nonempty sequence is required")
    sequences = [token_ids(seq) for seq in sequences]
    lengths = np.array([len(seq) for seq in sequences], dtype=np.int64)
    ids = np.concatenate(sequences)
    valid = np.ones(len(ids) - 1, dtype=bool)
    valid[np.cumsum(lengths)[:-1] - 1] = False
    return _token_metrics(ids, lengths, valid)


class TokenEvaluator:
    """Reuse reset-masked histories, evaluating one candidate at a time.

    Histories are small integer digits. Pair counts stay sparse: a dense
    vocabulary-squared histogram would require more than 160 million bins.
    """

    def __init__(self, sequences, reset_period=32):
        self.reset_period = _positive_integer(reset_period, "reset_period")
        if not sequences:
            raise ValueError("at least one nonempty sequence is required")
        codes = [ids_to_codes(seq).astype(np.int8) for seq in sequences]
        self.lengths = np.array([len(seq) for seq in codes], dtype=np.int64)
        if not np.any(self.lengths > 1):
            raise ValueError("at least one within-utterance transition is required")
        self.absolute = np.concatenate(codes)
        starts = np.cumsum(np.r_[0, self.lengths[:-1]])
        self.shifted = [np.zeros_like(self.absolute) for _ in range(2)]
        self.valid_transition = np.ones(len(self.absolute) - 1, dtype=bool)
        self.valid_transition[starts[1:] - 1] = False
        for start, length in zip(starts, self.lengths):
            end = start + length
            positions = np.arange(length) % self.reset_period
            for lag, shifted in enumerate(self.shifted, start=1):
                if length > lag:
                    shifted[start + lag:end] = self.absolute[start:end - lag]
                shifted[start:end][positions < lag] = 0
        self.evaluations = 0

    def _digit(self, axis, pair):
        first, second = map(int, pair)
        return (self.absolute[:, axis] - first * self.shifted[0][:, axis]
                - second * self.shifted[1][:, axis]) % int(LEVELS[axis])

    def _ids(self, coefficients):
        ids = np.zeros(len(self.absolute), dtype=np.int64)
        for axis, pair in enumerate(coefficients):
            ids += self._digit(axis, pair).astype(np.int64) * BASIS[axis]
        return ids

    def _metrics(self, ids):
        self.evaluations += 1
        return _token_metrics(ids, self.lengths, self.valid_transition)

    def metrics(self, coefficients):
        return self._metrics(self._ids(_coefficients(coefficients)))


def fit_ar(sequences, reset_period=32, coordinate_passes=2):
    """Fit one shared seed, then optimize axes against the joint token score.

    All selection uses the supplied training sequences. An improvement must
    exceed rounding noise; equal scores retain the incumbent coefficients.
    """
    coordinate_passes = _positive_integer(coordinate_passes, "coordinate_passes")
    evaluator = TokenEvaluator(sequences, reset_period)
    coefficients = np.zeros((5, 2), dtype=np.int64)
    ids = evaluator._ids(coefficients)
    baseline = best = evaluator._metrics(ids)
    LOGGER.info("AR shared search: %d sequences, %d tokens, baseline entropy %.6f",
                len(evaluator.lengths), len(ids), baseline["bigram_cond_entropy"])
    seen = {tuple(coefficients.flat)}
    for pair in product(range(-8, 9), repeat=2):
        candidate = _coefficients(np.tile(pair, (5, 1)))
        signature = tuple(candidate.flat)
        if signature in seen:
            continue
        seen.add(signature)
        candidate_ids = evaluator._ids(candidate)
        metrics = evaluator._metrics(candidate_ids)
        if metrics["bigram_cond_entropy"] < best["bigram_cond_entropy"] - 1e-12:
            coefficients, ids, best = candidate, candidate_ids, metrics
    shared = {"coefficients": coefficients.tolist(), "metrics": best}
    LOGGER.info("AR shared search complete: entropy %.6f, %d evaluations",
                best["bigram_cond_entropy"], evaluator.evaluations)
    history = []
    for pass_index in range(coordinate_passes):
        changed = False
        for axis, level in enumerate(LEVELS):
            incumbent_pair = coefficients[axis].copy()
            incumbent_digit = evaluator._digit(axis, incumbent_pair)
            next_pair, next_ids, next_metrics = incumbent_pair, ids, best
            for pair in product(range(int(level)), repeat=2):
                if np.array_equal(pair, incumbent_pair):
                    continue
                difference = evaluator._digit(axis, pair).astype(np.int64) - incumbent_digit
                candidate_ids = ids + difference * BASIS[axis]
                metrics = evaluator._metrics(candidate_ids)
                if metrics["bigram_cond_entropy"] < next_metrics["bigram_cond_entropy"] - 1e-12:
                    next_pair, next_ids, next_metrics = pair, candidate_ids, metrics
            if not np.array_equal(next_pair, incumbent_pair):
                changed = True
            coefficients[axis] = next_pair
            ids, best = next_ids, next_metrics
            history.append({
                "pass": pass_index + 1, "axis": axis,
                "coefficients": coefficients[axis].tolist(),
                "bigram_cond_entropy": best["bigram_cond_entropy"],
            })
            LOGGER.info("AR pass %d axis %d: coefficients %s, entropy %.6f, %d evaluations",
                        pass_index + 1, axis, coefficients[axis].tolist(),
                        best["bigram_cond_entropy"], evaluator.evaluations)
        if not changed:
            break
    return {
        "coefficients": coefficients.tolist(), "baseline": baseline,
        "shared": shared, "metrics": best, "history": history,
        "evaluations": evaluator.evaluations,
    }
