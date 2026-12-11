"""EIR checks against analytic responses and the agreed validation design."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from datasets import Dataset

from token_transforms.core import CODEBOOK_SIZE, LEVELS, codes_to_ids, ids_to_codes, residual_codes
from evaluation.eir.eir import Injection, evaluate, inject_token, make_injections, measure_response
from evaluation.eir.transforms import ResidualTransform, load_experiment

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'evaluation/eir/experiment.json'


def axis0_transform(a=0, b=0, reset=None):
    coefficients = np.zeros((5, 2), dtype=np.int64)
    coefficients[0] = [a, b]
    return ResidualTransform(coefficients, (0,), reset)


class EIRTest(unittest.TestCase):
    def test_all_ids_and_full_transform_grid(self):
        ids = np.arange(CODEBOOK_SIZE, dtype=np.int64)
        np.testing.assert_array_equal(codes_to_ids(ids_to_codes(ids)), ids)
        config, variants = load_experiment(CONFIG)
        self.assertEqual(config['reset_periods'], [None, 16, 32, 64])
        self.assertEqual(len(variants), 21)
        self.assertEqual(len({variant.identifier for variant in variants}), 21)
        rng = np.random.default_rng(42)
        ids = rng.integers(CODEBOOK_SIZE, size=137)
        for transform in variants:
            with self.subTest(variant=transform.identifier):
                encoded = transform.encode(ids)
                np.testing.assert_array_equal(transform.decode(encoded), ids)
                # Independent comparison with the project's coordinate transform.
                period = transform.reset_period or len(ids)
                expected = codes_to_ids(residual_codes(ids_to_codes(ids), transform.coefficients, period))
                np.testing.assert_array_equal(encoded, expected)
                if transform.reset_period is not None:
                    np.testing.assert_array_equal(encoded[::period], ids[::period])

    def test_only_one_encoded_token_changes_and_b_initial_errors_match(self):
        _, variants = load_experiment(CONFIG)
        ids = np.random.default_rng(21).integers(CODEBOOK_SIZE, size=170)
        for transform in variants:
            encoded = transform.encode(ids)
            for mode, value in (('A', 100), ('B', 0), ('B', 4)):
                injection = Injection(0, 31, value)
                changed, before, after = inject_token(ids, transform, injection, mode)
                self.assertNotEqual(before, after)
                np.testing.assert_array_equal(np.flatnonzero(changed != encoded), [31])
                response = measure_response(ids, transform, injection, mode, 100)
                if mode == 'B':
                    expected = [0] * 5
                    expected[value] = 1
                    self.assertEqual(response['initial_codec_error'], expected)

    def test_raw_history_recovery_and_temporary_match(self):
        ids = np.zeros(100, dtype=np.int64)
        injection = Injection(0, 0, 0)
        response = measure_response(ids, axis0_transform(a=2), injection, 'B', 10)
        self.assertEqual(response['hamming'][:5], [1, 1, 1, 0, 0])
        self.assertEqual(response['l_rec'], 4)
        response = measure_response(ids, axis0_transform(b=1), injection, 'B', 10)
        self.assertEqual(response['hamming'][:5], [1, 0, 1, 0, 1])
        self.assertIsNone(response['l_rec'])
        response = measure_response(ids, axis0_transform(b=1, reset=16), injection, 'B', 20)
        self.assertEqual(response['l_rec'], 16)
        self.assertTrue(response['next_block_unchanged'])
        # Coefficients equal to the axis level normalize to zero.
        response = measure_response(ids, axis0_transform(a=8, b=8), injection, 'B', 10)
        self.assertEqual(response['l_rec'], 1)

    def test_inactive_axis_and_identity_do_not_propagate(self):
        ids = np.zeros(90, dtype=np.int64)
        _, variants = load_experiment(CONFIG)
        for transform in (variants[0], variants[1]):
            response = measure_response(ids, transform, Injection(0, 2, 0), 'B', 70)
            self.assertEqual(response['hamming'][0], 1)
            self.assertEqual(sum(response['hamming'][1:]), 0)
            self.assertEqual(response['l_rec'], 1)
        for mode in ('A', 'B'):
            response = measure_response(ids, variants[0], Injection(0, 5, 2), mode, 70)
            self.assertEqual(response['l_rec'], 1)

    def test_reset_before_at_and_after_boundary(self):
        ids = np.random.default_rng(32).integers(CODEBOOK_SIZE, size=260)
        for period in (16, 32, 64):
            transform = axis0_transform(a=1, b=1, reset=period)
            for position in (0, 1, period - 1, period, period + 1, 2 * period - 1):
                with self.subTest(period=period, position=position):
                    response = measure_response(ids, transform, Injection(0, position, 0), 'B', 80)
                    self.assertLessEqual(response['l_rec'], period - position % period)
                    self.assertTrue(response['next_block_unchanged'])
                    self.assertFalse(any(response['hamming'][period - position % period:]))

    def test_truncation_and_censoring_are_separate_from_recovery(self):
        short = np.zeros(8, dtype=np.int64)
        transform = axis0_transform(a=1)
        injection = Injection(0, 3, 0)
        response = measure_response(short, transform, injection, 'B', 10)
        self.assertEqual(response['observed_end_lag'], 4)
        self.assertEqual(response['censor_reason'], 'sequence_end')
        self.assertIsNone(response['l_rec'])
        summary = evaluate([short], transform, [injection], 'B', 10)
        self.assertEqual(summary['curve_counts'], [1] * 5 + [0] * 6)
        self.assertEqual(summary['mean_hamming_curve'], [1] * 5 + [None] * 6)
        self.assertEqual(summary['censored_count'], 1)
        self.assertIsNone(summary['mean_l_rec_recovered'])
        long = np.zeros(80, dtype=np.int64)
        response = measure_response(long, transform, Injection(0, 3, 0), 'B', 2)
        self.assertEqual(response['censor_reason'], 'horizon')
        reset = axis0_transform(a=1, reset=64)
        response = measure_response(short, reset, injection, 'B', 10)
        self.assertIsNone(response['next_block_unchanged'])

    def test_sampling_keeps_original_window_policy_and_is_reproducible(self):
        sequences = [np.zeros(length, dtype=np.int64) for length in (3, 7, 8, 9, 137)]
        for mode in ('A', 'B'):
            plan = make_injections(sequences, mode, 100, 42)
            self.assertEqual(plan, make_injections(sequences, mode, 100, 42))
            self.assertLess(len(plan), 100)
            self.assertTrue(any(len(sequences[item.sequence_index]) < 101 for item in plan))
            for item in plan:
                length = len(sequences[item.sequence_index])
                self.assertGreaterEqual(length, 8)
                self.assertGreaterEqual(item.position, 2)
                self.assertLess(item.position, length - 4)
        with self.assertRaises(ValueError):
            make_injections(sequences[:2], 'A', 10, 42)

    def test_invalid_experiment_is_rejected(self):
        config, _ = load_experiment(CONFIG)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'invalid.json'
            for field, invalid in (('axis_scopes', [[5]]), ('axis_scopes', [[0], [0]]),
                                   ('reset_periods', [None, 0]), ('reset_periods', [32, 32])):
                path.write_text(json.dumps({**config, field: invalid}))
                with self.assertRaises(ValueError):
                    load_experiment(path)

    def test_hf_cli_runs_scope_reset_grid_without_dose_tables(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(4)
            Dataset.from_dict({'text': ['a', 'b', 'c'],
                               'local_tokens': [rng.integers(CODEBOOK_SIZE, size=n).tolist()
                                                for n in (7, 80, 148)]}).save_to_disk(str(root / 'data'))
            output = root / 'results.json'
            command = [sys.executable, '-m', 'evaluation.eir.run_kanade_eir',
                       '--data', str(root / 'data'), '--limit', '3',
                       '--n_injections', '10', '--horizon', '100', '--out', str(output)]
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
            result = json.loads(output.read_text())
            self.assertEqual(len(result['results']), 21)
            self.assertEqual(result['experiment']['reset_periods'], [None, 16, 32, 64])
            self.assertEqual(result['token_spec']['levels'], [8, 8, 8, 5, 5])
            self.assertTrue(result['sampling']['paired_across_variants'])
            for variant in result['results']:
                for mode in ('A', 'B'):
                    summary = variant[mode]
                    plan = result['injections'][mode]
                    self.assertEqual(summary['n'], len(plan))
                    self.assertEqual(summary['next_block_error_count'], 0)
                    for item, record in zip(plan, summary['records']):
                        if mode == 'B':
                            expected = [0] * 5
                            expected[item['value']] = 1
                            self.assertEqual(record['initial_codec_error'], expected)


if __name__ == '__main__':
    unittest.main()
