"""Fast Kanade GRU contract checks; run with python."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from datasets import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from token_transforms.tables import DEFAULT_TABLE_ROOT, DoseTransform
from evaluation.gru.gru import KanadeGRU
from evaluation.gru.run_kanade_gru import load_sequences, split_train_dev


class KanadeGRUTest(unittest.TestCase):
    def test_masked_loss_and_five_axis_model(self):
        ids = torch.tensor([[0, 1, 2, 3], [12799, 100, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.float32)
        for mode in ('flat', 'fact'):
            with self.subTest(mode=mode):
                model = KanadeGRU(mode)
                full_nll, count = model(ids, mask)
                first_nll, first_count = model(ids[:1], mask[:1])
                second_nll, second_count = model(ids[1:2, :2], mask[1:2, :2])
                self.assertEqual(count.item(), 4)
                self.assertEqual(first_count.item() + second_count.item(), 4)
                self.assertTrue(torch.allclose(full_nll, first_nll + second_nll, atol=1e-4))
                self.assertTrue(torch.isfinite(full_nll))

    def test_split_is_seeded_and_disjoint(self):
        seqs = [np.array([i, i + 1], dtype=np.int64) for i in range(12)]
        tr, dv = split_train_dev(seqs, dev_count=3, seed=42)
        tr2, dv2 = split_train_dev(seqs, dev_count=3, seed=42)
        self.assertEqual([int(s[0]) for s in tr], [int(s[0]) for s in tr2])
        self.assertEqual([int(s[0]) for s in dv], [int(s[0]) for s in dv2])
        self.assertEqual(len(tr), 9)
        self.assertEqual(len(dv), 3)
        self.assertEqual({int(s[0]) for s in tr} & {int(s[0]) for s in dv}, set())

    def test_hf_loader_and_kanade_table(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'train'
            Dataset.from_dict({'text': ['a', 'b'], 'local_tokens': [[0, 12799], [8, 7, 1]]}).save_to_disk(str(path))
            seqs = load_sequences(path, limit=1)
            self.assertEqual(len(seqs), 1)
            np.testing.assert_array_equal(seqs[0], [0, 12799])
            table = DoseTransform('d1').transform
            np.testing.assert_array_equal(table.inverse(table.forward(seqs[0])), seqs[0])
            bad = Path(temp) / 'bad'
            Dataset.from_dict({'local_tokens': [[12800, 0]]}).save_to_disk(str(bad))
            with self.assertRaises(ValueError):
                load_sequences(bad, limit=1)

    def test_runner_json(self):
        rng = np.random.default_rng(17)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, count in (('train', 10), ('heldout', 3)):
                seqs = [rng.integers(0, 12800, size=6).tolist() for _ in range(count)]
                Dataset.from_dict({'local_tokens': seqs}).save_to_disk(str(root / name))
            tables = root / 'tables'
            tables.mkdir()
            (tables / 'manifest.json').write_bytes((DEFAULT_TABLE_ROOT / 'manifest.json').read_bytes())
            for condition in ('d1', 'static'):
                (tables / f'{condition}.json').write_bytes(
                    (DEFAULT_TABLE_ROOT / f'{condition}.json').read_bytes())
            out = root / 'kanade_gru_results.json'
            cmd = [sys.executable, '-m', 'evaluation.gru.run_kanade_gru',
                   '--train-data', str(root / 'train'), '--heldout-data', str(root / 'heldout'),
                   '--table-dir', str(tables),
                   '--train-limit', '10', '--dev-count', '2', '--heldout-limit', '3',
                   '--epochs', '1', '--conditions', 'd0,d1,static', '--modes', 'flat,fact',
                   '--device', 'cpu', '--out', str(out)]
            env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, check=True, capture_output=True, text=True)
            result = json.loads(out.read_text(encoding='utf-8'))
            self.assertEqual(result['data'], {'train': 8, 'dev': 2, 'heldout': 3})
            self.assertEqual(result['levels'], [8, 8, 8, 5, 5])
            self.assertEqual(result['vocab_size'], 12800)
            self.assertEqual(set(result['results']), {'d0', 'd1', 'static'})
            for entry in result['results'].values():
                self.assertTrue(math.isfinite(entry['gru_flat']['held_nll']))
                self.assertTrue(math.isfinite(entry['gru_fact']['held_nll']))
                self.assertGreater(entry['heldout_ppl2_plugin'], 0)


if __name__ == '__main__':
    unittest.main()
