#!/usr/bin/env python3
"""KanadeでエンコードしたEmiliaのheld-out splitを作る。

分割方針:
  - 発話 ID・話者 ID が残っていないので、発話単位のランダム抽出（seed 固定）で約 1% を held-out にする。
  - 抽出した発話のうち、正規化したテキストがデータ全体で 2 回以上出てくるもの（学習側に同じ文がある）は held-out から外して学習側に戻す。
  - D0（変換なし）の行番号で held-out を決め、作業2で分割済みの D0 から各 dose を生成する。

使い方:
  python -m data_preparation.make_emilia_heldout \
      --base ./tts-dataset_emilia \
      --out-root ./emilia_split_v1

  出力（--out-root の下）:
    heldout_indices.npy            held-out の行番号（昇順、int64）
    split_manifest.json            seed・件数・SHA256
    d0/train, d0/heldout           D0 の学習用・held-out 用データセット（save_to_disk）

  dose データセットは分割済みの d0/train と d0/heldout から make_dose_dataset.py で生成する。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_from_disk

SEED = 20261008
FRACTION = 0.01
TEXT_COLUMN = "text"


def normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def text_key(text: str) -> bytes:
    return hashlib.md5(normalize(text).encode("utf-8")).digest()


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="D0（変換なし）の Emilia データセット")
    ap.add_argument("--split", default="train", help="DatasetDictから読み込むsplit")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--fraction", type=float, default=FRACTION)
    ap.add_argument("--num-proc", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out_root)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではない（既存の split は上書きしない）")
    out.mkdir(parents=True, exist_ok=True)

    base = load_from_disk(args.base)
    source_split = None
    if isinstance(base, DatasetDict):
        base = base[args.split]
        source_split = args.split
    n = len(base)
    print(f"base rows: {n}", flush=True)

    keys = [text_key(t) for t in base[TEXT_COLUMN]]
    counts = Counter(keys)
    rng = np.random.default_rng(args.seed)
    n_draw = int(round(args.fraction * n))
    drawn = rng.permutation(n)[:n_draw]
    held = np.sort(np.asarray([i for i in drawn if counts[keys[i]] == 1], dtype=np.int64))
    n_dup = n_draw - len(held)
    print(f"drawn {n_draw}, removed (text also elsewhere) {n_dup}, held-out {len(held)}", flush=True)

    held_set = set(held.tolist())
    train_keys = {keys[i] for i in range(n) if i not in held_set}
    leak = sum(keys[i] in train_keys for i in held)
    if leak:
        raise SystemExit(f"held-out のテキストが学習側に {leak} 件ある")

    idx_path = out / "heldout_indices.npy"
    np.save(idx_path, held)

    train_mask = np.ones(n, dtype=bool)
    train_mask[held] = False
    train_indices = np.flatnonzero(train_mask)
    base.select(train_indices).save_to_disk(str(out / "d0" / "train"), num_proc=args.num_proc)
    base.select(held).save_to_disk(str(out / "d0" / "heldout"), num_proc=args.num_proc)
    datasets = {
        "d0": {
            "rows": n,
            "path": args.base,
            "split": source_split,
            "train_rows": int(len(train_indices)),
            "heldout_rows": int(len(held)),
        }
    }

    manifest = {
        "protocol": "emilia_heldout_v1",
        "created_by_script": "make_emilia_heldout.py",
        "seed": args.seed,
        "fraction": args.fraction,
        "text_column": TEXT_COLUMN,
        "text_normalization": "NFKC + remove all whitespace",
        "base_rows": n,
        "drawn": n_draw,
        "removed_duplicate_text": n_dup,
        "heldout_rows": int(len(held)),
        "heldout_indices_sha256": sha256_of(idx_path),
        "heldout_text_md5_sha256": hashlib.sha256(b"".join(keys[i] for i in held)).hexdigest(),
        "datasets": datasets,
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "datasets"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
