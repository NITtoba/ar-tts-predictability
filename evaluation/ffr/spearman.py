"""Condition-level Spearman correlation with exact two-sided permutation tests."""

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .. import CONDITIONS, RESULTS_ROOT, REPRO_RESULTS, RUNS, SAMPLES_PER_RUN
from ..nll.summaries import load_run_nll

FFR_DIR = RESULTS_ROOT / "ffr"


def exact_spearman(nll, ffr):
    """Enumerate all permutations of FFR, including ties with multiplicity."""
    n = len(nll)
    # Centered ranks multiplied by two are integers, even for tied ranks.
    x = (2 * rankdata(nll) - (n + 1)).astype(np.int64)
    y = (2 * rankdata(ffr) - (n + 1)).astype(np.int64)
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if denominator == 0:
        raise ValueError("Spearman correlation is undefined for constant ranks")
    observed = int(x @ y)
    total = extreme = 0
    for order in permutations(y):
        total += 1
        extreme += int(abs(x @ order) >= abs(observed))
    return {
        "n_conditions": n,
        "rho": float(observed / denominator),
        "p_value": extreme / total,
        "n_permutations": total,
        "n_extreme": extreme,
    }


def spearman_analysis(run_nll, ffr_dir=FFR_DIR):
    runs = pd.read_csv(ffr_dir / "run_ffr.csv", dtype={"seed": str})
    if (len(runs) != len(RUNS) or set(runs["run"]) != set(RUNS)
            or not (runs["run"] == "pre-trained_" + runs["cond"] + "_" + runs["seed"]).all()
            or not (runs["n"] == SAMPLES_PER_RUN).all()
            or not runs["ffr"].between(0, 1).all()):
        raise ValueError("Invalid run-level FFR data")
    runs["nll"] = runs["run"].map(run_nll)
    means = runs.groupby("cond")[["nll", "ffr"]].mean().loc[list(CONDITIONS)]

    def analyze(table):
        return {
            "conditions": table.index.tolist(),
            **exact_spearman(table["nll"], table["ffr"]),
        }

    return {
        "nll_metric": "primary_nll_micro",
        "aggregation": "mean across three training seeds",
        "alternative": "two-sided",
        "condition_means": means.reset_index().to_dict(orient="records"),
        "all_conditions": analyze(means),
        "without_d2": analyze(means.drop(index="d2")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nll-dir", type=Path, default=RESULTS_ROOT / "nll")
    parser.add_argument("--ffr-dir", type=Path, default=FFR_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPRO_RESULTS / "ffr")
    args = parser.parse_args()
    result = spearman_analysis(load_run_nll(args.nll_dir), args.ffr_dir)
    path = args.out_dir / "spearman.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
