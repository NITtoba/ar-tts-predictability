"""Classify J-HARD ASR output and calculate FFR for each training run."""

import argparse
import statistics
from collections import defaultdict
import csv
from pathlib import Path
from math import sqrt

from .. import CONDITIONS, FLAGS, RESULT_ROOT, REPRO_RESULTS, RUNS, SUBSETS, SAMPLES_PER_RUN, SAMPLES_PER_SUBSET
from .asr import choose_hypothesis, iter_asr
from .taxonomy_v2_frozen import decompose_v2


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"no rows for {path}")
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify_all(result_root=RESULT_ROOT):
    rows = []
    for run, subset, record in iter_asr(result_root):
        reference, hypothesis, engine, cer = choose_hypothesis(record)
        flags = decompose_v2(reference, hypothesis)
        condition, seed = run.removeprefix("pre-trained_").rsplit("_", 1)
        rows.append({
            "run": run, "cond": condition, "seed": seed, "subset": subset,
            "stem": Path(record["file_name"]).stem,
            "engine": engine, "cer": cer,
            **{name: int(flags[name]) for name in FLAGS},
            "failure": int(any(flags.values())),
        })
    return rows


def summarize_runs(rows):
    by_run = defaultdict(list)
    for row in rows:
        by_run[row["run"]].append(row)

    summary = []
    for run in RUNS:
        items = by_run[run]
        if len(items) != SAMPLES_PER_RUN:
            raise ValueError(f"{run}: expected {SAMPLES_PER_RUN} results, got {len(items)}")
        for subset in SUBSETS:
            count = sum(row["subset"] == subset for row in items)
            if count != SAMPLES_PER_SUBSET:
                raise ValueError(f"{run}/{subset}: expected {SAMPLES_PER_SUBSET}, got {count}")
        if len({(row["subset"], row["stem"]) for row in items}) != len(items):
            raise ValueError(f"{run}: duplicate input texts")
        condition, seed = run.removeprefix("pre-trained_").rsplit("_", 1)
        summary.append({
            "run": run, "cond": condition, "seed": seed, "n": len(items),
            "ffr": 1 - statistics.mean(row["failure"] for row in items),
            **{f"ffr_{subset}": 1 - statistics.mean(
                row["failure"] for row in items if row["subset"] == subset
            ) for subset in SUBSETS},
            **{f"rate_{flag}": statistics.mean(row[flag] for row in items) for flag in FLAGS},
        })
    return summary


def welch_ci(a, b):
    """Mean difference and 95% Welch interval for independent run-level values."""
    from scipy.stats import t

    difference = statistics.mean(a) - statistics.mean(b)
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    se = sqrt(va + vb)
    if se == 0:
        return difference, difference, difference
    denominator = va * va / (len(a) - 1) + vb * vb / (len(b) - 1)
    dof = (va + vb) ** 2 / denominator
    margin = t.ppf(.975, dof) * se
    return difference, difference - margin, difference + margin


def summarize_conditions(runs):
    by_condition = defaultdict(list)
    for row in runs:
        by_condition[row["cond"]].append(row["ffr"])
    reference = by_condition["d0"]
    result = []
    for condition in CONDITIONS:
        values = by_condition[condition]
        if len(values) != 3:
            raise ValueError(f"{condition}: expected three seeds")
        diff, lo, hi = (0.0, None, None) if condition == "d0" else welch_ci(values, reference)
        result.append({
            "cond": condition,
            "ffr_mean": statistics.mean(values),
            "ffr_sd": statistics.stdev(values),
            "delta_ffr_vs_d0": diff,
            "ci95_low": lo,
            "ci95_high": hi,
        })
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=REPRO_RESULTS / "ffr")
    args = parser.parse_args(argv)

    utterances = classify_all(args.result_root)
    runs = summarize_runs(utterances)
    conditions = summarize_conditions(runs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "utterance_flags.csv", utterances)
    write_csv(args.out_dir / "run_ffr.csv", runs)
    write_csv(args.out_dir / "condition_ffr.csv", conditions)
    print(f"{len(utterances)} utterances, {len(runs)} runs -> {args.out_dir}")


if __name__ == "__main__":
    main()
