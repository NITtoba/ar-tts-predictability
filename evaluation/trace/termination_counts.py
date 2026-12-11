"""Count missing audio end tokens and unreached EOS independently."""

import argparse
import csv
from pathlib import Path

from .. import CONDITIONS, RUNS, SAMPLES_PER_RUN, REPRO_RESULTS
from .trace_data import TRACE_ROOT, first_end_step, iter_traces


def summarize_termination(traces):
    counts = {condition: [0, 0, 0] for condition in CONDITIONS}
    ids_by_run = {run: set() for run in RUNS}
    for record in traces:
        ids_by_run[record["run"]].add(record["sample_id"])
        row = counts[record["condition"]]
        row[0] += 1
        row[1] += first_end_step(record) is None
        row[2] += record["token_trace"]["finish_reason"] != "eos"

    reference = ids_by_run[RUNS[0]]
    if len(reference) != SAMPLES_PER_RUN or any(
        ids != reference for ids in ids_by_run.values()
    ):
        raise ValueError("Termination counts require all 21 runs with the same 100 samples")

    rows = [(condition, *counts[condition]) for condition in CONDITIONS]
    return rows + [("total", *(sum(values) for values in zip(*counts.values())))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", type=Path, default=TRACE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=REPRO_RESULTS / "end_semantic")
    args = parser.parse_args()
    rows = summarize_termination(iter_traces(args.trace_root))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "termination_counts.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "n_total", "audio_unfinished_count", "eos_unreached_count"))
        writer.writerows(rows)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
