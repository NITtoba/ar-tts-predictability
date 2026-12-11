#!/usr/bin/env python3
"""Analyze end_semantic probabilities at audio-section positions."""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

from .. import REPRO_RESULTS, CONDITIONS
from .trace_data import TRACE_ROOT, iter_traces, expected_lengths, first_end_step


def _new_condition() -> dict:
    return {
        "n_completed": 0, "audio_unfinished_count": 0, "overrun": 0, "ratios": [],
        "p_end_at_audio_end": [],
        "opportunity": {"normal": [], "overrun": []},
    }


def analyze_hazard(traces, expected: dict[tuple[str, str], float]) -> dict[str, dict]:
    """Measure completed audio only, independently of whether EOS was reached."""
    result = {condition: _new_condition() for condition in CONDITIONS}
    for record in traces:
        output = result[record["condition"]]
        end_step = first_end_step(record)
        if end_step is None:
            output["audio_unfinished_count"] += 1
            continue
        key = (record["subset"], record["stem"])
        length = expected[key]
        if length <= 0:
            raise ValueError(f"Nonpositive D0 expected length for {key}")
        sem = record["semantic_trace"]
        n = len(sem)
        if n != record["n_semantic_tokens"] or not n:
            raise ValueError(f"Invalid semantic length: {record['run']}/{record['sample_id']}")
        overrun = n > 1.5 * length
        output["n_completed"] += 1
        output["overrun"] += overrun
        output["ratios"].append(n / length)
        # Generation step 0 predicts start_semantic; steps 1..n predict audio.
        # Step n+1 predicts the first end_semantic. Later tokens are not audio.
        step_probs = record["token_trace"]["p_end_semantic_model"]
        output["p_end_at_audio_end"].append(float(step_probs[end_step]))
        last_step = min(end_step, math.floor(1.3 * length) + 1)
        opportunity = step_probs[1:last_step + 1]
        kind = "overrun" if overrun else "normal"
        output["opportunity"][kind].append(max(opportunity))
    return result


def write_outputs(result: dict[str, dict], out_dir: Path) -> None:
    """Write audio length and end probability statistics for Table 4 and supplementary results."""
    import csv

    out_dir.mkdir(parents=True, exist_ok=True)
    conditions = list(CONDITIONS)
    if not any(result[condition]["n_completed"] for condition in conditions):
        raise ValueError("No completed audio traces")
    with (out_dir / "table6.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "n_completed", "audio_unfinished_count",
                         "overrun_rate", "length_ratio_p90",
                         "normal_max_p_end_semantic_median", "overrun_max_p_end_semantic_median",
                         "audio_end_p_end_semantic_median"))
        for condition in conditions:
            data = result[condition]
            ratios = sorted(data["ratios"])
            median = lambda values: statistics.median(values) if values else ""
            writer.writerow((condition, data["n_completed"], data["audio_unfinished_count"],
                             data["overrun"] / data["n_completed"] if ratios else "",
                             ratios[int(.9 * (len(ratios) - 1))] if ratios else "",
                             median(data["opportunity"]["normal"]),
                             median(data["opportunity"]["overrun"]),
                             median(data["p_end_at_audio_end"])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", type=Path, default=TRACE_ROOT)
    parser.add_argument("--out-dir", type=Path, default=REPRO_RESULTS / "end_semantic")
    args = parser.parse_args()
    expected = expected_lengths(iter_traces(args.trace_root), strict=True)
    result = analyze_hazard(iter_traces(args.trace_root), expected)
    write_outputs(result, args.out_dir)
    print(f"Saved table6.csv -> {args.out_dir}")


if __name__ == "__main__":
    main()
