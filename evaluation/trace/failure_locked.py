#!/usr/bin/env python3
"""Analyze failure onsets from ASR, alignment, and model traces."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import REPRO_RESULTS, RESULTS_ROOT, CONDITIONS, FLAGS, RUNS, SAMPLES_PER_RUN
from .trace_data import TRACE_ROOT, iter_traces, expected_lengths

FRAME_HZ = 25.0


def _jsonl_by_file(path: Path) -> dict[str, dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["file"]
            if key in rows:
                raise ValueError(f"duplicate file in {path}: {key}")
            rows[key] = row
    if not rows:
        raise ValueError(f"empty alignment file: {path}")
    return rows


def _same_keys(left: dict, right: dict, left_name: str, right_name: str) -> None:
    if left.keys() != right.keys():
        missing = sorted(left.keys() - right.keys())
        extra = sorted(right.keys() - left.keys())
        raise ValueError(f"{right_name} differs from {left_name}: missing={missing[:3]} ({len(missing)}), "
                         f"extra={extra[:3]} ({len(extra)})")


def load_all(out_dir: Path = RESULTS_ROOT / "failure_onset", trace_root: Path = TRACE_ROOT,
             runs: tuple[str, ...] | None = None) -> list[dict]:
    """Join exactly matching ASR, MMS_FA and generated-token records."""
    ai = _jsonl_by_file(out_dir / "align_input.jsonl")
    ct = _jsonl_by_file(out_dir / "char_times.jsonl")
    if runs is not None:
        prefixes = tuple(f"{run}/" for run in runs)
        ai = {key: row for key, row in ai.items() if key.startswith(prefixes)}
        ct = {key: row for key, row in ct.items() if key.startswith(prefixes)}
    _same_keys(ai, ct, "align_input.jsonl", "char_times.jsonl")
    if runs is None and len(ai) != len(RUNS) * SAMPLES_PER_RUN:
        raise ValueError("unexpected number of alignment inputs")
    rows = []
    seen = set()
    for trace in iter_traces(trace_root, runs=runs):
        key = f"{trace['run']}/{trace['sample_id']}.wav"
        if key in seen:
            raise ValueError(f"duplicate trace: {key}")
        if key not in ai:
            raise ValueError(f"inference trace has no ASR alignment input: {key}")
        seen.add(key)
        a, c = ai[key], ct[key]
        # EOS missing is not an audio failure if end_semantic was generated.
        if trace["audio_status"] != "ok":
            continue
        if trace["condition"] != a["cond"]:
            raise ValueError(f"condition differs between ASR and trace: {key}")
        if c["duration"] is not None and abs(c["duration"] - trace["audio_duration_seconds"]) > 0.04:
            raise ValueError(f"audio duration differs between MMS_FA and trace: {key}")
        semantic = trace["semantic_trace"]
        if not semantic or len(semantic) != trace["n_semantic_tokens"]:
            raise ValueError(f"invalid semantic trace length: {key}")
        if len(c["spans"]) != len(a["hyp"]):
            raise ValueError(f"character span count differs from ASR hyp: {key}")
        surprisal = np.asarray([step["surprisal_model_nats"] for step in semantic], dtype=np.float32)
        p_end = np.asarray([step["p_end_semantic_model"] for step in semantic], dtype=np.float32)
        if not (np.isfinite(surprisal).all() and np.isfinite(p_end).all()):
            raise ValueError(f"nonfinite trace values: {key}")
        if ((p_end < 0) | (p_end > 1)).any():
            raise ValueError(f"invalid P(end_semantic) values: {key}")
        rows.append(dict(
            cond=a["cond"], subset=a["subset"], stem=a["stem"], n_sem=len(semantic),
            s=surprisal, p_end=p_end, spans=c["spans"], align_error=c.get("error"),
            clean_end_hyp=a["clean_end_hyp"],
            omission_pos=a["omission_hyp_pos"],
            flags={name: bool(a[name]) for name in FLAGS},
        ))
    missing = ai.keys() - seen
    if missing:
        raise ValueError(f"inference traces missing {len(missing)} ASR alignment inputs: {sorted(missing)[:3]}")
    return rows


def onset_index(row: dict) -> tuple[int | None, str | None]:
    """Return the nearest 25 Hz semantic index at a localized failure onset."""
    flags = row["flags"]
    if not any(flags.values()):
        return None, None
    spans = row["spans"]
    if row.get("align_error") or not spans or not any(span is not None for span in spans):
        return None, None

    def preceding_end(index: int) -> float | None:
        for pos in range(min(index, len(spans) - 1), -1, -1):
            if spans[pos] is not None:
                return float(spans[pos][1])
        return None

    if flags["premature"] or flags["collapse"]:
        end = row["clean_end_hyp"]
        if not end:
            return 0, "drift_from_start"
        time = preceding_end(end - 1)
        return (round(time * FRAME_HZ), "drift") if time is not None else (None, None)
    if flags["omission"] and row["omission_pos"]:
        pos = row["omission_pos"][0]["hyp_pos"]
        if not pos:
            return 0, "omission_from_start"
        time = preceding_end(pos - 1)
        return (round(time * FRAME_HZ), "omission") if time is not None else (None, None)
    return None, None


def collect_events(rows: list[dict], expected_length: dict[tuple[str, str], float]) -> dict[str, list[dict]]:
    events = defaultdict(list)
    for row in rows:
        k, kind = onset_index(row)
        if k is None:
            continue
        text = (row["subset"], row["stem"])
        if text not in expected_length:
            raise ValueError(f"D0 reference length missing for {text}")
        k = max(0, min(k, row["n_sem"] - 1))
        events[row["cond"]].append(dict(
            k=k, kind=kind, tau=k / expected_length[text],
        ))
    return events


def write_summary(events: dict[str, list[dict]], out_dir: Path) -> None:
    """Paper Table 4: premature termination/collapse onset, excluding omission."""
    import csv

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for condition in CONDITIONS:
        drift = [e for e in events[condition] if e["kind"].startswith("drift")]
        tau = [event["tau"] for event in drift]
        rows.append({
            "condition": condition,
            "onset_count": len(tau),
            "onset_tau_median": statistics.median(tau) if tau else "",
            "onset_before_0_9_rate": sum(value < 0.9 for value in tau) / len(tau) if tau else "",
        })
    with (out_dir / "table5.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", type=Path, default=TRACE_ROOT)
    parser.add_argument("--input-dir", type=Path, default=RESULTS_ROOT / "failure_onset")
    parser.add_argument("--out-dir", type=Path, default=REPRO_RESULTS / "failure_onset")
    args = parser.parse_args(argv)
    rows = load_all(args.input_dir, args.trace_root)
    if not rows:
        raise ValueError("no audio with usable alignment")
    expected = expected_lengths(iter_traces(args.trace_root), strict=True)
    events = collect_events(rows, expected)
    write_summary(events, args.out_dir)
    print(f"Saved table5.csv -> {args.out_dir}")


if __name__ == "__main__":
    main()
