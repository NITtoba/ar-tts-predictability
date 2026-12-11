#!/usr/bin/env python3
"""Summarize premature/collapse onsets near 32-frame reset boundaries.

The zero-based onset index k corresponds to the one-based frame t = k + 1.
Boundary phases are therefore ((t - 1) % 32) in {30, 31, 0, 1}.
Onsets at index zero are excluded from the numerator and denominator.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .. import CONDITIONS, REPRO_RESULTS, RESULTS_ROOT
from .failure_locked import collect_events, load_all
from .trace_data import TRACE_ROOT, expected_lengths, iter_traces


def write_boundary_table(events: dict, path: Path) -> None:
    """Write counts and percentages for nonzero premature/collapse onsets."""
    counts = {}
    for condition in CONDITIONS:
        onsets = [event['k'] for event in events.get(condition, [])
                  if event['kind'] in ('drift', 'drift_from_start') and event['k'] > 0]
        near = sum(index % 32 in (30, 31, 0, 1) for index in onsets)
        percent = 100 * near / len(onsets) if onsets else None
        counts[condition] = (near, len(onsets), percent)

    baseline = counts['d0'][2]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('condition', 'boundary_count', 'onset_count',
                         'boundary_percent', 'difference_from_d0_pp'))
        for condition, (near, total, percent) in counts.items():
            difference = percent - baseline if percent is not None and baseline is not None else ''
            writer.writerow((condition, near, total, percent if percent is not None else '', difference))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-root', type=Path, default=TRACE_ROOT)
    parser.add_argument("--input-dir", type=Path, default=RESULTS_ROOT / "failure_onset")
    parser.add_argument('--out-dir', type=Path, default=REPRO_RESULTS / "failure_onset")
    args = parser.parse_args()
    rows = load_all(args.input_dir, args.trace_root)
    if not rows:
        raise ValueError('no audio with usable alignment')
    expected = expected_lengths(iter_traces(args.trace_root), strict=True)
    events = collect_events(rows, expected)
    path = args.out_dir / 'reset_boundary_table.csv'
    write_boundary_table(events, path)
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
