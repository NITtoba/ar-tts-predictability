#!/usr/bin/env python3
"""Plot fixed-window failure-locked surprisal and variation across seeds."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .. import CONDITIONS, REPRO_RESULTS, RESULTS_ROOT, SEEDS
from .failure_locked import load_all, onset_index
from .trace_data import TRACE_ROOT, iter_traces

HALF_WINDOW = 20

for f in font_manager.fontManager.ttflist:
    if f.name == 'Noto Sans CJK JP':
        plt.rcParams['font.family'] = 'Noto Sans CJK JP'
        break

plt.rcParams['axes.unicode_minus'] = False

def attach_seeds(rows: list[dict], traces) -> list[dict]:
    """Attach the seed from each corresponding trace, preserving input rows."""
    usable = (trace for trace in traces if trace['audio_status'] == 'ok')
    result = []
    for row, trace in zip_longest(rows, usable):
        if row is None or trace is None:
            raise ValueError('alignment row and trace count mismatch')
        if (row['cond'], row['subset'], row['stem']) != (
                trace['condition'], trace['subset'], trace['stem']):
            raise ValueError('alignment row and trace order mismatch')
        result.append({**row, 'seed': trace['run'].rsplit('_', 1)[-1]})
    return result


def complete_window(values: np.ndarray, onset: int) -> np.ndarray | None:
    """Return the inclusive -20..+20 window, or None if incomplete."""
    start, stop = onset - HALF_WINDOW, onset + HALF_WINDOW + 1
    if start < 0 or stop > len(values):
        return None
    window = values[start:stop]
    return window if np.isfinite(window).all() else None


def collect_windows(rows: list[dict]) -> dict:
    controls = defaultdict(list)
    for row in rows:
        if not any(row['flags'].values()):
            controls[(row['cond'], row['subset'], row['stem'])].append(row)

    groups = {cond: {'failure': defaultdict(list), 'control': defaultdict(list)}
              for cond in CONDITIONS}
    for row in rows:
        onset, kind = onset_index(row)
        if kind != 'drift':
            continue
        onset = max(0, min(onset, row['n_sem'] - 1))
        window = complete_window(row['s'], onset)
        if window is None:
            continue
        group = groups[row['cond']]
        group['failure'][row['seed']].append(window)
        key = (row['cond'], row['subset'], row['stem'])
        for control in controls[key]:
            control_window = complete_window(control['s'], onset)
            if control_window is not None:
                # Group by the seed that generated the control, not the failure.
                group['control'][control['seed']].append(control_window)
    return groups


def seed_statistics(windows: dict) -> tuple:
    """Equally weight seed-level means; population SD across available seeds."""
    counts = {seed: len(windows[seed]) for seed in SEEDS if windows.get(seed)}
    if not counts:
        return None, None, counts
    seed_means = np.stack([np.mean(windows[seed], axis=0) for seed in counts])
    return np.mean(seed_means, axis=0), np.std(seed_means, axis=0, ddof=0), counts


def common_y_limits(groups: dict) -> tuple[float, float]:
    """Choose a common range covering all curves and their shaded bands."""
    lows, highs = [], []
    for group in groups.values():
        for windows in group.values():
            mean, std, counts = seed_statistics(windows)
            if mean is None:
                continue
            spread = std if len(counts) >= 2 else 0
            lows.append(float(np.min(mean - spread)))
            highs.append(float(np.max(mean + spread)))
    if not lows:
        return 0.0, 1.0
    lower, upper = min(lows), max(highs)
    margin = (upper - lower) * 0.05 or 0.5
    return lower - margin, upper + margin


def plot_groups(groups: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    offsets = np.arange(-HALF_WINDOW, HALF_WINDOW + 1)
    y_limits = common_y_limits(groups)
    summaries = []
    for condition in CONDITIONS:
        fig, ax = plt.subplots(figsize=(8, 5))
        for category, label, color, style in (
            ('failure', '早期終了・崩壊', '#1764a0', '-'),
            ('control', '失敗なし', '#d17b28', '--'),
        ):
            mean, std, counts = seed_statistics(groups[condition][category])
            summaries.append((condition, category, *(counts.get(seed, 0) for seed in SEEDS)))
            if mean is None:
                continue
            ax.plot(offsets, mean, style, color=color, label=label)
            if len(counts) >= 2:
                ax.fill_between(offsets, mean - std, mean + std, color=color, alpha=.18)
        ax.axvline(0, color='black', linestyle=':', linewidth=1)
        ax.set(xlabel='逸脱開始からのフレーム数（1フレーム = 40 ms）',
               ylabel='平均自己情報量（nat）', title=f'逸脱開始前後の自己情報量：{condition.upper()}')
        ax.set_xlim(-HALF_WINDOW, HALF_WINDOW)
        ax.set_ylim(*y_limits)
        ax.grid(alpha=.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / f'failure_locked_surprisal_{condition}.svg')
        plt.close(fig)
    with (output_dir / 'failure_locked_surprisal_seed_counts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['condition', 'category', *(f'seed_{seed}' for seed in SEEDS)])
        writer.writerows(summaries)
    for row in summaries:
        print(f'{row[0]} {row[1]}: ' + ', '.join(f'{seed}={n}' for seed, n in zip(SEEDS, row[2:])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-root', type=Path, default=TRACE_ROOT)
    parser.add_argument("--input-dir", type=Path, default=RESULTS_ROOT / "failure_onset")
    parser.add_argument('--out-dir', type=Path, default=REPRO_RESULTS / "surprisal")
    args = parser.parse_args()
    rows = attach_seeds(load_all(args.input_dir, args.trace_root), iter_traces(args.trace_root))
    plot_groups(collect_windows(rows), args.out_dir)
    print(f'Saved seed-based surprisal plots in {args.out_dir}')


if __name__ == '__main__':
    main()
