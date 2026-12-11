#!/usr/bin/env python3
"""Plot seed-averaged surprisal around failure onset for all conditions (monochrome)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager
import numpy as np

from .. import CONDITIONS, REPRO_RESULTS, RESULTS_ROOT, SEEDS
from .failure_locked import load_all, onset_index
from .trace_data import TRACE_ROOT, iter_traces

HALF_WINDOW = 20

# 掲載幅85 mmでのモノクロ印刷用スタイル。
# マーカーを7フレーム間隔で配置し、系列ごとに開始位置をずらす。
# (condition, label, color, linestyle, linewidth, marker, markevery, mfc, zorder)
CONDITION_STYLES = (
    ('d0',     '基準',       '#000000', '-',                       1.45, None, None,   None,      9),
    ('d2',     '全軸',       '#000000', (0, (3, 2)),               1.45, None, None,   None,      8),
    ('static', '固定ID置換', '#202020', (0, (1, 1.65)),            0.95, 'v',  (0, 7), '#202020', 7),
    ('d1',     '軸3～4',     '#626262', (0, (4, 2.3)),             1.00, 'o',  (4, 7), 'white',   2),
    ('i1',     '軸2～4',     '#626262', (0, (4, 1.6, 1, 1.6)),     1.00, '^',  (6, 7), 'white',   3),
    ('i2',     '軸1～4',     '#404040', '-',                       0.95, 's',  (2, 7), 'white',   4),
    ('i3',     '軸0, 2～4',  '#404040', (0, (2, 1.7)),             1.00, 'D',  (1, 7), 'white',   5),
)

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

    groups = {cond: {'failure': defaultdict(list), 'control': defaultdict(list)} for cond in CONDITIONS}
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


def seed_statistics(windows: dict) -> tuple[np.ndarray | None, dict[str, int]]:
    """Equally weight the means of seeds with at least one complete window."""
    counts = {seed: len(windows[seed]) for seed in SEEDS if windows.get(seed)}
    if not counts:
        return None, counts
    seed_means = np.stack([np.mean(windows[seed], axis=0) for seed in counts])
    return np.mean(seed_means, axis=0), counts


def plot_groups(groups: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    offsets = np.arange(-HALF_WINDOW, HALF_WINDOW + 1)
    categories = ('failure', 'control')

    # 元の119 mm図と同じ、縦軸1目盛りあたりの物理的な間隔を保つ。
    y_unit_height_mm = 119 * (0.81 - 0.14) / (3 * (2 + 0.31))
    panel_gap_mm = 0.31 * 3 * y_unit_height_mm
    bottom_margin_mm = 0.14 * 119
    figure_height_mm = 100
    plot_top_mm = bottom_margin_mm + 5 * y_unit_height_mm + panel_gap_mm

    # bbox_inches='tight' は使わず、SVGの物理寸法と文字サイズを固定する。
    fig, axes = plt.subplots(2, 1, figsize=(85 / 25.4, figure_height_mm / 25.4), sharex=True, gridspec_kw={'height_ratios': (2, 3)})
    summaries = []
    handle_map = {}

    for condition, label, color, style, lw, marker, markevery, mfc, zorder in CONDITION_STYLES:
        # マーカーを全曲線より手前に描き、重なる曲線に隠れにくくする。
        marker_style = dict(marker=marker, markersize=3.8,
                            markerfacecolor=mfc, markeredgecolor=color,
                            markeredgewidth=0.8)
        line_style = dict(color=color, linestyle=style, linewidth=lw, solid_capstyle='round', dash_capstyle='butt')
        present = False
        for category, ax in zip(categories, axes):
            mean, counts = seed_statistics(groups[condition][category])
            summaries.append((condition, category, *(counts.get(seed, 0) for seed in SEEDS)))
            if mean is None:
                continue
            present = True
            ax.plot(offsets, mean, **line_style, zorder=zorder, label=label)
            if marker is not None:
                ax.plot(offsets, mean, color=color, linestyle='none', **marker_style, markevery=markevery, zorder=10)
        if present:
            handle_map[condition] = Line2D([], [], **line_style, **marker_style, label=label)

    for ax, title in zip(axes, ('(a) 早期終了・崩壊', '(b) 失敗なし')):
        ax.set_axisbelow(True)
        ax.axvline(0, color='0.69', linestyle='-', linewidth=0.65, zorder=1)
        ax.set_title(title, loc='left', fontsize=8.2, pad=4)
        ax.set_xlim(-HALF_WINDOW - 0.5, HALF_WINDOW + 0.5)
        ax.set_xticks([-20, -10, 0, 10, 20])
        # 上段の空白だけを除き、両段とも目盛りは1刻みのままにする。
        upper = 4 if ax is axes[0] else 5
        ax.set_ylim(2.0, upper)
        ax.set_yticks(range(2, upper + 1))
        ax.tick_params(labelsize=7.5, length=2.3, width=0.65, pad=2)
        ax.grid(axis='y', color='0.87', linewidth=0.45)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_linewidth(0.65)

    axes[0].tick_params(axis='x', direction='in', labelbottom=False)
    axes[1].set_xlabel('逸脱開始位置からの相対フレーム数\n（1フレーム = 40 ms）', fontsize=7.5, labelpad=3)
    fig.supylabel('平均自己情報量（nat）', fontsize=8, x=0.027, y=(bottom_margin_mm + plot_top_mm) / (2 * figure_height_mm))

    legend_handles = [handle_map[condition]
                      for condition in ('d0', 'd2', 'static', 'i2', 'd1', 'i1', 'i3')
                      if condition in handle_map]
    if legend_handles:
        fig.legend(
            handles=legend_handles, loc='upper center',
            bbox_to_anchor=(0.52, 0.985), ncol=3, fontsize=6.5,
            frameon=False, handlelength=3.0, columnspacing=1.0,
            handletextpad=0.55, labelspacing=0.42, borderaxespad=0
        )

    fig.subplots_adjust(left=0.145, right=0.975,
                        bottom=bottom_margin_mm / figure_height_mm,
                        top=plot_top_mm / figure_height_mm,
                        hspace=panel_gap_mm / (2.5 * y_unit_height_mm))
    fig.savefig(output_dir / 'failure_locked_surprisal.svg')
    plt.close(fig)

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
    print(f'Saved seed-averaged surprisal plot in {args.out_dir}')


if __name__ == '__main__':
    main()
