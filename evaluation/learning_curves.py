#!/usr/bin/env python3
"""Plot Kanade AR-TTS learning curves for seven conditions and three seeds."""

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.ndimage import uniform_filter1d

from . import DATA_ROOT, REPRO_RESULTS

ROOT = REPRO_RESULTS / 'learning_curves'
LOG_DIR = DATA_ROOT / 'logs/train'
SEEDS = (0, 42, 271828)
STEPS_PER_EPOCH = 3299
EPOCHS = 10
N_STEPS = STEPS_PER_EPOCH * EPOCHS
SMOOTH_WINDOW = 201

CONDITIONS = {
    'd0': '基準条件（変換なし）',
    'd1': '軸3～4の残差化',
    'i1': '軸2～4の残差化',
    'i2': '軸1～4の残差化',
    'i3': '軸0および軸2～4の残差化',
    'd2': '全軸の残差化',
    'static': '固定ID置換',
}
LOG_PATTERN = re.compile(r"\{'loss': '([0-9.eE+-]+)'[^\n\r]*?'epoch': '([0-9.eE+-]+)'\}")


def configure_plot():
    if any(font.name == 'Noto Sans CJK JP' for font in font_manager.fontManager.ttflist):
        plt.rcParams['font.family'] = 'Noto Sans CJK JP'

    plt.rcParams.update({
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.dpi': 150,
        'svg.fonttype': 'none',
    })


def read_log(path):
    matches = LOG_PATTERN.findall(path.read_text(encoding='utf-8', errors='replace'))
    if len(matches) != N_STEPS:
        raise ValueError(f'{path.name}: expected {N_STEPS} steps, found {len(matches)}')

    losses, epochs = np.asarray(matches, dtype=float).T
    if abs(epochs[-1] - EPOCHS) > 1e-5:
        raise ValueError(f'{path.name}: expected final epoch {EPOCHS}, found {epochs[-1]}')

    return losses


def collect_curves(log_dir=LOG_DIR):
    curves = {}

    for code, _ in CONDITIONS.items():
        runs = []
        for seed in SEEDS:
            path = log_dir / f'pre_{code}_seed_{seed}.log'
            losses = read_log(path)
            runs.append(uniform_filter1d(losses, size=SMOOTH_WINDOW, mode='nearest'))

        runs = np.stack(runs)
        curves[code] = (runs.mean(axis=0), runs.std(axis=0, ddof=1))

    return curves

def plot_curves(ax, curves, *, linewidth, band_alpha):
    steps = np.arange(1, N_STEPS + 1)

    for code, (mean, sd) in curves.items():
        line, = ax.plot(
            steps,
            mean,
            label=CONDITIONS[code],
            linestyle='--' if code == 'static' else '-',
            linewidth=linewidth,
        )
        if code == 'static':
            line.set_zorder(8)

        ax.fill_between(
            steps, mean - sd, mean + sd,
            color=line.get_color(), alpha=band_alpha, linewidth=0,
        )


def format_axis(ax, *, first_step, loss_limits):
    ax.set_xlabel('学習ステップ')
    ax.set_ylabel('学習損失')
    ax.set_ylim(*loss_limits)
    ax.set_xticks(np.arange(first_step, N_STEPS + 1, 5000))
    ax.set_xlim(first_step, N_STEPS)
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)


def save_figure(fig, stem):
    fig.savefig(ROOT / f'{stem}.svg', bbox_inches='tight')
    plt.close(fig)


def plot_overview(curves):
    fig, (full, zoom) = plt.subplots(2, 1, figsize=(13, 8.3), gridspec_kw={'height_ratios': [1, 1.2]})

    plot_curves(full, curves, linewidth=2.0, band_alpha=0.17)
    format_axis(full, first_step=0, loss_limits=(4.6, 21.3))
    full.set_title('（a）学習全期間', loc='left', pad=10)

    plot_curves(zoom, curves, linewidth=2.0, band_alpha=0.18)
    format_axis(zoom, first_step=3000, loss_limits=(4.9, 9.2))
    zoom.set_title('（b）学習曲線の拡大（3,000ステップ以降）', loc='left', pad=10)

    fig.legend(
        *full.get_legend_handles_labels(),
        loc='center left', bbox_to_anchor=(0.79, 0.66),
        frameon=False, title='介入条件',
    )
    fig.suptitle('AR-TTSの学習曲線', y=0.985, fontsize=15, weight='bold')
    fig.subplots_adjust(left=0.08, right=0.77, top=0.90, bottom=0.13, hspace=0.32)
    save_figure(fig, 'tts_learning_curves')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-dir', type=Path, default=LOG_DIR)
    args = parser.parse_args()
    configure_plot()
    curves = collect_curves(args.log_dir)
    ROOT.mkdir(parents=True, exist_ok=True)
    plot_overview(curves)


if __name__ == '__main__':
    main()
