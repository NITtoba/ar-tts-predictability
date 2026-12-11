"""人手判定用の80発話を再構成し、その中から50発話を抽出する。"""

import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parents[2]
CORPORA_ROOT = ROOT / 'J-HARD-TTS-Eval/corpora'
FLAGS_PATH = ROOT / 'results/ffr/utterance_flags.csv'
OUTPUT_DIR = ROOT / 'output_dirs/reproduction/results/human_validation'

SUBSETS = ('repetition', 'continuation')
CONDITIONS = ('d0', 'd1', 'd2', 'static', 'i1', 'i2', 'i3')
SEEDS = ('0', '42', '271828')
PRIORITY = ('repetition', 'insertion', 'premature', 'omission', 'collapse')

TARGETS_80 = {
    'repetition': 18,
    'omission': 18,
    'premature': 19,
    'failure_free': 18,
    'insertion': 4,
    'collapse_only': 3,
}
TARGETS_50 = {
    'repetition': 11,
    'omission': 11,
    'premature': 11,
    'failure_free': 10,
    'insertion': 4,
    'collapse_only': 3,
}

SHEET_COLS = (
    'clip_id', 'audio_path', '参照テキスト', '脱落(0/1)', '反復(0/1)',
    '途中打ち切り(0/1)', '挿入(0/1)', '崩壊(0/1)', 'コメント',
)
KEY_COLS = (
    'clip_id', 'run', 'cond', 'seed', 'subset', 'stem', 'stratum',
    'engine', 'cer', 'omission', 'repetition', 'premature', 'insertion',
    'collapse', 'failure',
)


def load_reference() -> dict[tuple[str, str], str]:
    """各サブセットの参照文50件を読み込む。

    Returns:
        (subset, stem) をキーとする参照文の辞書。

    Raises:
        ValueError: 参照文の件数、形式、識別子が不正な場合。
    """
    reference = {}
    for subset in SUBSETS:
        lines = (CORPORA_ROOT / f'{subset}.txt').read_text(encoding='utf-8').splitlines()
        if len(lines) != 50:
            raise ValueError(f'{subset}: expected 50 reference texts')

        for line in lines:
            _, _, audio_path, text = line.split('|', 3)
            stem = Path(audio_path).stem
            key = (subset, stem)
            if not stem.startswith(f'{subset}-') or key in reference:
                raise ValueError(f'Invalid or duplicate reference: {key}')
            reference[key] = text

    return reference


def load_utterances(reference: dict[tuple[str, str], str]) -> list[dict[str, str]]:
    """自動判定結果を読み込み、各発話に代表カテゴリを割り当てる。

    Args:
        reference: 評価対象の参照文。

    Returns:
        CSVの行順を維持した、代表カテゴリ付きの発話一覧。

    Raises:
        ValueError: 21ランと100参照文の組み合わせ、または失敗フラグが不正な場合。
    """
    with FLAGS_PATH.open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))

    expected = {
        (f'pre-trained_{cond}_{seed}', subset, stem)
        for cond in CONDITIONS
        for seed in SEEDS
        for subset, stem in reference
    }
    actual = {(row['run'], row['subset'], row['stem']) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError('Expected one utterance per run and reference text')

    for row in rows:
        if row['run'] != f"pre-trained_{row['cond']}_{row['seed']}":
            raise ValueError(f'Inconsistent run: {row}')
        if any(row[name] not in ('0', '1') for name in (*PRIORITY, 'failure')):
            raise ValueError(f'Invalid failure flag: {row}')

        category = next((name for name in PRIORITY if row[name] == '1'), 'failure_free')
        if row['failure'] != str(int(category != 'failure_free')):
            raise ValueError(f'Inconsistent failure flags: {row}')
        row['stratum'] = 'collapse_only' if category == 'collapse' else category

    return rows


def sample(
    pool: list[dict[str, str]],
    reference: dict[tuple[str, str], str],
    targets: dict[str, int],
    *,
    run_bounds: tuple[int, int],
    condition_bounds: tuple[int, int],
    subset_bounds: tuple[int, int],
    seed: int,
) -> list[dict[str, str]] | None:
    """カテゴリ別件数と各グループの上下限を満たす発話をMILPで選ぶ。

    Args:
        pool: 抽出候補。行順は乱数による目的関数の割り当てに使用する。
        reference: 評価対象の参照文。各参照文につき最大2発話とする。
        targets: 代表カテゴリごとの抽出件数。
        run_bounds: ランごとの抽出件数の下限と上限。
        condition_bounds: 学習条件ごとの抽出件数の下限と上限。
        subset_bounds: サブセットごとの抽出件数の下限と上限。
        seed: 目的関数の乱数シード。

    Returns:
        候補の行順を維持した選択結果。解が得られなければNone。

    Raises:
        RuntimeError: 選択結果が制約を満たさない場合。
    """
    # 制約の順序と候補の行順は実験時の実装に合わせる。
    constraints = [
        ([row['stratum'] == category for row in pool], count, count)
        for category, count in targets.items()
    ]
    constraints.extend(
        ([(row['subset'], row['stem']) == key for row in pool], 0, 2)
        for key in sorted(reference)
    )
    groups = (
        ('run', sorted({row['run'] for row in pool}), run_bounds),
        ('cond', sorted({row['cond'] for row in pool}), condition_bounds),
        ('subset', SUBSETS, subset_bounds),
    )
    for field, values, (lower, upper) in groups:
        constraints.extend(
            ([row[field] == value for row in pool], lower, upper)
            for value in values
        )

    masks, lower, upper = zip(*constraints)
    matrix = csr_matrix(np.asarray(masks, float))
    n = len(pool)
    result = milp(
        c=np.random.default_rng(seed).random(n),
        integrality=np.ones(n),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(matrix, lower, upper),
        options={'time_limit': 30, 'mip_rel_gap': 0.02},
    )
    print(f'MILP ({sum(targets.values())} clips): {result.message}')
    if result.x is None:
        return None

    chosen = result.x >= 0.5
    counts = matrix @ chosen
    if np.any(counts < lower) or np.any(counts > upper):
        raise RuntimeError('MILP selection violates sampling constraints')
    return [row for row, keep in zip(pool, chosen) if keep]


def write_annotations(
    selected: list[dict[str, str]],
    reference: dict[tuple[str, str], str],
) -> None:
    """未記入の評価票と自動判定結果の対応表をCSVに出力する。

    Args:
        selected: 出力順に並べた50発話。
        reference: 評価対象の参照文。
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sheet_path = OUTPUT_DIR / 'kanade_annotation_sheet_validation_50.csv'
    key_path = OUTPUT_DIR / 'kanade_annotation_key_validation_50.csv'
    with (
        sheet_path.open('w', encoding='utf-8-sig', newline='') as sheet_file,
        key_path.open('w', encoding='utf-8-sig', newline='') as key_file,
    ):
        sheet = csv.DictWriter(sheet_file, SHEET_COLS)
        key = csv.DictWriter(key_file, KEY_COLS)
        sheet.writeheader()
        key.writeheader()
        for index, row in enumerate(selected, 1):
            clip_id = f'KAN-{index:03d}'
            sheet.writerow({
                'clip_id': clip_id,
                'audio_path': f"{row['run']}\\{row['subset']}\\{row['stem']}-0.wav",
                '参照テキスト': reference[(row['subset'], row['stem'])],
            })
            key.writerow({'clip_id': clip_id, **{name: row[name] for name in KEY_COLS[1:]}})

    print(f'Annotation sheet: {sheet_path}')
    print(f'Annotation key: {key_path}')


def main() -> None:
    """実験時の二段階抽出を行い、50発話の評価票を出力する。"""
    reference = load_reference()
    rows = load_utterances(reference)

    prior = sample(
        rows,
        reference,
        TARGETS_80,
        run_bounds=(3, 4),
        condition_bounds=(11, 12),
        subset_bounds=(40, 40),
        seed=42,
    )
    if prior is None:
        raise RuntimeError('No feasible 80-clip selection')

    # 挿入4件と崩壊のみ3件は、両段階のカテゴリ別件数が同じため全件残る。
    # 25件ずつ選べない場合は、実験時と同じく22〜28件に緩和する。
    for subset_bounds in ((25, 25), (22, 28)):
        selected = sample(
            prior,
            reference,
            TARGETS_50,
            run_bounds=(2, 3),
            condition_bounds=(7, 8),
            subset_bounds=subset_bounds,
            seed=50,
        )
        if selected is not None:
            break
    else:
        raise RuntimeError('No feasible 50-clip selection')

    selected.sort(key=lambda row: (row['cond'], int(row['seed']), row['subset'], row['stem']))
    write_annotations(selected, reference)


if __name__ == '__main__':
    main()