"""論文4.4節の自動判定と人手判定の一致度を集計する。"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / 'output_dirs/reproduction/results/human_validation/human_validation.json'
CATEGORIES = ('omission', 'repetition', 'premature', 'insertion', 'collapse')
HUMAN_COLUMNS = ('脱落(0/1)', '反復(0/1)', '途中打ち切り(0/1)', '挿入(0/1)', '崩壊(0/1)')
LABELS = ('failure', 'failure_free', *CATEGORIES)


def load_labels(path: Path, columns: tuple[str, ...]) -> dict[str, dict[str, int]]:
    """CSVの50発話をclip_idで対応付け、失敗有無と正常生成を導出する。

    Args:
        path: 自動判定または人手判定のCSV。
        columns: 5種類の失敗フラグの列名（CATEGORIESと同じ順序）。

    Returns:
        clip_idごとの二値判定。

    Raises:
        ValueError: 必須列、発話ID、判定値が不正な場合。
    """
    labels = {}
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        missing = {'clip_id', *columns} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
        for row in reader:
            clip_id = row['clip_id']
            if clip_id in labels:
                raise ValueError(f'{path.name}: duplicate clip_id {clip_id}')
            if any(row[column] not in ('0', '1') for column in columns):
                raise ValueError(f'{path.name}: invalid binary label for {clip_id}')
            flags = {category: int(row[column]) for category, column in zip(CATEGORIES, columns)}
            failure = int(any(flags.values()))
            labels[clip_id] = {'failure': failure, 'failure_free': 1 - failure, **flags}

    if set(labels) != {f'KAN-{i:03d}' for i in range(1, 51)}:
        raise ValueError(f'{path.name}: expected clip IDs KAN-001 through KAN-050')
    return labels


def binary_metrics(truth: list[int], prediction: list[int]) -> dict[str, int | float]:
    """二値判定の混同行列と一致度を算出する。

    Args:
        truth: 基準とする判定。
        prediction: 比較する判定（truthと同じ発話順）。

    Returns:
        混同行列、適合率、再現率、F1、一致率、Cohen's κ。
    """
    tp = sum(t == p == 1 for t, p in zip(truth, prediction))
    tn = sum(t == p == 0 for t, p in zip(truth, prediction))
    fp = sum(t == 0 and p == 1 for t, p in zip(truth, prediction))
    fn = sum(t == 1 and p == 0 for t, p in zip(truth, prediction))
    n = tp + tn + fp + fn
    agreement = (tp + tn) / n
    expected = ((tp + fp) * (tp + fn) + (tn + fp) * (tn + fn)) / n**2
    return {
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'precision': tp / (tp + fp),
        'recall': tp / (tp + fn),
        'f1': 2 * tp / (2 * tp + fp + fn),
        'agreement': agreement,
        'kappa': (agreement - expected) / (1 - expected),
    }


def main() -> None:
    """固定の50発話から表2と評価者間κを再計算し、JSONに保存する。"""
    automatic = load_labels(DATA_DIR / 'kanade_annotation_key_validation.csv', CATEGORIES)
    first = load_labels(DATA_DIR / '第1評価者結果.csv', HUMAN_COLUMNS)
    second = load_labels(DATA_DIR / '第2評価者結果.csv', HUMAN_COLUMNS)
    clip_ids = sorted(automatic)
    table2 = {}
    inter_rater_kappa = {}
    for label in LABELS:
        first_values = [first[clip_id][label] for clip_id in clip_ids]
        auto_values = [automatic[clip_id][label] for clip_id in clip_ids]
        table2[label] = binary_metrics(first_values, auto_values)
        if label != 'failure':
            second_values = [second[clip_id][label] for clip_id in clip_ids]
            inter_rater_kappa[label] = binary_metrics(first_values, second_values)['kappa']

    result = {'n_utterances': len(clip_ids), 'table2': table2, 'inter_rater_kappa': inter_rater_kappa}
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    OUTPUT_PATH.write_text( payload + '\n', encoding='utf-8')
    print(payload)


if __name__ == '__main__':
    main()
