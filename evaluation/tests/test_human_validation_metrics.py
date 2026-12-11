"""人手判定の一致度集計を検証する。"""

import csv
from pathlib import Path

import pytest

from evaluation.human_validation.metrics import CATEGORIES, HUMAN_COLUMNS, binary_metrics, load_labels


def test_binary_metrics() -> None:
    truth = [1] * 41 + [0] * 9
    prediction = [1] * 39 + [0] * 2 + [1] + [0] * 8
    result = binary_metrics(truth, prediction)
    assert (result['tp'], result['tn'], result['fp'], result['fn']) == (39, 8, 1, 2)
    assert result['precision'] == pytest.approx(0.975)
    assert result['recall'] == pytest.approx(39 / 41)
    assert result['f1'] == pytest.approx(78 / 81)
    assert result['agreement'] == pytest.approx(0.94)
    assert round(result['kappa'], 3) == 0.805
    normal = binary_metrics([1 - x for x in truth], [1 - x for x in prediction])
    assert normal['precision'] == pytest.approx(0.8)
    assert normal['recall'] == pytest.approx(8 / 9)
    assert normal['kappa'] == pytest.approx(result['kappa'])


def test_load_labels(tmp_path: Path) -> None:
    path = tmp_path / 'annotations.csv'
    with path.open(
        'w',
        encoding='utf-8-sig',
        newline='',
    ) as file:
        writer = csv.writer(file)
        writer.writerow(['clip_id', *HUMAN_COLUMNS])
        for i in reversed(range(1, 51)):
            writer.writerow([f'KAN-{i:03d}', int(i == 1), int(i == 1), 0, 0, 0])
    labels = load_labels(path, HUMAN_COLUMNS)
    assert labels['KAN-001'] == {
        'failure': 1, 'failure_free': 0,
        'omission': 1, 'repetition': 1, 'premature': 0, 'insertion': 0, 'collapse': 0,
    }
    assert labels['KAN-050']['failure_free'] == 1
    with pytest.raises(
        ValueError,
        match='missing columns',
    ):
        load_labels(path, CATEGORIES)
