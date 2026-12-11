import csv

from evaluation.trace.reset_boundary_table import write_boundary_table


def test_boundary_table_counts_drift_phases_and_baseline_difference(tmp_path):
    events = {
        'd0': [{'kind': 'drift', 'k': k} for k in (0, 1, 2, 30, 31, 32, 33, 34)]
              + [{'kind': 'omission', 'k': 32}],
        'd1': [{'kind': 'drift_from_start', 'k': 0},
               {'kind': 'drift', 'k': 2}, {'kind': 'drift', 'k': 3},
               {'kind': 'omission_from_start', 'k': 0}],
        'd2': [{'kind': 'drift_from_start', 'k': 0}],
    }
    path = tmp_path / 'table.csv'
    write_boundary_table(events, path)
    with path.open(encoding='utf-8', newline='') as stream:
        rows = {row['condition']: row for row in csv.DictReader(stream)}
    assert (rows['d0']['boundary_count'], rows['d0']['onset_count']) == ('5', '7')
    assert float(rows['d0']['boundary_percent']) == 500 / 7
    assert float(rows['d1']['boundary_percent']) == 0
    assert float(rows['d1']['difference_from_d0_pp']) == -500 / 7
    assert rows['d2']['onset_count'] == '0'
    assert rows['d2']['boundary_percent'] == ''


def test_missing_baseline_leaves_differences_blank(tmp_path):
    path = tmp_path / 'table.csv'
    write_boundary_table({'d1': [{'kind': 'drift', 'k': 32}]}, path)
    with path.open(encoding='utf-8', newline='') as stream:
        rows = {row['condition']: row for row in csv.DictReader(stream)}
    assert rows['d1']['boundary_percent'] == '100.0'
    assert rows['d1']['difference_from_d0_pp'] == ''
