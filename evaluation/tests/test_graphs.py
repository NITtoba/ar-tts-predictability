"""Tests for the failure onset summary."""

import csv

from evaluation.trace.failure_locked import write_summary


def test_failure_locked_summary(tmp_path):
    event = {"kind": "drift", "k": 16, "tau": 0.6}
    events = {condition: [] for condition in ("d0", "d1", "d2", "i1", "i2", "i3", "static")}
    events["d0"].append(event)
    write_summary(events, tmp_path)
    with (tmp_path / "table5.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["onset_count"] == "1"
    assert rows[0]["onset_before_0_9_rate"] == "1.0"


def test_failure_onset_omissions_are_excluded(tmp_path):
    events = {condition: [] for condition in (
        'd0', 'd1', 'd2', 'i1', 'i2', 'i3', 'static')}
    events['d0'] = [
        {'kind': 'omission', 'tau': 0.2},
        {'kind': 'drift', 'tau': 0.5},
        {'kind': 'drift_from_start', 'tau': 0.0},
        {'kind': 'drift', 'tau': 1.0},
    ]
    write_summary(events, tmp_path)
    with (tmp_path / 'table5.csv').open() as stream:
        row = list(csv.DictReader(stream))[0]
    assert int(row['onset_count']) == 3
    assert float(row['onset_tau_median']) == 0.5
    assert float(row['onset_before_0_9_rate']) == 2 / 3


def test_main_writes_summary_without_failure_locked_plot(tmp_path, monkeypatch, capsys):
    from collections import defaultdict
    from evaluation.trace import failure_locked

    events = defaultdict(list, {"d0": [{"kind": "drift", "k": 16, "tau": 0.6}]})
    monkeypatch.setattr(failure_locked, "load_all", lambda *args: [object()])
    monkeypatch.setattr(failure_locked, "iter_traces", lambda *args: iter(()))
    monkeypatch.setattr(failure_locked, "expected_lengths", lambda *args, **kwargs: {})
    monkeypatch.setattr(failure_locked, "collect_events", lambda *args: events)
    failure_locked.main(["--out-dir", str(tmp_path)])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["table5.csv"]
    assert "failure_locked.png" not in capsys.readouterr().out


def test_collect_events_preserves_onset_and_normalized_position():
    from evaluation.trace.failure_locked import collect_events

    row = {
        "cond": "d0", "subset": "repetition", "stem": "item", "n_sem": 100,
        "spans": [[0.0, 0.8]], "clean_end_hyp": 1, "omission_pos": [],
        "flags": {"premature": True, "collapse": False, "omission": False},
    }
    events = collect_events([row], {("repetition", "item"): 50})
    assert events["d0"] == [{"k": 20, "kind": "drift", "tau": 0.4}]
