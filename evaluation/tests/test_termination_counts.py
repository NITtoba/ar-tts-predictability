import csv

import pytest

from evaluation import CONDITIONS, RUNS, SAMPLES_PER_RUN
from evaluation.tests.test_audio_boundary_measurement import END, record, write_traces
from evaluation.trace.termination_counts import main, summarize_termination
from evaluation.trace.trace_data import iter_traces


def test_termination_counts(tmp_path, monkeypatch):
    for run in RUNS:
        condition = run.removeprefix("pre-trained_").rsplit("_", 1)[0]
        rows = [record(f"repetition/item{i}-0", condition=condition,
                       complete=i not in (1, 3), eos=i not in (2, 3),
                       trailing=(END, 777) if i == 2 else ())
                for i in range(SAMPLES_PER_RUN)]
        write_traces(tmp_path, run, rows)

    out_dir = tmp_path / "output"
    monkeypatch.setattr("sys.argv", ["termination_counts", "--trace-root", str(tmp_path),
                                    "--out-dir", str(out_dir)])
    main()
    with (out_dir / "termination_counts.csv").open() as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ["condition", "n_total", "audio_unfinished_count", "eos_unreached_count"]
    assert rows[1:-1] == [[condition, "300", "6", "6"] for condition in CONDITIONS]
    assert rows[-1] == ["total", "2100", "42", "42"]


def test_termination_counts_rejects_incomplete_experiment(tmp_path):
    run = RUNS[0]
    write_traces(tmp_path, run, [record("repetition/item0-0")])
    with pytest.raises(ValueError, match="all 21 runs"):
        summarize_termination(iter_traces(tmp_path, runs=(run,)))
