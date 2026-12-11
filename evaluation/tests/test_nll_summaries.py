import json
from itertools import product

import pytest

from evaluation import CONDITIONS, SEEDS, RUNS
from evaluation.nll.summaries import load_run_nll


@pytest.fixture
def summaries(tmp_path):
    for condition, seed in product(CONDITIONS, SEEDS):
        run = f"emilia_{condition}_{seed}"
        summary = {
            "run": run, "n_utterances": 4124, "limit": None,
            "skipped_too_long": [], "tokens_primary": 821761,
            "split_manifest_heldout_indices_sha256": "a" * 64,
            "primary_nll_micro": 5.0,
        }
        (tmp_path / f"{run}_summary.json").write_text(json.dumps(summary))
    return tmp_path


def test_complete_nll_summaries(summaries):
    assert load_run_nll(summaries) == dict.fromkeys(RUNS, 5.0)


@pytest.mark.parametrize("key,value", [
    ("run", "wrong"), ("n_utterances", 4123),
    ("limit", 200), ("skipped_too_long", [0]),
    ("tokens_primary", 821760),
    ("split_manifest_heldout_indices_sha256", "b" * 64),
    ("split_manifest_heldout_indices_sha256", None),
    ("primary_nll_micro", float("nan")), ("primary_nll_micro", -1.0),
])
def test_reject_inconsistent_nll_summary(summaries, key, value):
    path = summaries / "emilia_static_271828_summary.json"
    summary = json.loads(path.read_text())
    summary[key] = value
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        load_run_nll(summaries)


def test_missing_run(summaries):
    (summaries / "emilia_static_271828_summary.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_run_nll(summaries)
