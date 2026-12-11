"""Regression tests for single-pass FFR and frozen classification rules."""

import csv
import json

import pytest

from evaluation import CONDITIONS, RUNS, SEEDS, SUBSETS
from evaluation.ffr.asr import choose_hypothesis, iter_asr
from evaluation.ffr.normalization import normalize_text
from evaluation.ffr.primary_ffr import classify_all, main, summarize_runs, summarize_conditions
from evaluation.ffr.taxonomy_v2_frozen import decompose_v2


def test_normalization_is_stable():
    assert normalize_text("私は学校へ行きます。") == "ワタシハガッコウヘイキマス"
    assert normalize_text("ＡＢＣ１２３、ひらがな！") == "エービーシーイチニサンヒラガナ"
    assert normalize_text("あ" * 201) == "ア" * 200


@pytest.mark.parametrize("ref,hyp,expected", [
    ("アイウエオカキクケコ", "アイウエオカキクケコ", set()),
    ("アイウエオカキクケコ", "", {"premature"}),
    ("アイウエオカキクケコサシスセソ", "アイウエオ", {"premature"}),
    ("アイウエオカキクケコサシスセソ", "アイウエオサシスセソ", {"omission"}),
])
def test_taxonomy_is_frozen(ref, hyp, expected):
    assert {k for k, v in decompose_v2(ref, hyp).items() if v} == expected


def test_reazon_wins_cer_tie():
    ref, hyp, engine, cer = choose_hypothesis({
        "text": "無理だ…無理だ…",
        "hypo_whisper": {"0": "無理だ無理だ"},
        "hypo_reazon": {"0": "無理だ無理だ"},
    })
    assert engine == "reazon" and cer == 0


def test_full_ffr_writes_one_row_per_text(tmp_path):
    root = tmp_path / "result"
    for run in RUNS:
        for subset in SUBSETS:
            path = root / run / subset / "asr.jsonl"
            path.parent.mkdir(parents=True)
            with path.open("w", encoding="utf-8") as stream:
                for i in range(1, 51):
                    stream.write(json.dumps({
                        "file_name": f"{subset}-{i:02d}.wav", "text": "無理だ…無理だ…",
                        "hypo_whisper": {"0": "無理だ無理だ"}, "hypo_reazon": {"0": "無理だ無理だ"},
                    }, ensure_ascii=False) + "\n")
    out = tmp_path / "output"
    main(["--result-root", str(root), "--out-dir", str(out)])
    with (out / "utterance_flags.csv").open() as stream:
        flags = list(csv.DictReader(stream))
    with (out / "run_ffr.csv").open() as stream:
        runs = list(csv.DictReader(stream))
    assert len(flags) == 2100
    assert len(runs) == 21
    assert all(int(row["n"]) == 100 for row in runs)
    assert all(float(row["ffr"]) == 1.0 for row in runs)
    assert (out / "condition_ffr.csv").is_file()
    assert not (out / "primary_ffr_report.md").exists()
