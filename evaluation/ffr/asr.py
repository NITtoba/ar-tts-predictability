"""Read single-greedy-generation ASR results and select the lower-CER hypothesis."""

import json
from pathlib import Path

import jiwer

from .. import RESULT_ROOT, RUNS, SUBSETS
from .normalization import normalize_text


def choose_hypothesis(record):
    for engine in ("hypo_whisper", "hypo_reazon"):
        if set(record[engine]) != {"0"}:
            raise ValueError(f"{engine} must contain exactly one greedy output (key 0)")
    reference = normalize_text(record["text"])
    whisper = normalize_text(record["hypo_whisper"]["0"])
    reazon = normalize_text(record["hypo_reazon"]["0"])
    cer_w = jiwer.cer(reference, whisper) if whisper else 1.0
    cer_r = jiwer.cer(reference, reazon) if reazon else 1.0
    if cer_w < cer_r:
        return reference, whisper, "whisper", cer_w
    return reference, reazon, "reazon", cer_r


def iter_asr(result_root=RESULT_ROOT, runs=None):
    for run in RUNS if runs is None else runs:
        if run not in RUNS:
            raise ValueError(f"unknown run: {run}")
        for subset in SUBSETS:
            path = Path(result_root) / run / subset / "asr.jsonl"
            seen = set()
            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    stem = Path(record["file_name"]).stem
                    if not stem or stem in seen:
                        raise ValueError(f"{path}:{number}: duplicated or empty filename: {stem}")
                    seen.add(stem)
                    yield run, subset, record
