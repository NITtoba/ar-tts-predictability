#!/usr/bin/env python3
"""Prepare one transcription per WAV for MMS_FA character alignment."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import jiwer
import pykakasi

from .. import REPRO_RESULTS
from collections import Counter

from .. import FLAGS, RESULT_ROOT, RUNS, SAMPLES_PER_RUN
from ..ffr.asr import choose_hypothesis, iter_asr
from ..ffr.taxonomy_v2_frozen import ANCHOR_MIN_EQUAL, OMISSION_MIN_RUN, decompose_v2

_KKS = pykakasi.kakasi()
_SMALL = {
    "ゃ": "ya", "ゅ": "yu", "ょ": "yo", "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o", "っ": "t", "ゎ": "wa",
    "ャ": "ya", "ュ": "yu", "ョ": "yo", "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o", "ッ": "t", "ヮ": "wa",
}


def romaji_char(ch: str, previous: str) -> str:
    if ch in _SMALL:
        return _SMALL[ch]
    if ch in "ーｰ":
        return previous[-1:] if previous and previous[-1] in "aiueo" else ""
    if ch in "んン":
        return "n"
    return re.sub(r"[^a-z]", "", "".join(x["hepburn"] for x in _KKS.convert(ch)).lower())


def anchor_info(ref: str, hyp: str) -> dict:
    """Locate the frozen taxonomy's last clean equal-run and interior deletions."""
    if not hyp:
        return dict(clean_end_hyp=0, omission_hyp_pos=[])
    chunks = jiwer.process_characters(ref, hyp).alignments[0]
    last_ref = last_hyp = 0
    for chunk in chunks:
        if chunk.type == "equal" and chunk.ref_end_idx - chunk.ref_start_idx >= ANCHOR_MIN_EQUAL:
            last_ref, last_hyp = chunk.ref_end_idx, chunk.hyp_end_idx
    omission_pos = [
        dict(hyp_pos=chunk.hyp_start_idx, ref_start=chunk.ref_start_idx, ref_end=chunk.ref_end_idx)
        for chunk in chunks if chunk.type == "delete"
        and chunk.ref_end_idx - chunk.ref_start_idx >= OMISSION_MIN_RUN
        and chunk.ref_end_idx <= last_ref
    ]
    return dict(clean_end_hyp=last_hyp, omission_hyp_pos=omission_pos)


def alignment_record(rec: dict, run: str, subset: str) -> dict:
    """Use the same ASR choice and frozen taxonomy as the FFR classifier."""
    ref, hyp, _, _ = choose_hypothesis(rec)
    flags = decompose_v2(ref, hyp)
    stem = Path(rec["file_name"]).stem
    romaji, previous = [], ""
    for ch in hyp:
        sound = romaji_char(ch, previous)
        romaji.append(sound)
        if sound:
            previous = sound
    return dict(
        file=f"{run}/{subset}/{stem}-0.wav", run=run,
        cond=run.removeprefix("pre-trained_").rsplit("_", 1)[0], subset=subset,
        stem=stem, hyp=hyp, romaji=romaji, **anchor_info(ref, hyp),
        **{name: int(bool(flags[name])) for name in FLAGS},
    )


def build_rows(result_root: Path, runs: tuple[str, ...] | None = None):
    for run, subset, rec in iter_asr(result_root, runs):
        yield alignment_record(rec, run, subset)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=REPRO_RESULTS / "failure_onset")
    args = parser.parse_args(argv)
    rows = list(build_rows(args.result_root))
    if not rows:
        raise ValueError("no ASR results found")
    if len({row["file"] for row in rows}) != len(rows):
        raise ValueError("duplicate ASR file paths")
    counts = Counter(row["run"] for row in rows)
    if any(counts[run] != SAMPLES_PER_RUN for run in RUNS):
        raise ValueError(f"expected {SAMPLES_PER_RUN} inputs for each of {len(RUNS)} runs")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "align_input.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
