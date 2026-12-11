#!/usr/bin/env python3
"""Align selected ASR characters to Kanade WAVs with MMS_FA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import REPRO_RESULTS, RESULTS_ROOT, WAV_ROOT, RUNS, SAMPLES_PER_RUN



def char_spans_from_tokens(
    romaji: list[str], owners: list[int], token_spans: list, *, frame_sec: float,
) -> list[list[float] | None]:
    """Map aligned roman-letter spans back onto the original kana characters."""
    char_spans: list[list[float] | None] = [None] * len(romaji)
    offset = 0
    for owner in owners:
        count = len(romaji[owner])
        group = token_spans[offset:offset + count]
        if len(group) != count:
            raise ValueError("MMS_FA returned fewer token spans than alignment targets")
        offset += count
        if group:
            char_spans[owner] = [
                round(group[0].start * frame_sec, 3),
                round(group[-1].end * frame_sec, 3),
            ]
    if offset != len(token_spans):
        raise ValueError("MMS_FA token span count differs from alignment targets")
    previous = None
    for index, span in enumerate(char_spans):
        if span is None:
            char_spans[index] = previous
        else:
            previous = span
    return char_spans


def align_one(row: dict, wav_root: Path, model, dictionary: dict, device, sample_rate: int) -> dict:
    import torch
    import torchaudio
    import torchaudio.functional as F

    relative = Path(row["file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"invalid WAV path: {relative}")
    wav, source_rate = torchaudio.load(str(wav_root / relative))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if source_rate != sample_rate:
        wav = torchaudio.functional.resample(wav, source_rate, sample_rate)
    result = {"file": row["file"], "duration": wav.shape[1] / sample_rate}
    romaji = row["romaji"]
    if len(romaji) != len(row["hyp"]):
        raise ValueError(f"romaji and hyp character counts differ: {row['file']}")
    units, owners = [], []
    for index, syllable in enumerate(romaji):
        tokens = [dictionary[char] for char in syllable if char in dictionary]
        if len(tokens) != len(syllable):
            raise ValueError(f"MMS_FA lacks a roman letter in {row['file']}")
        if tokens:
            units.append(tokens)
            owners.append(index)
    if not units:
        result.update(spans=[None] * len(romaji), score=None, error="no alignable ASR characters")
        return result
    emission, _ = model(wav.to(device))
    emission = emission[0].cpu()
    targets = torch.tensor([token for unit in units for token in unit], dtype=torch.int32)[None]
    if emission.shape[0] < targets.shape[1]:
        result.update(spans=[None] * len(romaji), score=None,
                      error=f"audio too short: {emission.shape[0]} frames for {targets.shape[1]} letters")
        return result
    path, scores = F.forced_align(emission[None], targets, blank=0)
    merged = F.merge_tokens(path[0], scores[0].exp())
    result["spans"] = char_spans_from_tokens(romaji, owners, merged, frame_sec=320 / sample_rate)
    result["score"] = float(scores[0].mean())
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS_ROOT / "failure_onset/align_input.jsonl")
    parser.add_argument("--wav-root", type=Path, default=WAV_ROOT)
    parser.add_argument("--out-dir", type=Path, default=REPRO_RESULTS / "failure_onset")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    source = args.input
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = [json.loads(line) for line in source.open(encoding="utf-8") if line.strip()]
    if len(rows) != len(RUNS) * SAMPLES_PER_RUN:
        raise ValueError(f"expected {len(RUNS) * SAMPLES_PER_RUN} alignment inputs; got {len(rows)}")
    import torch
    import torchaudio
    from torchaudio.pipelines import MMS_FA

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    model = MMS_FA.get_model(with_star=False).to(device).eval()
    dictionary = MMS_FA.get_dict(star=None)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    target = args.out_dir / "char_times.jsonl"
    temporary = target.with_suffix(".jsonl.tmp")
    errors = 0
    with temporary.open("w", encoding="utf-8") as out, torch.inference_mode():
        for index, row in enumerate(rows, 1):
            try:
                record = align_one(row, args.wav_root, model, dictionary, device, MMS_FA.sample_rate)
            except Exception as exc:
                errors += 1
                record = {"file": row["file"], "duration": None,
                          "spans": [None] * len(row["romaji"]), "score": None,
                          "error": f"{type(exc).__name__}: {exc}"[:300]}
            else:
                errors += "error" in record
            out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            if index % 500 == 0:
                print(f"aligned {index}/{len(rows)} ({errors} errors)", flush=True)
    temporary.replace(target)
    print(f"wrote {len(rows)} rows ({errors} errors) -> {target}")


if __name__ == "__main__":
    main()
