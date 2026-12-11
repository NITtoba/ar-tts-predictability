"""Failure onset analysis using small ASR, alignment, and trace fixtures."""
from __future__ import annotations

import json
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

from evaluation.ffr.normalization import normalize_text
from evaluation.trace.build_align_input import alignment_record
from evaluation.trace.align_char_times import char_spans_from_tokens
from evaluation.trace.failure_locked import load_all, onset_index


class FailureOnsetTests(unittest.TestCase):
    def test_alignment_record_uses_official_tie_break_and_clean_anchor(self):
        ref = "あいうえおさしすせそかきくけこ"
        hyp = "あいうえおかきくけこ"
        rec = {
            "file_name": "repetition-01.wav", "text": ref,
            "hypo_whisper": {"0": hyp}, "hypo_reazon": {"0": hyp},
        }
        row = alignment_record(rec, "pre-trained_d1_0", "repetition")
        self.assertEqual(row["file"], "pre-trained_d1_0/repetition/repetition-01-0.wav")
        self.assertEqual(row["hyp"], normalize_text(hyp))
        self.assertEqual(row["clean_end_hyp"], len(row["hyp"]))
        self.assertEqual(row["omission_hyp_pos"][0]["hyp_pos"], 5)
        self.assertEqual(len(row["romaji"]), len(row["hyp"]))

    def test_char_spans_preserve_character_positions_with_unspoken_char(self):
        spans = char_spans_from_tokens(
            ["a", "", "i"], [0, 2],
            [SimpleNamespace(start=0, end=1), SimpleNamespace(start=2, end=3)],
            frame_sec=0.02,
        )
        self.assertEqual(spans, [[0.0, 0.02], [0.0, 0.02], [0.04, 0.06]])

    def test_onset_uses_clean_anchor_or_preceding_omission_character(self):
        row = {"flags": dict(omission=False, repetition=False, premature=True,
                             insertion=False, collapse=False),
               "spans": [[0.0, 0.4], [0.4, 1.0], None],
               "clean_end_hyp": 2, "omission_pos": []}
        self.assertEqual(onset_index(row), (25, "drift"))
        row["flags"]["premature"] = False
        row["flags"]["omission"] = True
        row["omission_pos"] = [{"hyp_pos": 1}]
        self.assertEqual(onset_index(row), (10, "omission"))
        row["spans"] = [None, [0.4, 1.0], None]
        self.assertEqual(onset_index(row), (None, None))

    def test_onset_is_unavailable_when_alignment_has_no_character_times(self):
        row = {"flags": dict(omission=False, repetition=False, premature=True,
                             insertion=False, collapse=False),
               "spans": [None, None], "clean_end_hyp": 0,
               "omission_pos": [], "align_error": "MMS_FA failed"}
        self.assertEqual(onset_index(row), (None, None))
        row.pop("align_error")
        self.assertEqual(onset_index(row), (None, None))

    def test_load_all_rejects_missing_alignment_instead_of_silent_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "align_input.jsonl").write_text(json.dumps({
                "file": "pre-trained_d0_0/repetition/repetition-01-0.wav",
                "run": "pre-trained_d0_0", "subset": "repetition",
                "stem": "repetition-01", "hyp": "アイウ",
                "clean_end_hyp": 3,
                "omission_hyp_pos": [],
                **{k: 0 for k in ("omission", "repetition", "premature", "insertion", "collapse")},
            }) + "\n", encoding="utf-8")
            trace_root = root / "tts_data"
            trace_dir = trace_root / "pre-trained_d0_0_trace"
            trace_dir.mkdir(parents=True)
            (trace_dir / "inference_trace.jsonl").write_text(json.dumps({
                "sample_id": "repetition/repetition-01-0", "condition": "d0",
                "audio_status": "ok", "n_semantic_tokens": 2,
                "semantic_trace": [
                    {"semantic_index": 0, "surprisal_model_nats": 1.5, "p_end_semantic_model": 0.1},
                    {"semantic_index": 1, "surprisal_model_nats": 2.5, "p_end_semantic_model": 0.2},
                ],
            }) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "char_times.jsonl"):
                load_all(root, trace_root, runs=("pre-trained_d0_0",))

    def test_load_all_rejects_alignment_for_wrong_audio_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "pre-trained_d0_0/repetition/repetition-01-0.wav"
            (root / "align_input.jsonl").write_text(json.dumps({
                "file": key, "run": "pre-trained_d0_0", "cond": "d0",
                "subset": "repetition", "stem": "repetition-01",
                "hyp": "アイ", "clean_end_hyp": 2,
                "omission_hyp_pos": [],
                **{k: 0 for k in ("omission", "repetition", "premature", "insertion", "collapse")},
            }) + "\n", encoding="utf-8")
            (root / "char_times.jsonl").write_text(json.dumps({
                "file": key, "duration": 2.0, "spans": [[0.0, 0.04], [0.04, 0.08]],
            }) + "\n", encoding="utf-8")
            trace_root = root / "tts_data"
            trace_dir = trace_root / "pre-trained_d0_0_trace"
            trace_dir.mkdir(parents=True)
            trace = {
                "sample_id": "repetition/repetition-01-0",
                "subset": "repetition", "stem": "repetition-01", "condition": "d0",
                "audio_status": "ok", "audio_duration_seconds": 0.08,
                "n_semantic_tokens": 2, "semantic_ids_model": [1, 2],
                "token_trace": {"selected_token_ids": [91, 100, 101, 92, 93],
                                "generated_token_ids": [91, 100, 101, 92, 93],
                                "eos_token_id": 93, "end_semantic_token_id": 92,
                                "p_end_semantic_model": [0.01, 0.1, 0.1, 0.7, 0.01],
                                "finish_reason": "eos"},
                "semantic_trace": [
                    {"semantic_index": i, "generation_step": i + 1,
                     "surprisal_model_nats": 1.5 + i, "p_end_semantic_model": 0.1}
                    for i in range(2)
                ],
            }
            (trace_dir / "inference_trace.jsonl").write_text(json.dumps(trace) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "audio duration"):
                load_all(root, trace_root, runs=("pre-trained_d0_0",))



if __name__ == "__main__":
    unittest.main()
