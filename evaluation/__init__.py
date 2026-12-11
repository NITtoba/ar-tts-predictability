"""Evaluation of token representations and TTS models."""

from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = DATA_ROOT / "results"
REPRO_RESULTS = DATA_ROOT / "output_dirs/reproduction/results"
RESULT_ROOT = DATA_ROOT / "J-HARD-TTS-Eval/tts_inference/result"
WAV_ROOT = DATA_ROOT / "J-HARD-TTS-Eval/tts_inference/tts_data"

CONDITIONS = ("d0", "d1", "d2", "i1", "i2", "i3", "static")
SEEDS = ("0", "42", "271828")
SUBSETS = ("repetition", "continuation")
FLAGS = ("omission", "repetition", "premature", "insertion", "collapse")
RUNS = tuple(f"pre-trained_{cond}_{seed}" for cond in CONDITIONS for seed in SEEDS)
SAMPLES_PER_SUBSET = 50
SAMPLES_PER_RUN = len(SUBSETS) * SAMPLES_PER_SUBSET
