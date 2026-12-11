"""Utterance-level binomial GLMM fitted by variational Bayes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from .. import DATA_ROOT, RESULTS_ROOT, REPRO_RESULTS, RUNS, SUBSETS, SAMPLES_PER_SUBSET
from ..nll.summaries import load_run_nll

FFR_DIR = RESULTS_ROOT / "ffr"
CORPORA_DIR = DATA_ROOT / "J-HARD-TTS-Eval/corpora"


def load_text_lengths():
    lengths = {}
    for subset in SUBSETS:
        lines = (CORPORA_DIR / f"{subset}.txt").read_text(encoding="utf-8").splitlines()
        if len(lines) != SAMPLES_PER_SUBSET:
            raise ValueError(f"Unexpected number of input texts: {subset}")
        for line in lines:
            _, _, filename, text = line.split("|", 3)
            key = (subset, Path(filename).stem)
            if key in lengths or not text:
                raise ValueError(f"Duplicate or empty input text: {key}")
            lengths[key] = len(text)
    return lengths


def glmm_analysis(run_nll, ffr_dir=FFR_DIR):
    lengths = load_text_lengths()
    data = pd.read_csv(ffr_dir / "utterance_flags.csv", dtype={"seed": str})
    keys = list(zip(data["run"], data["subset"], data["stem"]))
    expected = {(run, subset, stem) for run in RUNS for subset, stem in lengths}
    if (len(keys) != len(expected) or set(keys) != expected
            or not (data["run"] == "pre-trained_" + data["cond"] + "_" + data["seed"]).all()
            or not data["failure"].isin([0, 1]).all()):
        raise ValueError("Invalid utterance-level failure data")
    data["nll"] = data["run"].map(run_nll)
    data["text_id"] = data["subset"] + "/" + data["stem"]
    data["text_length"] = [lengths[(subset, stem)] for subset, stem in zip(data["subset"], data["stem"])]
    scaling = {}
    for column in ("nll", "text_length"):
        mean = float(data[column].mean())
        sd = float(data[column].std(ddof=0))
        if sd == 0:
            raise ValueError(f"Cannot standardize constant {column}")
        data[f"{column}_z"] = (data[column] - mean) / sd
        scaling[column] = {"mean": mean, "sd": sd}

    formula = "failure ~ nll_z + C(subset) + text_length_z"
    random_effects = {"text": "0 + C(text_id)", "run": "0 + C(run)"}
    model = BinomialBayesMixedGLM.from_formula(
        formula, random_effects, data, fe_p=2.0, vcp_p=1.0
    )
    np.random.seed(0)
    result = model.fit_vb()
    if not result.optim_retvals["success"]:
        raise RuntimeError(f"GLMM did not converge: {result.optim_retvals['message']}")

    def effect(mean, sd):
        margin = norm.ppf(0.975) * sd
        return {
            "posterior_mean": float(mean),
            "posterior_sd": float(sd),
            "odds_ratio": float(np.exp(mean)),
            "odds_ratio_credible_interval_95": np.exp([mean - margin, mean + margin]).tolist(),
        }

    return {
        "formula": formula,
        "random_effects": random_effects,
        "family": "binomial",
        "link": "logit",
        "method": "variational Bayes",
        "nll_metric": "primary_nll_micro",
        "n_observations": len(data),
        "n_models": data["run"].nunique(),
        "n_texts": data["text_id"].nunique(),
        "standardization": scaling,
        "text_length_unit": "characters (original input text)",
        "fe_p": 2.0,
        "vcp_p": 1.0,
        "seed": 0,
        "converged": True,
        "fixed_effects": {
            name: effect(mean, sd)
            for name, mean, sd in zip(model.exog_names, result.fe_mean, result.fe_sd)
        },
        "random_effects_log_sd": {
            name: {"posterior_mean": float(mean), "posterior_sd": float(sd)}
            for name, mean, sd in zip(model.vcp_names, result.vcp_mean, result.vcp_sd)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nll-dir", type=Path, default=RESULTS_ROOT / "nll")
    parser.add_argument("--ffr-dir", type=Path, default=FFR_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPRO_RESULTS / "ffr")
    args = parser.parse_args()
    result = glmm_analysis(load_run_nll(args.nll_dir), args.ffr_dir)
    path = args.out_dir / "glmm.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
