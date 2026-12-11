"""Token-weighted Kanade NLL and utterance bootstrap summaries."""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np

CATEGORIES = ("semantic", "end_semantic", "marker", "eos")


def _integer(value: int, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _validate_row(row: dict) -> None:
    if not isinstance(row, dict):
        raise ValueError("Each utterance must be a metric dictionary")
    try:
        for category in (*CATEGORIES, "primary", "label"):
            count_key = f"n_{category}"
            sum_key = "nll_all_sum" if category == "label" else f"nll_{category}_sum"
            count, total = row[count_key], row[sum_key]
            _integer(count, count_key, 1 if category in {"primary", "label"} else 0)
            if (isinstance(total, bool) or not isinstance(total, Real)
                    or not math.isfinite(total) or total < 0):
                raise ValueError(f"{sum_key} must be finite and nonnegative")
            if count == 0 and total != 0:
                raise ValueError(f"{sum_key} must be zero when {count_key} is zero")
        if row["n_primary"] != row["n_semantic"] + row["n_end_semantic"]:
            raise ValueError("Primary counts do not match semantic plus end-semantic")
        if row["n_label"] != sum(row[f"n_{c}"] for c in CATEGORIES):
            raise ValueError("Label count does not match category counts")
        for actual, expected in (
            (row["nll_primary_sum"], row["nll_semantic_sum"] + row["nll_end_semantic_sum"]),
            (row["nll_all_sum"], math.fsum(row[f"nll_{c}_sum"] for c in CATEGORIES)),
        ):
            if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError("NLL totals do not match category sums")
    except (KeyError, OverflowError) as exc:
        raise ValueError(f"Invalid utterance metrics: {exc}") from exc


def summarize_utterance(nll: np.ndarray, cats: list[str]) -> dict:
    """Sum supervised-token NLL, excluding marker/EOS from the primary metric."""
    values = np.asarray(nll, dtype=np.float64)
    if values.ndim != 1 or not values.size or len(values) != len(cats):
        raise ValueError("NLL and categories must be nonempty aligned one-dimensional sequences")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Token NLL must be finite and nonnegative")
    if any(c not in CATEGORIES for c in cats):
        raise ValueError("Unknown supervised-token category")
    categories = np.asarray(cats)
    row = {"n_label": int(values.size), "nll_all_sum": float(values.sum())}
    for category in CATEGORIES:
        selected = categories == category
        row[f"n_{category}"] = int(selected.sum())
        row[f"nll_{category}_sum"] = float(values[selected].sum())
    row["n_primary"] = row["n_semantic"] + row["n_end_semantic"]
    row["nll_primary_sum"] = row["nll_semantic_sum"] + row["nll_end_semantic_sum"]
    _validate_row(row)
    return row


def aggregate(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap whole utterances, recomputing the token-weighted ratio each draw."""
    _integer(n_boot, "n_boot", 1)
    _integer(seed, "seed")
    if not rows:
        raise ValueError("Cannot aggregate an empty set of utterances")
    for row in rows:
        _validate_row(row)
    num = np.asarray([row["nll_primary_sum"] for row in rows], dtype=np.float64)
    den = np.asarray([row["n_primary"] for row in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        indices = rng.integers(0, len(rows), size=len(rows))
        boots[i] = num[indices].sum() / den[indices].sum()
    result = {
        "n_utterances": len(rows),
        "primary_nll_micro": float(num.sum() / den.sum()),
        "primary_nll_micro_ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
        "primary_nll_macro": float(np.mean(num / den)),
        "all_label_nll_micro": float(
            sum(row["nll_all_sum"] for row in rows) / sum(row["n_label"] for row in rows)
        ),
        "tokens_primary": int(sum(row["n_primary"] for row in rows)),
    }
    for category in CATEGORIES:
        count = sum(row[f"n_{category}"] for row in rows)
        total = sum(row[f"nll_{category}_sum"] for row in rows)
        result[f"{category}_nll_micro"] = float(total / count) if count else None
        result[f"tokens_{category}"] = int(count)
    return result
