"""Load comparable full-heldout NLL summaries for all training runs."""

import json
import math
import re
from itertools import product

from .. import CONDITIONS, SEEDS


def load_run_nll(nll_dir):
    values = {}
    reference = None
    for condition, seed in product(CONDITIONS, SEEDS):
        run = f"emilia_{condition}_{seed}"
        path = nll_dir / f"{run}_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        value = float(summary["primary_nll_micro"])
        split_hash = summary["split_manifest_heldout_indices_sha256"]
        tokens = summary["tokens_primary"]
        if (summary["run"] != run or summary["n_utterances"] != 4124
                or summary["limit"] is not None or summary["skipped_too_long"]
                or type(tokens) is not int or tokens <= 0
                or not isinstance(split_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", split_hash)
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"Invalid NLL summary: {path}")
        identity = (split_hash, tokens)
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError(f"Inconsistent heldout split or token count: {path}")
        values[f"pre-trained_{condition}_{seed}"] = value
    return values
