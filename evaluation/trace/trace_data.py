"""Read compact single-greedy inference traces for analysis."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from .. import RUNS, WAV_ROOT, SAMPLES_PER_RUN

TRACE_ROOT = WAV_ROOT


def first_end_step(record: dict) -> int | None:
    """Position of the first audio end token in the generated sequence."""
    token = record["token_trace"]
    ids = token["generated_token_ids"]
    end_id = token["end_semantic_token_id"]
    return ids.index(end_id) if end_id in ids else None


def _check(record: dict, run: str, location: str) -> None:
    condition = run.removeprefix("pre-trained_").rsplit("_", 1)[0]
    if record["condition"] != condition:
        raise ValueError(f"{location}: condition mismatch")
    if record["sample_id"] != f"{record['subset']}/{record['stem']}-0":
        raise ValueError(f"{location}: invalid sample_id")

    token = record["token_trace"]
    ids = token["generated_token_ids"]
    if ids != token["selected_token_ids"]:
        raise ValueError(f"{location}: generated/selected token mismatch")
    if len(ids) != len(token["p_end_semantic_model"]):
        raise ValueError(f"{location}: P(end_semantic) step length mismatch")
    reason = token["finish_reason"]
    if reason not in ("eos", "max_new_tokens_or_context_limit"):
        raise ValueError(f"{location}: invalid finish reason")
    if (reason == "eos") != (bool(ids) and ids[-1] == token["eos_token_id"]):
        raise ValueError(f"{location}: EOS and finish reason mismatch")
    if token["eos_token_id"] in ids[:-1]:
        raise ValueError(f"{location}: tokens after EOS")
    if record["audio_status"] not in ("ok", "silence_fallback"):
        raise ValueError(f"{location}: invalid audio status")

    n = record["n_semantic_tokens"]
    sem = record["semantic_trace"]
    if not isinstance(n, int) or n <= 0 or len(sem) != n:
        raise ValueError(f"{location}: inconsistent semantic trace length")
    end_step = first_end_step(record)
    if end_step is not None and end_step != n + 1:
        raise ValueError(f"{location}: first end_semantic does not follow audio tokens")
    if end_step is None and len(ids) != n + 1 + (reason == "eos"):
        raise ValueError(f"{location}: incomplete semantic trace length")
    if end_step is None and record["audio_status"] == "ok":
        raise ValueError(f"{location}: audio cannot be complete without end_semantic")


def iter_traces(trace_root: Path = TRACE_ROOT, runs: tuple[str, ...] | None = None) -> Iterator[dict]:
    """Yield validated records, adding canonical run from each trace directory."""
    for run in RUNS if runs is None else runs:
        if run not in RUNS:
            raise ValueError(f"Unknown run: {run}")
        path = Path(trace_root) / f"{run}_trace/inference_trace.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        count = 0
        sample_ids = set()
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                _check(record, run, f"{path}:{line_no}")
                if record["sample_id"] in sample_ids:
                    raise ValueError(f"{path}:{line_no}: duplicate sample_id {record['sample_id']}")
                sample_ids.add(record["sample_id"])
                record["run"] = run
                count += 1
                yield record
        if count == 0:
            raise ValueError(f"Empty trace: {path}")


def expected_lengths(traces, *, strict: bool = False) -> dict[tuple[str, str], float]:
    """Reference audio lengths: median of completed D0 sections for each text."""
    lengths = defaultdict(list)
    ids_by_run = defaultdict(set)
    for record in traces:
        ids_by_run[record["run"]].add(record["sample_id"])
        if record["condition"] == "d0" and first_end_step(record) is not None:
            lengths[(record["subset"], record["stem"])].append(record["n_semantic_tokens"])
    if not lengths:
        raise ValueError("No completed D0 audio lengths")
    if strict:
        if set(ids_by_run) != set(RUNS) or any(len(ids_by_run[run]) != SAMPLES_PER_RUN for run in RUNS):
            raise ValueError("Table 4 requires all 21 runs with 100 unique samples each")
        reference = ids_by_run[RUNS[0]]
        if any(ids_by_run[run] != reference for run in RUNS[1:]):
            raise ValueError("Sample IDs differ across runs")
        if len(lengths) != SAMPLES_PER_RUN or any(len(values) != 3 for values in lengths.values()):
            raise ValueError("Expected lengths require three completed D0 audio sections per text")
    return {key: statistics.median(values) for key, values in lengths.items()}
