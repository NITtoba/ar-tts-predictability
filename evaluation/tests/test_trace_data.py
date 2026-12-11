"""Integrity checks for the current single-generation trace format."""

import json

import pytest

from evaluation.tests.test_audio_boundary_measurement import record
from evaluation.trace.trace_data import iter_traces


def test_trace_reader_checks_lengths_and_duplicates(tmp_path):
    run = 'pre-trained_d0_0'
    path = tmp_path / f'{run}_trace/inference_trace.jsonl'
    path.parent.mkdir(parents=True)
    valid = record('repetition/repetition-01-0')

    def write(rows):
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    write([valid])
    assert next(iter_traces(tmp_path, runs=(run,)))['sample_id'] == valid['sample_id']
    write([{**valid, 'token_trace': {**valid['token_trace'],
                                      'p_end_semantic_model': [0.1]}}])
    with pytest.raises(ValueError, match='step length'):
        list(iter_traces(tmp_path, runs=(run,)))
    write([valid, valid])
    with pytest.raises(ValueError, match='duplicate sample_id'):
        list(iter_traces(tmp_path, runs=(run,)))
    write([{**valid, 'condition': 'd1'}])
    with pytest.raises(ValueError, match='condition mismatch'):
        list(iter_traces(tmp_path, runs=(run,)))
    missing = dict(valid)
    del missing['token_trace']
    write([missing])
    with pytest.raises(KeyError, match='token_trace'):
        list(iter_traces(tmp_path, runs=(run,)))
