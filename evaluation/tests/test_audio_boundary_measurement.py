"""The first end_semantic defines audio; EOS ends text generation only."""

import csv
import json

import pytest

from evaluation import RUNS
from evaluation.trace.trace_data import iter_traces, expected_lengths


START, END, EOS = 91, 92, 93


def record(sample_id, *, n=3, complete=True, eos=True, trailing=(), condition='d0'):
    audio = list(range(100, 100 + n))
    generated = [START, *audio]
    if complete:
        generated.append(END)
        generated.extend(trailing)
    if eos:
        generated.append(EOS)
    probs = [0.01] + [0.1] * n + ([0.7] if complete else [])
    probs += [0.99] * len(trailing)
    if eos:
        probs.append(0.99)
    return {
        'sample_id': sample_id,
        'subset': sample_id.split('/')[0],
        'stem': sample_id.split('/')[1].rsplit('-', 1)[0],
        'condition': condition,
        'audio_status': 'ok' if complete else 'silence_fallback',
        'n_semantic_tokens': n,
        'semantic_trace': [
            {'semantic_index': i, 'generation_step': i + 1,
             'surprisal_model_nats': 0.5 + i, 'p_end_semantic_model': 0.1,
             'p_eos_model': 0.001}
            for i in range(n)
        ],
        'token_trace': {
            'generated_token_ids': generated,
            'selected_token_ids': generated,
            'end_semantic_token_id': END,
            'eos_token_id': EOS,
            'p_eos_model': [0.001] * len(generated),
            'p_end_semantic_model': probs,
            'finish_reason': 'eos' if eos else 'max_new_tokens_or_context_limit',
        },
    }


def write_traces(root, run, rows):
    path = root / f'{run}_trace/inference_trace.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def test_first_boundary_is_only_audio_ending_even_if_eos_missing(tmp_path):
    run = 'pre-trained_d0_0'
    row = record('repetition/a-0', n=3, eos=False, trailing=[END, 777, END, 101])
    write_traces(tmp_path, run, [row])
    from evaluation.trace.trace_data import first_end_step
    loaded = list(iter_traces(tmp_path, runs=(run,)))
    assert first_end_step(loaded[0]) == 4
    assert loaded[0]['n_semantic_tokens'] == 3
    assert len(loaded[0]['token_trace']['generated_token_ids']) == 9


def test_trace_reader_detects_inconsistent_audio_boundary(tmp_path):
    run = 'pre-trained_d0_0'
    row = record('repetition/a-0', complete=True)
    row['n_semantic_tokens'] += 1
    write_traces(tmp_path, run, [row])
    with pytest.raises(ValueError, match='semantic trace length|end_semantic'):
        list(iter_traces(tmp_path, runs=(run,)))


def test_no_audio_boundary_but_eos_does_not_become_complete(tmp_path):
    run = 'pre-trained_d0_0'
    row = record('repetition/a-0', n=8, complete=False, eos=True)
    write_traces(tmp_path, run, [row])
    from evaluation.trace.trace_data import first_end_step
    assert first_end_step(next(iter_traces(tmp_path, runs=(run,)))) is None


def test_baseline_reference_uses_only_completed_audio_and_requires_three(tmp_path):
    baseline = [
        {**record('repetition/a-0', n=n, complete=done), 'run': f'pre-trained_d0_{seed}'}
        for seed, n, done in [('0', 2, True), ('42', 50, False), ('271828', 6, True)]
    ]
    assert expected_lengths(baseline)[('repetition', 'a')] == 4  # missing boundary is NOT 50
    # Full experiment must not silently change the three-seed definition.
    from evaluation import SAMPLES_PER_RUN
    all_rows = []
    for run in RUNS:
        condition = run.removeprefix('pre-trained_').rsplit('_', 1)[0]
        seed = run.rsplit('_', 1)[1]
        for i in range(SAMPLES_PER_RUN):
            incomplete = condition == 'd0' and seed == '42' and i == 0
            all_rows.append({**record(f'repetition/s{i}-0', complete=not incomplete,
                                       condition=condition), 'run': run})
    with pytest.raises(ValueError, match='three completed D0'):
        expected_lengths(all_rows, strict=True)


def test_overrun_ignores_tokens_after_first_end_and_uses_end_probability(tmp_path):
    from evaluation.trace.end_semantic_hazard import analyze_hazard, write_outputs
    run = 'pre-trained_d0_0'
    normal = record('repetition/a-0', n=3, eos=False, trailing=[END, 101, END])
    long = record('repetition/b-0', n=8, eos=True, trailing=[END])
    incomplete = record('repetition/c-0', n=10, complete=False, eos=True)
    # 1st end marker at step 4 / 9; all later values are 0.99 and must be ignored.
    write_traces(tmp_path, run, [normal, long, incomplete])
    traces = list(iter_traces(tmp_path, runs=(run,)))
    result = analyze_hazard(traces, {('repetition', 'a'): 4, ('repetition', 'b'): 4,
                                     ('repetition', 'c'): 4})
    d0 = result['d0']
    assert d0['n_completed'] == 2
    assert d0['audio_unfinished_count'] == 1
    assert d0['overrun'] == 1
    assert d0['ratios'] == [0.75, 2.0]
    assert d0['p_end_at_audio_end'] == [0.7, 0.7]
    assert d0['opportunity']['normal'] == [0.7]
    assert d0['opportunity']['overrun'] == [0.1]
    write_outputs(result, tmp_path)
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        'pre-trained_d0_0_trace', 'table6.csv'
    ]
    with (tmp_path / 'table6.csv').open() as stream:
        row = next(csv.DictReader(stream))
    assert row['n_completed'] == '2'
    assert row['audio_unfinished_count'] == '1'
    assert float(row['overrun_rate']) == 0.5
    assert float(row['normal_max_p_end_semantic_median']) == 0.7
    assert float(row['overrun_max_p_end_semantic_median']) == 0.1
    assert float(row['audio_end_p_end_semantic_median']) == 0.7


def test_end_probability_cutoff_includes_boundary_only_if_tau_within_1_3():
    from evaluation.trace.end_semantic_hazard import analyze_hazard
    row = record('repetition/a-0', n=7, eos=False, trailing=[END])
    row['run'] = 'pre-trained_d0_0'
    result = analyze_hazard([row], {('repetition', 'a'): 4})
    assert result['d0']['opportunity']['overrun'] == [0.1]
    assert result['d0']['p_end_at_audio_end'] == [0.7]


def test_complete_21_run_pipeline_for_overrun(tmp_path):
    """Run the overrun analysis against 2100 synthetic utterances."""
    from evaluation import SAMPLES_PER_RUN
    from evaluation.trace.end_semantic_hazard import main as overrun_main
    import sys

    trace_root = tmp_path / 'tts_data'
    for run in RUNS:
        condition = run.removeprefix('pre-trained_').rsplit('_', 1)[0]
        data = []
        for number in range(SAMPLES_PER_RUN):
            incomplete = condition == 'i2' and number == 1
            missing_eos = condition == 'i2' and number == 0
            data.append(record(f'repetition/item{number}-0', n=3, condition=condition,
                               complete=not incomplete, eos=not missing_eos,
                               trailing=[END, 111, END] if missing_eos else ()))
        write_traces(trace_root, run, data)

    output = tmp_path / 'output'
    args = ['--trace-root', str(trace_root), '--out-dir', str(output)]
    previous = sys.argv
    try:
        sys.argv = ['end_semantic_hazard', *args]
        overrun_main()
    finally:
        sys.argv = previous

    with (output / 'table6.csv').open() as stream:
        overrun_stats = {r['condition']: r for r in csv.DictReader(stream)}
    assert int(overrun_stats['i2']['n_completed']) == 3 * (SAMPLES_PER_RUN - 1)
    assert int(overrun_stats['i2']['audio_unfinished_count']) == 3
    assert float(overrun_stats['i2']['audio_end_p_end_semantic_median']) == 0.7
