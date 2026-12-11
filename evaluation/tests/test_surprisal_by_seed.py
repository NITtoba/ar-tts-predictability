import numpy as np
from evaluation.trace.surprisal_by_seed import seed_statistics, collect_windows


def test_seed_statistics_weights_each_seed_equally():
    seed_windows = {'0': [np.full(41, 1.), np.full(41, 3.)],
                    '42': [np.full(41, 8.)]}
    mean, std, counts = seed_statistics(seed_windows)
    np.testing.assert_allclose(mean, 5.)
    np.testing.assert_allclose(std, 3.)
    assert counts == {'0': 2, '42': 1}


def test_collection_uses_complete_windows_and_control_actual_seed():
    flags = dict(premature=False, collapse=False, omission=False, repetition=False, insertion=False)
    common = dict(cond='d0', subset='repetition', stem='a', omission_pos=[])
    failed = dict(common, seed='0', n_sem=61, s=np.ones(61), spans=[[0, 1.2]],
                  clean_end_hyp=1, flags={**flags, 'collapse': True})
    control = dict(common, seed='42', n_sem=61, s=np.full(61, 2.), spans=[],
                   clean_end_hyp=0, flags=flags)
    short = dict(control, seed='271828', s=np.ones(40), n_sem=40)
    result = collect_windows([failed, control, short])['d0']
    assert list(result['failure']) == ['0']
    assert list(result['control']) == ['42']
    np.testing.assert_array_equal(result['control']['42'][0], np.full(41, 2.))


def test_complete_window_requires_both_endpoints():
    from evaluation.trace.surprisal_by_seed import complete_window

    values = np.arange(50, dtype=float)
    assert complete_window(values, 19) is None
    assert complete_window(values, 30) is None
    np.testing.assert_array_equal(complete_window(values, 20), np.arange(41))
    np.testing.assert_array_equal(complete_window(values, 29), np.arange(9, 50))


def test_attach_seeds_from_corresponding_complete_traces():
    from evaluation.trace.surprisal_by_seed import attach_seeds
    rows = [dict(cond='d0', subset='repetition', stem='a'),
            dict(cond='d0', subset='repetition', stem='a')]
    traces = [dict(condition='d0', subset='repetition', stem='a', audio_status='ok', run='pre-trained_d0_0'),
              dict(condition='d0', subset='repetition', stem='skip', audio_status='silence_fallback', run='pre-trained_d0_0'),
              dict(condition='d0', subset='repetition', stem='a', audio_status='ok', run='pre-trained_d0_42')]
    assert [row['seed'] for row in attach_seeds(rows, traces)] == ['0', '42']
    assert 'seed' not in rows[0]


def test_attach_seeds_rejects_different_row_order():
    import pytest
    from evaluation.trace.surprisal_by_seed import attach_seeds
    rows = [dict(cond='d0', subset='repetition', stem='a')]
    traces = [dict(condition='d0', subset='repetition', stem='b', audio_status='ok', run='pre-trained_d0_0')]
    with pytest.raises(ValueError, match='mismatch'):
        attach_seeds(rows, traces)


def test_common_limits_include_every_condition_and_seed_variation():
    from evaluation.trace.surprisal_by_seed import common_y_limits
    groups = {
        'd0': {'failure': {'0': [np.full(41, 2.)], '42': [np.full(41, 4.)]}, 'control': {}},
        'd1': {'failure': {'0': [np.full(41, 6.)], '42': [np.full(41, 10.)]}, 'control': {}},
    }
    lower, upper = common_y_limits(groups)
    assert lower <= 2.0
    assert upper >= 10.0


def test_surprisal_commands_default_to_new_output_directory(monkeypatch):
    import sys
    from evaluation import REPRO_RESULTS, RESULTS_ROOT
    from evaluation.trace import surprisal_all_conditions, surprisal_by_seed

    for module in (surprisal_all_conditions, surprisal_by_seed):
        captured = {}
        monkeypatch.setattr(sys, 'argv', ['surprisal'])
        def load_all(input_dir, trace_root):
            captured['input'] = input_dir
            return []

        monkeypatch.setattr(module, 'load_all', load_all)
        monkeypatch.setattr(module, 'iter_traces', lambda trace_root: [])
        monkeypatch.setattr(module, 'attach_seeds', lambda rows, traces: [])
        monkeypatch.setattr(module, 'collect_windows', lambda rows: {})
        monkeypatch.setattr(module, 'plot_groups', lambda groups, out_dir: captured.update(output=out_dir))
        module.main()
        assert captured['input'] == RESULTS_ROOT / 'failure_onset'
        assert captured['output'] == REPRO_RESULTS / 'surprisal'
