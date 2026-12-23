"""Scientific protocol invariants; mocked fits are never numerical evidence."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

import scripts.calibrate_neural_development as calibration


def test_library_constants_device_and_seeds_are_bound_without_mutating_templates():
    import numpy as np
    import run_benchmark as runner

    for model in calibration.METHODS:
        template = dict(model=model, model_params=dict(use_dataset_function_set=True,
                                                      search_space_policy='declared'), seed=0)
        candidates = calibration.candidate_settings(model)
        assert len(candidates) == 8 and candidates[0]['parameters'] == {}
        original = copy.deepcopy(template)
        case = calibration.bind_case(template, candidates[1], 2)
        assert case['seed'] == 2 and template == original
        assert 'random_state' not in case['model_params']
        params = runner._dataset_search_space(case['model_params'],
                                             {'benchmark_function_set': list(calibration.GRAMMAR)}, model)
        if model == 'physo':
            assert 'seed' not in params
            assert len(params['free_consts_names']) in (1, 3)
            initial = np.asarray(params['free_consts_init_val'], dtype=float)
            assert initial.shape == (len(params['free_consts_names']),) and np.isfinite(initial).all()
            assert params['fixed_consts'] == []
            assert params['op_names'] == list(calibration.GRAMMAR[:-1])
        else:
            assert params['seed'] == 2
        if model == 'dso':
            assert 'const' in params['function_set'] and 'div' in params['function_set']
        if model == 'symbolicgpt':
            from kd.model.kd_symbolicgpt import KD_SymbolicGPT
            assert KD_SymbolicGPT(**params).allow_constants is True
            assert 'sqrt' in params['op_list']


def test_loaded_sr_fixture_runs_real_scoring_and_preserves_holdout_metadata(tmp_path, monkeypatch):
    import numpy as np
    import run_benchmark as runner

    original = calibration.generated_problem('polynomial', 71821)
    fixture = tmp_path / 'fixture.npz'
    np.savez(fixture, **{k: original[k] for k in ('X_train', 'X_test', 'y_train', 'y_test')})
    problem = calibration.load_sr_problem(dict(fixture_path=str(fixture), fixture='polynomial', data_seed=71821))
    class FixedModel:
        best_expression_ = 'x1'
        def fit(self, X, y):
            assert np.array_equal(X, original['X_train'])
            return self
        def predict(self, X):
            assert np.array_equal(X, original['X_test'])
            return X[:, 0]
    monkeypatch.setattr(runner, '_new_model', lambda *args: FixedModel())
    result = calibration.evaluate_development_problem(problem, {
        'model': 'dso', 'model_params': {}, 'task': 'sr', 'dataset': 'generated_sr_development', 'evaluation': {}})
    assert result['split'] == original['split']
    assert result['n_train'] == 512 and result['n_test'] == 256
    assert np.isfinite(result['test_nrmse'])
    assert result['algebraic_evaluation_status'] == 'disabled_development_selection'


@pytest.mark.parametrize('task,expected_count', [('sr', 204), ('ode', 210)])
def test_dispatch_audit_resume_and_failed_probe_gate(tmp_path, monkeypatch, task, expected_count):
    import kd.benchmark_execution as execution

    fixtures = list(calibration.FORMULAS) if task == 'sr' else list(calibration.SYSTEMS)
    models = list(calibration.METHODS)
    protocol = dict(task=task, models=models, data_seed_base=71821 if task == 'sr' else 61729,
                    templates={m: {'model': m, 'model_params': {}, 'device': 'cuda:0'} for m in models},
                    candidates={m: calibration.candidate_settings(m) for m in models},
                    method_variants=calibration.VARIANTS, resources={},
                    assets={f'{f}:{s}': {'path': 'unused'} for f in fixtures for s in range(3)},
                    screen={'fixtures': fixtures[:4] if task == 'sr' else fixtures, 'seeds': [0], 'seconds': 60},
                    confirm={'fixtures': fixtures, 'seeds': [0, 1, 2], 'seconds': 300, 'top_k': 2})
    monkeypatch.setattr(calibration, 'load_protocol', lambda _: protocol)
    monkeypatch.setattr(execution, 'execution_policy', lambda *a, **k: {})
    dispatched = []
    counts = dict(zip(calibration.SYSTEMS, [2, 2, 3, 2, 1]))

    def supervise(command, **kwargs):
        path = Path(command[-1])
        job = json.loads(path.read_text())
        dispatched.append(job)
        # Candidate zero always fails. It must stay in the denominator and
        # cannot displace either fully valid candidate in confirmation.
        result = {'status': 'error'} if job['candidate_index'] == 0 else {
            'status': 'ok', 'test_nrmse': .01*job['candidate_index'], 'expression_complexity': 1}
        if task == 'ode' and result['status'] == 'ok':
            result['targets'] = [dict(status='ok', test_nrmse=.01*job['candidate_index'], complexity=1)
                                 for _ in range(counts[job['system']])]
        calibration.write(path.parent / 'worker_result.json', result)
        return dict(returncode=0, timeout_phase=None, resource_limit=None)

    monkeypatch.setattr(execution, 'supervise', supervise)
    calibration.write(tmp_path / 'probe_summary.json', {'checks': {m: {'passed': False} for m in models}})
    with pytest.raises(ValueError, match='passing deployment probes'):
        calibration.run(tmp_path)
    assert not dispatched
    calibration.write(tmp_path / 'probe_summary.json', {'checks': {m: {'passed': True} for m in models}})
    calibration.run(tmp_path)
    assert len(dispatched) == expected_count
    keys = [calibration.tuple_key(j) for j in dispatched]
    expected = {
        (m, 'screen', i, f, 0, protocol['data_seed_base'])
        for m in models for i in range(8) for f in protocol['screen']['fixtures']
    } | {
        (m, 'confirm', i, f, s, protocol['data_seed_base']+s)
        for m in models for i in (1, 2) for f in fixtures for s in range(3)
    }
    assert len(keys) == len(set(keys)) and set(keys) == expected
    audit = json.loads((tmp_path / 'completion_audit.json').read_text())
    assert audit['expected_jobs'] == audit['actual_jobs'] == expected_count
    assert not any(audit[k] for k in ('missing_tuples', 'extra_tuples', 'duplicates', 'unfinished'))
    for m in models:
        recommendation = json.loads((tmp_path / f'{m}_recommendation.json').read_text())
        assert recommendation['selected']['candidate_index'] == 1
        assert recommendation['selected']['expected_rhs'] == (18 if task == 'sr' else 30)
    before = {p: p.read_bytes() for p in (tmp_path / 'trials').glob('*/result.json')}
    calibration.run(tmp_path)
    assert len(dispatched) == expected_count
    assert all(p.read_bytes() == content for p, content in before.items())


def test_changed_fixture_is_rejected_before_dispatch(tmp_path, monkeypatch):
    import kd.benchmark_identity as identity
    fixture = tmp_path / 'data.npz'
    fixture.write_bytes(b'changed')
    protocol = dict(script_sha256=hashlib.sha256(Path(calibration.__file__).read_bytes()).hexdigest(),
                    source_fingerprint={'sha256': 'source'},
                    assets={'a:0': {'path': str(fixture), 'sha256': hashlib.sha256(b'original').hexdigest()}})
    calibration.write(tmp_path / 'protocol.json', protocol)
    monkeypatch.setattr(identity, 'source_fingerprint', lambda _: {'sha256': 'source'})
    with pytest.raises(ValueError, match='fixture changed'):
        calibration.load_protocol(tmp_path)


@pytest.mark.parametrize('model', calibration.EXTENDED_METHODS)
def test_extended_candidates_bind_native_seeds_and_budgets(model):
    template = dict(model=model, model_params={}, run_params={'dscv_epochs': 100})
    original = copy.deepcopy(template)
    candidates = calibration.candidate_settings(model)
    assert len(candidates) == 8 and candidates[0]['parameters'] == {}
    assert candidates == calibration.candidate_settings(model)
    bound = calibration.bind_case(template, candidates[1], 2)
    assert template == original
    assert bound['model_params']['random_state' if model == 'llmsr' else 'seed'] == 2
    if model == 'dscv':
        assert bound['run_params']['dscv_epochs'] == bound['model_params']['n_iterations']
    elif model == 'e2e':
        from kd.model.kd_e2e import E2ETransformerModel
        E2ETransformerModel(**bound['model_params'])
    else:
        from kd.model.kd_llmsr import KD_LLMSR
        KD_LLMSR(**bound['model_params'])


@pytest.mark.parametrize('model', calibration.EXTENDED_METHODS)
def test_extended_prepare_requires_assets_and_declares_grammar_boundary(tmp_path, monkeypatch, model):
    import kd.benchmark_identity as identity
    from kd.benchmark_resources import slot_policy
    monkeypatch.setattr(calibration.os, 'sched_getaffinity', lambda _: {36, 37, 38, 39}, raising=False)
    monkeypatch.setattr(identity, 'source_fingerprint', lambda _: {'sha256': 'source'})
    monkeypatch.setattr(identity, 'environment_fingerprint', lambda: {'sha256': 'env'})
    with pytest.raises(ValueError, match='explicit runtime'):
        calibration.prepare(tmp_path / 'missing', 'sr', [model])
    asset = tmp_path / 'asset'
    asset.write_bytes(b'immutable asset')
    runtime = dict(resources=slot_policy('cpu' if model == 'dscv' else 'gpu', cpus=[36,37,38,39]),
                   asset_files={'identity': str(asset)}, resource_note='Test bindings, no real inference')
    calibration.prepare(tmp_path / 'batch', 'sr', [model], runtime)
    protocol = calibration.load_protocol(tmp_path / 'batch')
    assert protocol['version'] == 'extended-native-development-v1'
    assert 'native vocabularies' in protocol['grammar_scope']
    assert protocol['screen']['seconds'] == 60 and protocol['confirm']['seconds'] == 300
    assert protocol['confirm']['seeds'] == [0, 1, 2]
    params = protocol['templates'][model]['model_params']
    if model in ('e2e', 'llmsr'):
        assert 'use_dataset_function_set' not in params
    assert protocol['assets']['runtime:identity']['sha256'] == hashlib.sha256(asset.read_bytes()).hexdigest()
    asset.write_bytes(b'changed asset')
    with pytest.raises(ValueError, match='fixture changed'):
        calibration.load_protocol(tmp_path / 'batch')
