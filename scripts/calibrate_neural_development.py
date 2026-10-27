"""Frozen, serial SR/ODE development selection for the three neural adapters.

Reuses the existing development data and objectives. Does not read formal
observations or change baseline defaults. Each task has its own selection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.calibrate_ode_sindy_development import (
    DATA_SEEDS, SYSTEMS, digest, evaluate_development_problem, evaluate_job,
    rank_candidates as rank_ode, write,
)
from scripts.calibrate_sr_development import FORMULAS, GRAMMAR, generated_problem, rank_candidates as rank_sr

METHODS = ('dso', 'physo', 'symbolicgpt')
VARIANTS = {
    'dso': 'Repository PyTorch port, not the original TensorFlow 1 implementation; numerical fidelity not established.',
    'physo': 'Dimensionless variables, targets and constants; CPU expression evaluation in a reserved GPU slot. Control has no free constants; grid explicitly adds 1 or 3. Grid permits length-1 expressions.',
    'symbolicgpt': 'Repository adaptation: fresh synthetic-corpus pretraining per fit, charged to fit budget; no external pretrained checkpoint or within-case reuse. Conditioning cap does not reduce constant-fit/scoring samples.',
}


def candidate_settings(model):
    if model == 'dso':
        grid = [dict(batch_size=batch, max_length=length, epsilon=risk,
                     n_samples=2000000, learning_rate=.005, n_cores_batch=1)
                for batch, length, risk in itertools.product((64, 128), (16, 24), (.05, .1))]
    elif model == 'physo':
        grid = []
        for batch, length, constants in itertools.product((64, 128), (16, 24), (1, 3)):
            names = [f'c{i}' for i in range(constants)]
            grid.append(dict(
                free_consts_names=names, free_consts_init_val=[1. for _ in names],
                free_consts_units=[[0, 0, 0] for _ in names], epochs=None,
                run_config_overrides={
                    'learning_config': {'batch_size': batch, 'max_time_step': length},
                    'priors_config': [
                        ['HardLengthPrior', {'min_length': 1, 'max_length': length}],
                        ['SoftLengthPrior', {'length_loc': 8, 'scale': 5}],
                        ['NoUselessInversePrior', None],
                        ['PhysicalUnitsPrior', {'prob_eps': 1.1920928955078125e-7}],
                        ['NestedFunctions', {'functions': ['exp'], 'max_nesting': 1}],
                        ['NestedFunctions', {'functions': ['log'], 'max_nesting': 1}],
                        ['NestedTrigonometryPrior', {'max_nesting': 1}],
                    ]}))
    elif model == 'symbolicgpt':
        grid = [dict(pretrain_corpus_size=corpus, max_conditioning_points=points,
                     pretrain_time_fraction=fraction, pretrain_epochs=50,
                     num_candidates=200, candidate_batch_size=32,
                     cache_dataset_tensors=True, dataloader_workers=0)
                for corpus, points, fraction in itertools.product((300, 1000), (128, 256), (.4, .6))]
    else:
        raise ValueError(model)
    indices = sorted(random.Random(61729).sample(range(len(grid)), 7))
    return [{'label': 'baseline_control', 'parameters': {}}] + [
        {'label': f'candidate_{i:02d}', 'parameters': grid[i]} for i in indices]


def bind_case(template, candidate, seed):
    case = copy.deepcopy(template)
    case['seed'] = seed
    case['model_params'].update(copy.deepcopy(candidate['parameters']))
    # PhySO accepts no seed keyword; the worker seeds numpy/python/torch.
    if case['model'] in ('dso', 'symbolicgpt'):
        case['model_params']['seed'] = seed
    return case


def rank(rows, protocol, model, stage):
    spec = protocol[stage]
    if protocol['task'] == 'ode':
        return rank_ode(rows, protocol['candidates'][model], spec['fixtures'])
    ranked = rank_sr(rows, len(spec['fixtures']) * len(spec['seeds']))
    return [dict(candidate_index=r['config_index'], label=protocol['candidates'][model][r['config_index']]['label'],
                 ok_rhs=r['valid'], failed_rhs=r['failures'], expected_rhs=r['expected'],
                 mean_selection_loss=r['loss']) for r in ranked]


def prepare(output, task, models):
    import numpy as np
    import run_benchmark as runner
    from kd.benchmark_identity import environment_fingerprint, source_fingerprint
    from kd.benchmark_resources import slot_policy

    if output.exists():
        raise FileExistsError(output)
    if task not in ('sr', 'ode') or not models or len(set(models)) != len(models) or set(models) - set(METHODS):
        raise ValueError('Choose one task and distinct supported methods')
    cpus = sorted(os.sched_getaffinity(0))[:4]
    resource = slot_policy('gpu', cpus=cpus, memory_limit_mb=8192)
    catalog, _ = runner.dataset_catalog()
    templates = {case['model']: case for case in runner.build_experiments(
        catalog, tasks=[task], models=models,
        datasets=['Koza-2' if task == 'sr' else 'ode_core_oscillator'], profile='full')}
    if set(templates) != set(models):
        raise ValueError('Missing task templates')
    for model, case in templates.items():
        case.update(dataset=f'generated_{task}_development', ground_truth=None, evaluation={}, device='cuda:0')
        case['model_params'].update(use_dataset_function_set=True, search_space_policy='declared')
        case['run_params'].update(test_size=.25, max_train_samples=None)
        case['task_grammar'] = list(GRAMMAR)
        if model == 'physo':
            case['model_params'].update(execution_device='cpu', parallel_mode=False)
        else:
            case['model_params']['device'] = 'cuda:0'
        if model == 'symbolicgpt':
            case['model_params'].update(reuse_pretraining_within_case=False, allow_constants=True)
    output.mkdir(parents=True)
    assets = {}
    if task == 'sr':
        for name, seed in itertools.product(FORMULAS, range(3)):
            problem = generated_problem(name, 71821 + seed)
            path = output / f'{name}_{seed}.npz'
            np.savez_compressed(path, **{key: problem[key] for key in ('X_train', 'X_test', 'y_train', 'y_test')})
            assets[f'{name}:{seed}'] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    fixtures = list(FORMULAS) if task == 'sr' else list(SYSTEMS)
    protocol = dict(
        version='neural-development-v1', task=task, models=models, formal_run_ready=False,
        templates=templates, candidates={m: candidate_settings(m) for m in models},
        method_variants={m: VARIANTS[m] for m in models}, grammar=list(GRAMMAR), assets=assets,
        data_seed_base=71821 if task == 'sr' else DATA_SEEDS[0],
        data='SR: 512 train/256 validation independent uniform samples in [-1.5,1.5]^2; ODE: 10 trajectories x 241 points, zero observation noise, 25% whole-trajectory holdout, within-trajectory derivative estimation.',
        references='Scoring only; no reference passed to run_regression. No formal observations. Generated families overlap broad benchmark families.',
        randomness='Fit seed i pairs with data seed base+i; seed Python, numpy and torch. CUDA kernels are not promised bitwise deterministic.',
        budgets='Fit limit 60/300 seconds; ODE limit shared across all RHS. No target-specific reallocation. Setup 180s, score 60s.',
        selection='Fewest failed RHS, then mean(log10(max(validation std-NRMSE,1e-12))+0.1*complexity); failed/missing RHS loss6; ties by index. Confirmation remains development selection.',
        probe=dict(candidate_index=1, fixture='polynomial' if task == 'sr' else 'oscillator', seconds=60,
                   minimum_valid_rhs=1, purpose='Deployment only; excluded from rankings'),
        screen=dict(fixtures=fixtures[:4] if task == 'sr' else fixtures, seeds=[0], seconds=60),
        confirm=dict(fixtures=fixtures, seeds=[0, 1, 2], seconds=300, top_k=2),
        resources=resource, source_fingerprint=source_fingerprint(ROOT),
        environment_fingerprint=environment_fingerprint(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(output / 'protocol.json', protocol)


def load_sr_problem(job):
    import numpy as np
    with np.load(job['fixture_path']) as data:
        problem = {key: data[key].copy() for key in ('X_train', 'X_test', 'y_train', 'y_test')}
    problem.update(variable_names=['x1', 'x2'], target='y', ground_truth=FORMULAS[job['fixture']],
                   split='independent_generated_development_samples',
                   metadata={'benchmark_function_set': list(GRAMMAR), 'data_seed': job['data_seed']})
    return problem


def worker(job_path):
    import numpy as np
    import torch
    from kd.benchmark_execution import PhaseClock

    job = json.loads(job_path.read_text(encoding='utf-8'))
    clock = PhaseClock(job_path.parent / 'phase.json', started=float(os.environ['KD_BENCHMARK_STARTED']), policy=job['policy'])
    np.random.seed(job['fit_seed'])
    random.seed(job['fit_seed'])
    torch.manual_seed(job['fit_seed'])
    torch.set_num_threads(4)
    try:
        with clock:
            if job['task'] == 'ode':
                result = evaluate_job(job)
            else:
                result = evaluate_development_problem(load_sr_problem(job), job['case'])
                result.setdefault('status', 'ok')
                if result.get('test_nrmse') is None or not math.isfinite(result['test_nrmse']):
                    result['status'] = 'error'
    except Exception as exc:
        traceback.print_exc()
        result = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
    result.update(clock.times())
    write(job_path.parent / 'worker_result.json', result)


def load_protocol(output):
    from kd.benchmark_identity import source_fingerprint
    protocol = json.loads((output / 'protocol.json').read_text(encoding='utf-8'))
    if protocol['script_sha256'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Script changed after preparation')
    if protocol['source_fingerprint']['sha256'] != source_fingerprint(ROOT)['sha256']:
        raise ValueError('Source changed after preparation')
    for asset in protocol['assets'].values():
        if hashlib.sha256(Path(asset['path']).read_bytes()).hexdigest() != asset['sha256']:
            raise ValueError('Development fixture changed')
    return protocol


def trial(output, protocol, model, stage, index, fixture, seed):
    from kd.benchmark_execution import case_lock, execution_policy, supervise
    case = bind_case(protocol['templates'][model], protocol['candidates'][model][index], seed)
    job = dict(task=protocol['task'], model=model, stage=stage, candidate_index=index,
               fixture=fixture, system=fixture, fit_seed=seed, data_seed=protocol['data_seed_base']+seed, case=case,
               policy=execution_policy(protocol[stage]['seconds'], setup_timeout=180, score_timeout=60,
                                       resource_policy=protocol['resources']))
    if protocol['task'] == 'sr':
        job['fixture_path'] = protocol['assets'][f'{fixture}:{seed}']['path']
    directory = output / ('probes' if stage == 'probe' else 'trials') / digest(job)
    directory.mkdir(parents=True, exist_ok=True)
    with case_lock(directory):
        terminal = directory / 'result.json'
        if terminal.exists():
            return json.loads(terminal.read_text(encoding='utf-8'))
        if (directory / 'worker.json').exists():
            raise RuntimeError(f'Interrupted worker needs explicit audit: {directory}')
        write(directory / 'job.json', job)
        outcome = supervise([sys.executable, str(Path(__file__).resolve()), '--worker', str(directory / 'job.json')],
                            cwd=directory, log_path=directory / 'run.log', phase_path=directory / 'phase.json',
                            policy=job['policy'], device='cuda:0', model=model)
        if outcome['resource_limit'] or outcome['timeout_phase'] or outcome['returncode']:
            result = dict(status='resource_limit' if outcome['resource_limit'] else 'timeout' if outcome['timeout_phase'] else 'error')
        elif (directory / 'worker_result.json').exists():
            result = json.loads((directory / 'worker_result.json').read_text(encoding='utf-8'))
        else:
            result = dict(status='error', error='Missing worker output')
        result.update(model=model, stage=stage, candidate_index=index, config_index=index,
                      fixture=fixture, system=fixture, data_seed=job['data_seed'], fit_seed=seed,
                      trial_id=directory.name, supervision=outcome)
        write(terminal, result)
        print(f'{model} {stage} c{index} {fixture} s{seed}: {result["status"]}', flush=True)
        return result


def probe(output):
    protocol = load_protocol(output)
    spec, checks = protocol['probe'], {}
    for model in protocol['models']:
        row = trial(output, protocol, model, 'probe', spec['candidate_index'], spec['fixture'], 0)
        targets = row.get('targets', []) if protocol['task'] == 'ode' else [row]
        good = [t for t in targets if t.get('status') == 'ok' and t.get('test_nrmse') is not None and math.isfinite(t['test_nrmse'])]
        checks[model] = dict(passed=len(good) >= spec['minimum_valid_rhs'], valid_rhs=len(good),
                             trial_id=row['trial_id'], terminal_status=row['status'])
    write(output / 'probe_summary.json', {'checks': checks, 'formal_run_ready': False})
    if not all(c['passed'] for c in checks.values()):
        raise RuntimeError('Deployment probe failed; no candidate-selection jobs launched')


def tuple_key(row):
    return (row['model'], row['stage'], row['candidate_index'], row['fixture'], row['fit_seed'], row['data_seed'])


def run(output):
    protocol = load_protocol(output)
    checks = json.loads((output / 'probe_summary.json').read_text())['checks']
    if set(checks) != set(protocol['models']) or not all(c['passed'] for c in checks.values()):
        raise ValueError('All models need passing deployment probes')
    expected = set()
    for model in protocol['models']:
        screen_ranking = None
        for stage in ('screen', 'confirm'):
            spec = protocol[stage]
            indices = range(len(protocol['candidates'][model])) if stage == 'screen' else [r['candidate_index'] for r in screen_ranking[:spec['top_k']]]
            rows = []
            for index, fixture, seed in itertools.product(indices, spec['fixtures'], spec['seeds']):
                expected.add((model, stage, index, fixture, seed, protocol['data_seed_base']+seed))
                rows.append(trial(output, protocol, model, stage, index, fixture, seed))
                write(output / f'{model}_{stage}_progress.json', {'completed': len(rows), 'rankings': rank(rows, protocol, model, stage)})
            ranking = rank(rows, protocol, model, stage)
            write(output / f'{model}_{stage}_ranking.json', ranking)
            if stage == 'screen':
                screen_ranking = ranking
            else:
                winner = ranking[0]
                effective = bind_case(protocol['templates'][model], protocol['candidates'][model][winner['candidate_index']], 0)
                write(output / f'{model}_recommendation.json', dict(
                    formal_run_ready=False, selected=winner,
                    status='blocked_no_valid_candidate' if not winner['ok_rhs'] else 'candidate_with_failures' if winner['failed_rhs'] else 'development_candidate',
                    parameters=effective['model_params'], device=effective['device'], resources=protocol['resources'],
                    method_variant=protocol['method_variants'][model], screen_ranking=screen_ranking, confirm_ranking=ranking))
    directories = [p for p in (output / 'trials').iterdir() if (p / 'job.json').exists()]
    rows = [json.loads((p / 'result.json').read_text()) for p in directories if (p / 'result.json').exists()]
    keys = [tuple_key(row) for row in rows]
    audit = dict(expected_jobs=len(expected), actual_jobs=len(keys), duplicates=len(keys)-len(set(keys)),
                 missing_tuples=sorted(expected-set(keys)), extra_tuples=sorted(set(keys)-expected),
                 unfinished=[p.name for p in directories if not (p / 'result.json').exists()],
                 status_counts={s: sum(r['status'] == s for r in rows) for s in sorted({r['status'] for r in rows})})
    write(output / 'completion_audit.json', audit)
    if any(audit[key] for key in ('duplicates', 'missing_tuples', 'extra_tuples', 'unfinished')):
        raise RuntimeError('Incomplete tuple audit')
    write(output / 'completed.json', {'formal_run_ready': False, 'models': protocol['models'], 'task': protocol['task']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--task', choices=('sr', 'ode'))
    parser.add_argument('--models', choices=METHODS, nargs='+', default=list(METHODS))
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--worker', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.output_dir is None:
        parser.error('--output-dir required')
    elif args.prepare:
        prepare(args.output_dir.resolve(), args.task, args.models)
    elif args.probe:
        probe(args.output_dir.resolve())
    else:
        run(args.output_dir.resolve())
