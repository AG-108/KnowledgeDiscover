"""CPU SR calibration on generated development functions, separate from formal data."""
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
from scripts.calibrate_ode_sindy_development import digest, evaluate_development_problem, write

METHODS = ("gplearn", "pyoperon", "pysr", "sisso")
GRAMMAR = ("add", "sub", "mul", "div", "sin", "cos", "exp", "log", "sqrt", "const")
FORMULAS = {
    "polynomial": "1.2*x1**2-0.7*x1*x2+0.4",
    "trigonometric": "0.9*sin(1.3*x1)+0.4*cos(x2)",
    "exponential": "exp(0.5*x1)-0.6*x2",
    "rational": "(1.1*x1+0.2)/(1+0.6*x2**2)",
    "mixed": "0.8*x1*exp(-0.4*x2**2)+0.3*sin(x2)",
    "logroot": "log(2+x1**2)+sqrt(x2+2)",
}


def generated_problem(fixture, data_seed):
    import numpy as np
    import sympy as sp

    # Separate independent samples; no benchmark table or reference asset is read.
    rng = np.random.default_rng(data_seed)
    X = rng.uniform(-1.5, 1.5, size=(768, 2))
    variables = sp.symbols("x1 x2")
    y = np.asarray(sp.lambdify(variables, FORMULAS[fixture], "numpy")(*X.T))
    return dict(X_train=X[:512], X_test=X[512:], y_train=y[:512], y_test=y[512:],
                variable_names=["x1", "x2"], target="y", ground_truth=FORMULAS[fixture],
                split="independent_generated_development_samples",
                metadata={"benchmark_function_set": list(GRAMMAR), "data_seed": data_seed})


def candidates(model):
    common = dict(use_dataset_function_set=True, search_space_policy="declared")
    if model == "gplearn":
        grid = [dict(population_size=p, parsimony_coefficient=c, init_depth=[2, d],
                     generations=100, n_jobs=4, const_range=[-2, 2])
                for p, c, d in itertools.product([500, 1000], [.0001, .001], [4, 6])]
    elif model == "pyoperon":
        grid = [dict(population_size=p, max_length=n, optimizer_iterations=i,
                     generations=1000, max_evaluations=1000000, n_threads=4)
                for p, n, i in itertools.product([500, 1000], [25, 50], [10, 50])]
    elif model == "pysr":
        grid = [dict(populations=p, maxsize=n, parsimony=c, niterations=1000,
                     population_size=50, parallelism="multiprocessing", procs=4,
                     deterministic=False)
                for p, n, c in itertools.product([4, 8], [20, 30], [.0001, .003])]
    elif model == "sisso":
        grid = [dict(n_dim=d, max_rung=r, n_sis_select=n,
                     model_selection="training_tolerance", selection_tolerance=1e-6)
                for d, r, n in itertools.product([1, 2, 3], [1, 2], [10, 30])]
    else:
        raise ValueError(model)
    indices = sorted(random.Random(61729).sample(range(len(grid)), 7))
    # Control keeps full-profile numerical parameters under the same grammar.
    return [common] + [{**common, **grid[i]} for i in indices]


def rank_candidates(rows, expected_per_candidate):
    ranking = []
    for index in sorted({r["config_index"] for r in rows}):
        selected = [r for r in rows if r["config_index"] == index]
        valid = [r for r in selected if r["status"] == "ok"
                 and r.get("test_nrmse") is not None and math.isfinite(r["test_nrmse"])
                 and r.get("expression_complexity") is not None]
        failures = expected_per_candidate - len(valid)
        loss = sum(math.log10(max(r["test_nrmse"], 1e-12)) + .1 * r["expression_complexity"] for r in valid)
        ranking.append(dict(config_index=index, valid=len(valid), expected=expected_per_candidate,
                            failures=failures, loss=(loss + 6 * failures) / expected_per_candidate))
    return sorted(ranking, key=lambda r: (r["failures"], r["loss"], r["config_index"]))


def worker(job_path):
    import numpy as np
    from kd.benchmark_execution import PhaseClock

    job = json.loads(job_path.read_text())
    clock = PhaseClock(job_path.parent / "phase.json", started=float(os.environ["KD_BENCHMARK_STARTED"]), policy=job["policy"])
    try:
        np.random.seed(job["seed"])
        random.seed(job["seed"])
        with np.load(job["fixture_path"]) as fixture:
            problem = {key: fixture[key].copy() for key in ("X_train", "X_test", "y_train", "y_test")}
        problem.update(variable_names=["x1", "x2"], target="y", ground_truth=FORMULAS[job["fixture"]],
                       split="independent_generated_development_samples",
                       metadata={"benchmark_function_set": list(GRAMMAR), "data_seed": job["data_seed"]})
        with clock:
            result = evaluate_development_problem(problem, job["case"])
        result.setdefault("status", "ok")
        if result.get("test_nrmse") is None or not math.isfinite(result["test_nrmse"]):
            result["status"] = "error"
    except Exception as exc:
        traceback.print_exc()
        result = dict(status="error", error=f"{type(exc).__name__}: {exc}")
    result.update(clock.times())
    write(job_path.parent / "worker_result.json", result)


def prepare(output, models):
    import numpy as np
    import run_benchmark as runner
    from kd.benchmark_identity import source_fingerprint, environment_fingerprint
    from kd.benchmark_resources import slot_policy

    if output.exists():
        raise FileExistsError(output)
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 4:
        raise RuntimeError("Four-core CPU slot required")
    output.mkdir(parents=True)
    fixtures = {}
    for name, seed in itertools.product(FORMULAS, [0, 1, 2]):
        problem = generated_problem(name, 71821 + seed)
        path = output / f"{name}_{seed}.npz"
        np.savez_compressed(path, **{key: problem[key] for key in ("X_train", "X_test", "y_train", "y_test")})
        fixtures[f"{name}:{seed}"] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    catalog, _ = runner.dataset_catalog()
    templates = {c["model"]: c for c in runner.build_experiments(catalog, models=models, datasets=["Koza-2"], profile="full")}
    assert set(templates) == set(models)
    for case in templates.values():
        case.update(dataset="generated_sr_development", ground_truth=None, evaluation={})
    protocol = dict(purpose="generated_SR_development_selection", formal_run_ready=False,
                    models=models, templates=templates, candidate_changes={m: candidates(m) for m in models},
                    fixtures=fixtures, formulas_scoring_only=FORMULAS, grammar=GRAMMAR,
                    split="512 generated training samples + 256 independent validation samples; no formal data used",
                    family_overlap="Synthetic formula families may overlap benchmark families; this is development evidence, not unseen-family generalization",
                    screen=dict(fixtures=list(FORMULAS)[:4], seeds=[0], seconds=60),
                    confirm=dict(fixtures=list(FORMULAS), seeds=[0, 1, 2], seconds=300, top_k=2),
                    selection="fewest failures, then mean(log10(max(validation std-NRMSE,1e-12))+0.1*token complexity); failed or missing target loss=6; ties by index",
                    reference_evaluation="structure and coefficient diagnostics only; symbolic equality disabled for all candidates",
                    resources=slot_policy("cpu", cpus=cpus[:4], memory_limit_mb=8192),
                    source_fingerprint=source_fingerprint(ROOT), environment_fingerprint=environment_fingerprint(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(output / "protocol.json", protocol)
    print(json.dumps(dict(models=models, screen_fits=32*len(models), confirm_fits=36*len(models))))


def run(output, models, probe=False):
    from kd.benchmark_execution import PhaseClock, case_lock, execution_policy, supervise
    from kd.benchmark_identity import source_fingerprint

    protocol = json.loads((output / "protocol.json").read_text())
    assert set(models) == set(protocol["models"])
    assert source_fingerprint(ROOT)["sha256"] == protocol["source_fingerprint"]["sha256"]
    for fixture in protocol["fixtures"].values():
        assert hashlib.sha256(Path(fixture["path"]).read_bytes()).hexdigest() == fixture["sha256"]

    def trial(model, index, fixture, seed, stage):
        case = copy.deepcopy(protocol["templates"][model])
        case["model_params"].update(protocol["candidate_changes"][model][index])
        case["seed"] = seed
        # These four adapters use random_state; SISSO maps it to its native RNG.
        case["model_params"]["random_state"] = seed
        asset = protocol["fixtures"][f"{fixture}:{seed}"]
        seconds = 10 if stage == "probe" else protocol[stage]["seconds"]
        job = dict(model=model, config_index=index, fixture=fixture, seed=seed,
                   data_seed=71821+seed, stage=stage, case=case, fixture_path=asset["path"],
                   policy=execution_policy(seconds, setup_timeout=300, score_timeout=60, resource_policy=protocol["resources"]))
        directory = output / ("probes" if stage == "probe" else "trials") / digest(job)
        directory.mkdir(parents=True, exist_ok=True)
        terminal = directory / "result.json"
        with case_lock(directory):
            if terminal.exists():
                return json.loads(terminal.read_text())
            if (directory / "worker.json").exists():
                raise RuntimeError(f"Interrupted worker needs explicit recovery: {directory}")
            write(directory / "job.json", job)
            outcome = supervise([sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / "job.json")],
                                cwd=directory, log_path=directory / "run.log", phase_path=directory / "phase.json",
                                policy=job["policy"], device="cpu", model=model)
            if outcome["resource_limit"] or outcome["timeout_phase"] or outcome["returncode"]:
                result = dict(status="resource_limit" if outcome["resource_limit"] else "timeout" if outcome["timeout_phase"] else "error")
            elif (directory / "worker_result.json").exists():
                result = json.loads((directory / "worker_result.json").read_text())
            else:
                result = dict(status="error", error="Missing worker output")
            result.update(model=model, config_index=index, fixture=fixture, seed=seed, stage=stage,
                          supervision=outcome, trial_id=directory.name)
            write(terminal, result)
            print(f"{model} {stage} c{index} {fixture} s{seed}: {result['status']} {result.get('test_nrmse')}", flush=True)
            return result

    for model in models:
        if probe:
            trial(model, 1, "polynomial", 0, "probe")
            continue
        rows = []
        for stage in ("screen", "confirm"):
            indices = range(8) if stage == "screen" else [r["config_index"] for r in ranks[:2]]
            spec = protocol[stage]
            for index, fixture, seed in itertools.product(indices, spec["fixtures"], spec["seeds"]):
                rows.append(trial(model, index, fixture, seed, stage))
                write(output / f"{model}_progress.json", dict(completed=len(rows), stage=stage,
                      status_counts={status: sum(r["status"] == status for r in rows) for status in {r["status"] for r in rows}}))
            ranks = rank_candidates([r for r in rows if r["stage"] == stage], len(spec["fixtures"])*len(spec["seeds"]))
            write(output / f"{model}_{stage}_ranking.json", ranks)
            if not any(r["valid"] for r in ranks):
                write(output / f"{model}_recommendation.json", dict(status="blocked_no_valid_candidate", formal_run_ready=False, ranking=ranks))
                break
            if stage == "confirm":
                winner = ranks[0]
                write(output / f"{model}_recommendation.json", dict(status="development_candidate", formal_run_ready=False,
                      selected=winner, parameters={**protocol["templates"][model]["model_params"],
                      **protocol["candidate_changes"][model][winner["config_index"]]}))
    if not probe:
        write(output / "completed.json", dict(models=models, formal_run_ready=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.prepare:
        prepare(args.output_dir.resolve(), args.models)
    else:
        run(args.output_dir.resolve(), args.models, args.probe)
