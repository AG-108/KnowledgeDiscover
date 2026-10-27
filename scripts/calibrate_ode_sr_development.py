"""Select CPU symbolic-regression settings on trajectory-held-out ODE tasks."""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.calibrate_ode_sindy_development import (
    DATA_SEEDS, SYSTEMS, TEMPLATE_SYSTEMS, digest, evaluate_job, rank_candidates, write,
)

METHODS = ("gplearn", "pyoperon", "pysr", "sisso")
COMMON_GRAMMAR = ("add", "sub", "mul", "div", "sin", "cos", "exp", "log", "sqrt", "const")


def seed_pairs(spec):
    """Bind each data seed to the fit seed at the same index."""
    data_seeds = list(spec["data_seeds"])
    fit_seeds = list(spec["fit_seeds"])
    if len(data_seeds) != len(fit_seeds):
        raise ValueError("data_seeds and fit_seeds must have equal lengths")
    return list(zip(data_seeds, fit_seeds))


def candidate_settings(model):
    if model == "gplearn":
        grid = [dict(population_size=population, generations=generations,
                     parsimony_coefficient=parsimony, init_depth=[2, 6],
                     const_range=[-2, 2], n_jobs=4)
                for population, generations, parsimony in itertools.product(
                    (500, 1000), (50, 100), (0.0001, 0.001))]
    elif model == "pyoperon":
        grid = [dict(population_size=population, generations=generations,
                     max_evaluations=1000000, max_length=length, max_depth=10,
                     optimizer_iterations=iterations, n_threads=4)
                for population, generations, length, iterations in itertools.product(
                    (500, 1000), (500, 1000), (25, 50), (10, 50))]
    elif model == "pysr":
        grid = [dict(niterations=iterations, populations=populations, population_size=50,
                     maxsize=maxsize, parsimony=parsimony, parallelism="multiprocessing",
                     procs=4, deterministic=False)
                for iterations, populations, maxsize, parsimony in itertools.product(
                    (500, 1000), (4, 8), (20, 30), (0.0001, 0.003))]
    elif model == "sisso":
        grid = [dict(n_dim=dimension, max_rung=rung, n_sis_select=width,
                     n_residual=1, model_selection="training_tolerance",
                     selection_tolerance=1e-6)
                for dimension, rung, width in itertools.product((1, 2, 3), (1, 2), (10, 30))]
    else:
        raise ValueError(model)
    indices = sorted(random.Random(31827).sample(range(len(grid)), 7))
    return [{"label": "baseline_control", "parameters": {}}] + [
        {"label": f"candidate_{index:02d}", "parameters": grid[index]}
        for index in indices
    ]


def worker(job_path):
    from kd.benchmark_execution import PhaseClock

    job = json.loads(job_path.read_text(encoding="utf-8"))
    clock = PhaseClock(job_path.parent / "phase.json",
                       started=float(os.environ["KD_BENCHMARK_STARTED"]), policy=job["policy"])
    try:
        with clock:
            result = evaluate_job(job)
    except Exception as exc:
        traceback.print_exc()
        result = {"status": "error", "targets": [],
                  "error": f"{type(exc).__name__}: {exc}"}
    result.update(clock.times())
    write(job_path.parent / "worker_result.json", result)


def prepare(output: Path, models=METHODS, probe_seconds=30):
    import run_benchmark as runner
    from kd.benchmark_identity import environment_fingerprint, source_fingerprint
    from kd.benchmark_resources import slot_policy

    if probe_seconds <= 0:
        raise ValueError("probe_seconds must be positive")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if not models or set(models) - set(METHODS):
        raise ValueError(f"models must be selected from {METHODS}")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 4:
        raise RuntimeError("Four-core CPU slot required")
    catalog, _ = runner.dataset_catalog()
    templates = runner.build_experiments(
        catalog, tasks=("ode",), models=list(models),
        datasets=[f"ode_core_{name}" for name in TEMPLATE_SYSTEMS], profile="full")
    by_model = {case["model"]: copy.deepcopy(case) for case in templates}
    if set(by_model) != set(models):
        raise RuntimeError(f"Missing ODE templates: {sorted(set(models) - set(by_model))}")
    for case in by_model.values():
        case["run_params"].update(test_size=0.25, max_train_samples=None)
        case["model_params"].update(use_dataset_function_set=True,
                                    search_space_policy="declared")
        # ODEDataset has no benchmark function_set of its own. Bind the
        # declared task grammar into the regression metadata instead of
        # silently falling back to each adapter's default operators.
        case["task_grammar"] = list(COMMON_GRAMMAR)
    protocol = {
        "purpose": "trajectory_heldout_CPU_SR_ODE_development_selection",
        "formal_run_ready": False,
        "models": list(models), "systems": list(SYSTEMS),
        "data_seeds": list(DATA_SEEDS), "fit_seeds": [0, 1, 2],
        "generation": {"trajectories": 10, "points_per_trajectory": 241,
                       "observation_noise": 0.0, "parameter_exposure": False},
        "split": "whole trajectory holdout, test_size=0.25; derivatives remain within trajectories",
        "grammar": list(COMMON_GRAMMAR),
        "adapter_policy": "Use the same declared grammar for every method/task; native protected-operator, constant-fitting, and search-engine semantics remain method-specific and are logged per target.",
        "templates": by_model,
        "candidate_settings": {model: candidate_settings(model) for model in models},
        "screen": {"systems": list(SYSTEMS), "data_seeds": [DATA_SEEDS[0]],
                   "fit_seeds": [0], "seconds": 60},
        "confirm": {"systems": list(SYSTEMS), "data_seeds": list(DATA_SEEDS),
                    "fit_seeds": [0, 1, 2], "seconds": 300, "top_k": 2},
        "probe": {"seconds": probe_seconds, "minimum_valid_rhs": 1,
                  "purpose": "Deployment gate only; excluded from candidate ranking"},
        "seed_binding": "data_seeds[i] is paired with fit_seeds[i]; no Cartesian product",
        "phase_accounting": "The system-level job budget is shared across all RHS targets; formal per-target budgets must be separately declared.",
        "selection": "fewest failed RHS, then mean(log10(max(heldout std-NRMSE,1e-12))+0.1*expression complexity); missing RHS loss=6; ties by candidate index",
        "overlap": "The generated systems are development instances; no formal dataset trajectories are read. The rational development family overlaps the broad formal family but uses different coefficients.",
        "resources": slot_policy("cpu", cpus=cpus[:4], memory_limit_mb=8192),
        "source_fingerprint": source_fingerprint(ROOT),
        "environment_fingerprint": environment_fingerprint(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output.mkdir(parents=True)
    write(output / "protocol.json", protocol)
    print(json.dumps({"output": str(output), "models": list(models),
                      "screen_jobs_per_model": 8 * len(SYSTEMS),
                      "confirm_jobs_per_model": 2 * len(SYSTEMS) * 3}, indent=2))


def run(output: Path, models):
    from kd.benchmark_execution import case_lock, execution_policy, supervise
    from kd.benchmark_identity import source_fingerprint
    from kd.benchmark_resources import slot_policy

    output = output.resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if list(models) != protocol["models"]:
        raise ValueError("Run models must match the immutable protocol")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != protocol["script_sha256"]:
        raise ValueError("Calibration script changed after protocol preparation")
    if source_fingerprint(ROOT)["sha256"] != protocol["source_fingerprint"]["sha256"]:
        raise ValueError("Source fingerprint changed after protocol preparation")
    # Validate both stages before dispatching any worker. Each pair is one
    # replication, not an independent axis of the experimental matrix.
    stage_pairs = {stage: seed_pairs(protocol[stage]) for stage in ("screen", "confirm")}
    probe_path = output / "probe_summary.json"
    if not probe_path.is_file():
        raise ValueError("Run bounded per-method ODE probes before calibration")
    probe_rows = json.loads(probe_path.read_text(encoding="utf-8")).get("checks", {})
    if set(probe_rows) != set(models) or any(row.get("status") != "ok" for row in probe_rows.values()):
        raise ValueError("Every method's ODE probe must return at least one finite RHS")
    resource = slot_policy("cpu", cpus=sorted(os.sched_getaffinity(0))[:4], memory_limit_mb=8192)

    def trial(model, index, system, data_seed, fit_seed, stage):
        case = copy.deepcopy(protocol["templates"][model])
        case["model_params"].update(protocol["candidate_settings"][model][index]["parameters"])
        case["model_params"]["random_state"] = fit_seed
        policy = execution_policy(protocol[stage]["seconds"], setup_timeout=180,
                                 score_timeout=60, resource_policy=resource)
        job = {"case": case, "model": model, "candidate_index": index,
               "system": system, "data_seed": data_seed, "fit_seed": fit_seed,
               "stage": stage, "policy": policy}
        directory = output / "trials" / digest(job)
        directory.mkdir(parents=True, exist_ok=True)
        terminal = directory / "result.json"
        with case_lock(directory):
            if terminal.exists():
                return json.loads(terminal.read_text(encoding="utf-8"))
            if (directory / "worker.json").exists():
                raise RuntimeError(f"Interrupted worker requires explicit audit: {directory}")
            write(directory / "job.json", job)
            outcome = supervise(
                [sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / "job.json")],
                cwd=directory, log_path=directory / "run.log", phase_path=directory / "phase.json",
                policy=policy, device="cpu", model=model)
            if outcome["resource_limit"] or outcome["timeout_phase"] or outcome["returncode"]:
                result = {"status": "resource_limit" if outcome["resource_limit"] else
                          "timeout" if outcome["timeout_phase"] else "error"}
            elif (directory / "worker_result.json").exists():
                result = json.loads((directory / "worker_result.json").read_text(encoding="utf-8"))
            else:
                result = {"status": "error", "error": "Missing worker result"}
            result.update(model=model, candidate_index=index, system=system,
                          data_seed=data_seed, fit_seed=fit_seed, stage=stage,
                          trial_id=directory.name, supervision=outcome)
            write(terminal, result)
            print(f"{model} {stage} c{index} {system} data={data_seed} fit={fit_seed}: "
                  f"{result['status']}", flush=True)
            return result

    for model in models:
        rows = []
        for stage in ("screen", "confirm"):
            spec = protocol[stage]
            if stage == "screen":
                indices = range(8)
            else:
                indices = [row["candidate_index"] for row in screen_ranking[:2]]
            current = []
            for index, system, (data_seed, fit_seed) in itertools.product(
                    indices, spec["systems"], stage_pairs[stage]):
                row = trial(model, index, system, data_seed, fit_seed, stage)
                current.append(row)
                rows.append(row)
                write(output / f"{model}_{stage}_progress.json", {
                    "completed_jobs": len(current), "rankings": rank_candidates(
                        current, protocol["candidate_settings"][model], protocol["systems"])})
            ranking = rank_candidates(current, protocol["candidate_settings"][model],
                                       protocol["systems"])
            write(output / f"{model}_{stage}_ranking.json", ranking)
            if stage == "screen":
                screen_ranking = ranking
            elif not ranking or ranking[0]["ok_rhs"] == 0:
                write(output / f"{model}_recommendation.json", {
                    "status": "blocked_no_valid_candidate", "formal_run_ready": False,
                    "confirm_ranking": ranking})
            else:
                winner = ranking[0]
                write(output / f"{model}_recommendation.json", {
                    "status": "development_candidate" if winner["failed_rhs"] == 0 else "candidate_with_failures",
                    "formal_run_ready": False, "selected": winner,
                    "parameters": {**protocol["templates"][model]["model_params"],
                                   **protocol["candidate_settings"][model][winner["candidate_index"]]["parameters"]},
                    "screen_ranking": screen_ranking, "confirm_ranking": ranking})
    expected_keys = set()
    for model in models:
        for index, system, (data_seed, fit_seed) in itertools.product(
                range(8), protocol["screen"]["systems"], stage_pairs["screen"]):
            expected_keys.add((model, "screen", index, system,
                               data_seed, fit_seed))
        ranking_path = output / f"{model}_screen_ranking.json"
        if ranking_path.exists():
            selected = json.loads(ranking_path.read_text(encoding="utf-8"))[:2]
            for candidate, system, (data_seed, fit_seed) in itertools.product(
                    [row["candidate_index"] for row in selected],
                    protocol["confirm"]["systems"], stage_pairs["confirm"]):
                expected_keys.add((model, "confirm", candidate, system, data_seed, fit_seed))
    trials = [p for p in (output / "trials").glob("*") if (p / "job.json").exists()]
    results = [json.loads((p / "result.json").read_text()) for p in trials if (p / "result.json").exists()]
    keys = [(r["model"], r["stage"], r["candidate_index"], r["system"],
             r["data_seed"], r["fit_seed"]) for r in results]
    actual_keys = set(keys)
    audit = {"expected_jobs": len(expected_keys), "actual_jobs": len(keys),
             "duplicates": len(keys) - len(set(keys)),
             "missing_tuples": sorted(expected_keys - actual_keys),
             "extra_tuples": sorted(actual_keys - expected_keys),
             "unfinished": [p.name for p in trials if not (p / "result.json").exists()],
             "status_counts": {status: sum(r["status"] == status for r in results)
                               for status in sorted({r["status"] for r in results})},
             "formal_run_ready": False}
    write(output / "completion_audit.json", audit)
    if (audit["actual_jobs"] == audit["expected_jobs"] and not audit["duplicates"]
            and not audit["missing_tuples"] and not audit["extra_tuples"]
            and not audit["unfinished"]):
        write(output / "completed.json", {"models": models, "formal_run_ready": False})


def probe(output: Path, models):
    import numpy as np
    from kd.benchmark_execution import execution_policy, supervise
    from kd.benchmark_identity import source_fingerprint
    from kd.benchmark_resources import slot_policy

    output = output.resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if list(models) != protocol["models"]:
        raise ValueError("Probe models must match the immutable protocol")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != protocol["script_sha256"]:
        raise ValueError("Calibration script changed after protocol preparation")
    if source_fingerprint(ROOT)["sha256"] != protocol["source_fingerprint"]["sha256"]:
        raise ValueError("Source fingerprint changed after protocol preparation")
    resource = slot_policy("cpu", cpus=sorted(os.sched_getaffinity(0))[:4], memory_limit_mb=8192)
    checks = {}
    probe_seconds = protocol.get("probe", {}).get("seconds", 30)
    if probe_seconds <= 0:
        raise ValueError("Frozen probe budget must be positive")
    for model in models:
        case = copy.deepcopy(protocol["templates"][model])
        case["model_params"].update(protocol["candidate_settings"][model][0]["parameters"])
        case["model_params"]["random_state"] = 0
        policy = execution_policy(probe_seconds, setup_timeout=180, score_timeout=60,
                                 resource_policy=resource)
        job = {"case": case, "model": model, "candidate_index": 0,
               "system": "oscillator", "data_seed": DATA_SEEDS[0], "fit_seed": 0,
               "stage": "probe", "policy": policy}
        directory = output / "probes" / digest(job)
        directory.mkdir(parents=True, exist_ok=True)
        write(directory / "job.json", job)
        outcome = supervise(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / "job.json")],
            cwd=directory, log_path=directory / "run.log", phase_path=directory / "phase.json",
            policy=policy, device="cpu", model=model)
        if outcome["resource_limit"] or outcome["timeout_phase"] or outcome["returncode"]:
            result = {"status": "resource_limit" if outcome["resource_limit"] else
                      "timeout" if outcome["timeout_phase"] else "error"}
        elif (directory / "worker_result.json").exists():
            result = json.loads((directory / "worker_result.json").read_text(encoding="utf-8"))
        else:
            result = {"status": "error", "error": "Missing probe worker result"}
        good = [target for target in result.get("targets", [])
                if target.get("status") == "ok" and target.get("test_nrmse") is not None
                and np.isfinite(target["test_nrmse"])]
        result.update(status="ok" if good else "error", valid_rhs=len(good),
                      model=model, system="oscillator", probe_seconds=probe_seconds,
                      supervision=outcome)
        checks[model] = result
        write(output / "probe_summary.json", {"checks": checks, "formal_run_ready": False})
    if set(checks) != set(models) or any(row["status"] != "ok" for row in checks.values()):
        raise RuntimeError("At least one ODE deployment probe failed; no selection fits were started")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--probe-seconds", type=int, default=30,
                        help="Deployment probe budget frozen by --prepare (default: 30)")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.probe_seconds != 30 and not args.prepare:
        parser.error("--probe-seconds is frozen during --prepare")
    if args.worker:
        worker(args.worker)
    elif args.prepare:
        if args.output_dir is None:
            parser.error("--output-dir is required with --prepare")
        prepare(args.output_dir, args.models, probe_seconds=args.probe_seconds)
    elif args.probe:
        if args.output_dir is None:
            parser.error("--output-dir is required with --probe")
        probe(args.output_dir, args.models)
    elif args.output_dir is None:
        parser.error("--output-dir is required")
    else:
        run(args.output_dir, args.models)
