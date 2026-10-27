"""Tune SINDy and PySINDy on generated, trajectory-held-out ODE development data.

This protocol is separate from formal runs. It compares predeclared feature
libraries and sparse-regression settings on development-only ODE systems.
"""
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
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METHODS = ("sindy", "pysindy")
SYSTEMS = ("oscillator", "population", "chaotic", "brusselator", "rational_development")
TEMPLATE_SYSTEMS = SYSTEMS[:-1]
GRAMMAR = ("add", "sub", "mul", "div", "sin", "cos", "exp", "log", "sqrt")
DATA_SEEDS = (61729, 61730, 61731)


def write(path: Path, value):
    from kd.benchmark_execution import atomic_json
    from run_benchmark import _json_safe

    atomic_json(path, _json_safe(value))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


def candidate_settings(model):
    if model == "sindy":
        grid = [
            dict(polynomial_degree=degree, feature_library=library,
                 threshold=threshold, alpha=alpha, normalize_columns=True,
                 normalize_target=True, debias=True,
                 rational_shift_scales=(0.25, 0.5, 1.0, 2.0))
            for degree, library, threshold, alpha in itertools.product(
                (2, 3),
                ("polynomial", "poly_trig", "poly_trig_division", "poly_trig_rational"),
                (0.002, 0.02, 0.08),
                (1e-8, 1e-4),
            )
        ]
    elif model == "pysindy":
        grid = [
            dict(polynomial_degree=degree, feature_library=library,
                 reg_weight_lam=lam, relax_coeff_nu=nu, regularizer="L0",
                 tolerance=1e-8, max_iter=500, normalize_columns=True,
                 normalize_target=True, debias=True,
                 rational_shift_scales=(0.25, 0.5, 1.0, 2.0))
            for degree, library, lam, nu in itertools.product(
                (2, 3),
                ("polynomial", "poly_trig", "poly_trig_division", "poly_trig_rational"),
                (0.0005, 0.005, 0.05),
                (0.1, 1.0),
            )
        ]
    else:
        raise ValueError(f"Unsupported method {model}")
    rng = random.Random(61729)
    library_indices = [
        [index for index, item in enumerate(grid) if item["feature_library"] == library]
        for library in ("polynomial", "poly_trig", "poly_trig_division", "poly_trig_rational")
    ]
    selected = [rng.choice(indices) for indices in library_indices]
    remaining = [index for index in range(len(grid)) if index not in selected]
    sampled = sorted([*selected, *rng.sample(remaining, 7 - len(selected))])
    return [{"label": "baseline_control", "parameters": {}}] + [
        {"label": f"candidate_{index:02d}", "parameters": grid[index]}
        for index in sampled
    ]


def rank_candidates(rows, candidates, systems):
    import numpy as np

    target_counts = {"oscillator": 2, "population": 2, "chaotic": 3,
                     "brusselator": 2, "rational_development": 1}
    expected_targets = sum(target_counts[system] for system in systems)
    rankings = []
    for index in sorted({row["candidate_index"] for row in rows}):
        selected = [row for row in rows if row["candidate_index"] == index]
        targets = [target for row in selected for target in row.get("targets", [])]
        expected = expected_targets * len({(row["data_seed"], row["fit_seed"]) for row in selected})
        failures = sum(target.get("status") != "ok" for target in targets)
        missing = max(0, expected - len(targets))
        failures += missing
        losses = [
            float(np.log10(max(float(target["test_nrmse"]), 1e-12)) + 0.1 * target["complexity"])
            if target.get("status") == "ok" and target.get("test_nrmse") is not None
            else 6.0
            for target in targets
        ]
        losses.extend([6.0] * missing)
        rankings.append({
            "candidate_index": index, "label": candidates[index]["label"],
            "ok_rhs": expected - failures,
            "failed_rhs": failures, "expected_rhs": expected,
            "mean_selection_loss": float(np.mean(losses)) if losses else 6.0,
        })
    return sorted(rankings, key=lambda row: (row["failed_rhs"], row["mean_selection_loss"], row["candidate_index"]))


def worker(job_path: Path):
    from kd.benchmark_execution import PhaseClock

    job = json.loads(job_path.read_text(encoding="utf-8"))
    clock = PhaseClock(job_path.parent / "phase.json",
                       started=float(os.environ["KD_BENCHMARK_STARTED"]),
                       policy=job["policy"])
    try:
        with clock:
            output = evaluate_job(job)
        output.update(clock.times())
    except Exception as exc:
        traceback.print_exc()
        output = {"status": "error", "targets": [],
                  "error": f"{type(exc).__name__}: {exc}", **clock.times()}
    write(job_path.parent / "worker_result.json", output)


def evaluate_development_problem(problem, case):
    """Select by held-out prediction; score reference structure without simplify.

    General symbolic equality is auxiliary and can exhaust the score budget for
    large rational expressions. It is not part of this development objective.
    Keep the formal runner's default evaluation unchanged.
    """
    import run_benchmark as runner

    result = runner.run_regression({**problem, "ground_truth": None}, case)
    result.update(runner.expression_metrics(
        result.get("expression"), problem.get("ground_truth"),
        problem["variable_names"], evaluate_algebraic=False,
    ))
    result["algebraic_evaluation_status"] = "disabled_development_selection"
    return result


def evaluate_job(job):
    import numpy as np
    import run_benchmark as runner
    from kd.dataset._ode_core import generate_ode_core

    output = {"status": "error", "targets": []}
    np.random.seed(job["fit_seed"])
    random.seed(job["fit_seed"])
    if job["system"] == "rational_development":
        from scipy.integrate import solve_ivp
        from kd.dataset import ODEDataset

        rng = np.random.default_rng(job["data_seed"])
        times = np.linspace(0.0, 3.0, 241)
        trajectories = []
        for index in range(10):
            initial = 2.5 + 1.5 * rng.random()
            solution = solve_ivp(
                lambda _time, state: [-1.3 * state[0] / (0.45 + state[0])],
                (times[0], times[-1]), [initial], t_eval=times,
                method="DOP853", rtol=1e-11, atol=1e-13,
            )
            if not solution.success or not np.isfinite(solution.y).all():
                raise RuntimeError(f"Rational development solve failed: {solution.message}")
            trajectories.append({"id": f"rational_dev_traj_{index:02d}",
                                "t": solution.t, "state": solution.y})
        dataset = ODEDataset("rational_development", trajectories, ["s"])
        dataset.sym_true = ["ds/dt = -1.3*s/(0.45+s)"]
        dataset.generation_metadata = {
            "benchmark_role": "development_only",
            "equation_family_overlap": "Michaelis-Menten form; parameters differ from formal ode_core_rational",
            "parameters": {"vmax": 1.3, "km": 0.45},
            "seed": job["data_seed"], "split_unit": "whole_trajectory",
        }
    else:
        dataset = generate_ode_core(
            job["system"], n_trajectories=10, n_points=241,
            seed=job["data_seed"], observation_noise=0.0,
        )
    case = copy.deepcopy(job["case"])
    case.update(seed=job["fit_seed"], dataset=f"ode_development_{job['system']}",
                task_grammar=list(GRAMMAR))
    case["run_params"].update(test_size=0.25, max_train_samples=None)
    problems = list(runner.regression_problems(dataset, case))
    for problem in problems:
        started = time.perf_counter()
        try:
            result = evaluate_development_problem(problem, case)
            status = result.get("status", "ok")
            nrmse = result.get("test_nrmse")
            if status == "ok" and (nrmse is None or not np.isfinite(nrmse)):
                status = "error"
            complexity = runner.expression_metrics(result.get("expression"))["expression_complexity"]
            output["targets"].append({
                "target": problem["target"], "status": status,
                "test_nrmse": nrmse, "complexity": complexity,
                "expression": result.get("expression"),
                "structural_recovery": result.get("structural_recovery"),
                "coefficient_error": result.get("coefficient_error"),
                "coefficient_error_metric_version": result.get("coefficient_error_metric_version"),
                "structural_recovery_metric_version": result.get("structural_recovery_metric_version"),
                "algebraic_evaluation_status": result.get("algebraic_evaluation_status"),
                "stop_reason": result.get("stop_reason"),
                "search_space": result.get("search_space"),
                "method_provenance": result.get("method_provenance"),
                "seconds": time.perf_counter() - started,
            })
        except Exception as exc:
            output["targets"].append({
                "target": problem.get("target"), "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - started,
            })
    output["status"] = "ok" if all(t["status"] == "ok" for t in output["targets"]) else "partial"
    return output


def prepare(output: Path, models=METHODS):
    import run_benchmark as runner
    from kd.benchmark_identity import environment_fingerprint, source_fingerprint
    from kd.benchmark_resources import slot_policy

    output = output.resolve()
    if output.exists():
        raise ValueError(f"Use a new calibration directory: {output}")
    if set(models) - set(METHODS) or not models:
        raise ValueError(f"models must be selected from {METHODS}")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 4:
        raise RuntimeError("ODE calibration requires a four-core CPU slot")
    catalog, _ = runner.dataset_catalog()
    templates = runner.build_experiments(
        catalog, tasks=("ode",), models=list(models),
        datasets=[f"ode_core_{name}" for name in TEMPLATE_SYSTEMS], profile="full",
    )
    by_model = {}
    for case in templates:
        by_model.setdefault(case["model"], case)
    if set(by_model) != set(models):
        raise RuntimeError(f"Unable to build templates for {set(models) - set(by_model)}")
    for case in by_model.values():
        case["run_params"].update(test_size=0.25, max_train_samples=None)
    output.mkdir(parents=True)
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    protocol = {
        "purpose": "ODE candidate-library and parameter development selection",
        "formal_run_ready": False,
        "models": list(models), "systems": list(SYSTEMS),
        "data_seeds": list(DATA_SEEDS), "fit_seeds": [0, 1, 2],
        "ode_generation": {"trajectories": 10, "points_per_trajectory": 241,
                           "observation_noise": 0.0, "parameter_exposure": False,
                           "rational_development_parameters": {"vmax": 1.3, "km": 0.45},
                           "rational_development_overlap": "same broad family as the formal rational system; independent generated trajectories and different coefficients"},
        "split": "whole trajectory holdout, test_size=0.25; derivatives are estimated within trajectories",
        "phase_accounting": "Each runner fit_call is timed by PhaseClock; the shared fit limit applies across RHS targets in a job.",
        "grammar": list(GRAMMAR),
        "adapter_capabilities": {
            model: ["polynomial", "sin/cos", "state division"]
                  + (["training-scale shifted reciprocal and ratio terms"] if model in METHODS else [])
            for model in models
        },
        "templates": [copy.deepcopy(by_model[model]) for model in models],
        "candidate_settings": {model: candidate_settings(model) for model in models},
        "screen": {"systems": list(SYSTEMS), "data_seeds": [DATA_SEEDS[0]], "fit_seeds": [0], "seconds": 60},
        "confirm": {"systems": list(SYSTEMS), "data_seeds": list(DATA_SEEDS),
                    "fit_seeds": [0, 1, 2], "seconds": 300, "top_k": 2},
        "selection": "minimize failed RHS count, then mean(log10(max(heldout std-NRMSE,1e-12)) + 0.1*expression_complexity); failed RHS loss=6; ties by candidate index",
        "reference_evaluation": "Structure and coefficient diagnostics only; general symbolic equality disabled for every candidate. Reference is withheld from run_regression and scored after prediction. Formal runner defaults are unchanged.",
        "resources": {"cpu": slot_policy("cpu", cpus=cpus[:4], memory_limit_mb=8192)},
        "source_fingerprint": source_fingerprint(ROOT),
        "environment_fingerprint": environment_fingerprint(),
        "script_sha256": script_hash,
    }
    write(output / "protocol.json", protocol)
    print(json.dumps({"output": str(output), "models": models,
                      "screen_jobs": len(models) * 8 * len(SYSTEMS),
                      "confirm_jobs_max": len(models) * 2 * len(SYSTEMS) * len(DATA_SEEDS)}, indent=2))


def run(output: Path, models):
    import numpy as np
    from kd.benchmark_execution import execution_policy, supervise, case_lock
    from kd.benchmark_resources import slot_policy

    output = output.resolve()
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    if set(models) != set(protocol["models"]):
        raise ValueError("Run models must match the immutable protocol")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != protocol["script_sha256"]:
        raise ValueError("Calibration script changed after protocol creation")
    policy_cpu = slot_policy("cpu", cpus=sorted(os.sched_getaffinity(0))[:4], memory_limit_mb=8192)

    def trial(model, index, system, data_seed, fit_seed, stage):
        case = copy.deepcopy(next(case for case in protocol["templates"] if case["model"] == model))
        candidate = protocol["candidate_settings"][model][index]
        case["model_params"].update(candidate["parameters"])
        policy = execution_policy(protocol[stage]["seconds"], setup_timeout=120,
                                 score_timeout=60, resource_policy=policy_cpu)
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
                raise RuntimeError(f"Interrupted worker requires explicit recovery: {directory}")
            write(directory / "job.json", job)
            outcome = supervise(
                [sys.executable, str(Path(__file__).resolve()), "--worker", str(directory / "job.json")],
                cwd=directory, log_path=directory / "run.log", phase_path=directory / "phase.json",
                policy=policy, device="cpu", model=model,
            )
            if outcome["resource_limit"] or outcome["timeout_phase"] or outcome["returncode"]:
                result = {"status": "resource_limit" if outcome["resource_limit"] else
                          "timeout" if outcome["timeout_phase"] else "error"}
            elif (directory / "worker_result.json").exists():
                result = json.loads((directory / "worker_result.json").read_text(encoding="utf-8"))
            else:
                result = {"status": "error", "error": "Missing worker result"}
            result.update(model=model, candidate_index=index, system=system,
                          data_seed=data_seed, fit_seed=fit_seed, stage=stage,
                          supervision=outcome, trial_id=directory.name)
            write(terminal, result)
            print(f"{model} {stage} c{index} {system} data={data_seed} fit={fit_seed}: {result['status']}", flush=True)
            return result

    def rank(rows, model):
        return rank_candidates(rows, protocol["candidate_settings"][model], protocol["systems"])

    from kd.benchmark_identity import source_fingerprint
    source = protocol["source_fingerprint"]["sha256"]
    if source_fingerprint(ROOT)["sha256"] != source:
        raise ValueError("Source fingerprint changed after protocol preparation")

    for model in models:
        rows = []
        for index in range(8):
            for system in protocol["screen"]["systems"]:
                rows.append(trial(model, index, system,
                                  protocol["screen"]["data_seeds"][0],
                                  protocol["screen"]["fit_seeds"][0], "screen"))
                write(output / f"{model}_screen_progress.json", {
                    "completed_jobs": len(rows), "rankings": rank(rows, model)})
        screened = rank(rows, model)
        write(output / f"{model}_screen_ranking.json", screened)
        confirmation = []
        for index in [row["candidate_index"] for row in screened[:protocol["confirm"]["top_k"]]]:
            for system in protocol["confirm"]["systems"]:
                for data_seed, fit_seed in zip(protocol["confirm"]["data_seeds"], protocol["confirm"]["fit_seeds"]):
                    confirmation.append(trial(model, index, system, data_seed, fit_seed, "confirm"))
                    write(output / f"{model}_confirm_progress.json", {
                        "completed_jobs": len(confirmation), "rankings": rank(confirmation, model)})
        confirmed = rank(confirmation, model)
        winner = confirmed[0]
        recommendation = {
            "status": "development_candidate" if winner["failed_rhs"] == 0 else "candidate_with_failures",
            "formal_run_ready": False,
            "selected": winner,
            "parameters": {
                **next(case for case in protocol["templates"] if case["model"] == model)["model_params"],
                **protocol["candidate_settings"][model][winner["candidate_index"]]["parameters"],
            },
            "screen_ranking": screened, "confirm_ranking": confirmed,
        }
        write(output / f"{model}_recommendation.json", recommendation)
    write(output / "completed.json", {"models": models, "formal_run_ready": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--models", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.prepare:
        prepare(args.output_dir, args.models)
    else:
        run(args.output_dir, args.models)
