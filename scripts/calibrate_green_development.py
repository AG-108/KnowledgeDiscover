"""Select Green search settings on whole-forcing development splits."""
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
from scripts.calibrate_ode_sindy_development import digest, write

DATASETS = (
    "green_advection", "green_helmholtz", "green_negative_helmholtz",
    "green_laplace", "green_periodic_helmholtz", "green_jump_green",
)
METHODS = ("green_dso", "green_basis")
DSO_GRAMMARS = {
    "compact_piecewise": ("add", "sub", "mul", "div", "abs", "const", "lt"),
    "smooth_piecewise": ("add", "sub", "mul", "div", "sin", "cos", "exp", "abs", "const", "lt"),
    "smooth_no_piecewise": ("add", "sub", "mul", "div", "sin", "cos", "exp", "abs", "const"),
}


def candidates(model, template):
    if model == "green_dso":
        default = copy.deepcopy(template["model_params"])
        rows = [
            {**default, "function_set": list(DSO_GRAMMARS["smooth_piecewise"]),
             "n_samples": 20000, "batch_size": 200, "max_length": 24,
             "const_params": {"options": {"maxiter": 15}}},
            {**default, "function_set": list(DSO_GRAMMARS["compact_piecewise"]),
             "n_samples": 20000, "batch_size": 200, "max_length": 24,
             "const_params": {"options": {"maxiter": 15}}},
            {**default, "function_set": list(DSO_GRAMMARS["compact_piecewise"]),
             "n_samples": 50000, "batch_size": 200, "max_length": 24,
             "const_params": {"options": {"maxiter": 15}}},
            {**default, "function_set": list(DSO_GRAMMARS["compact_piecewise"]),
             "n_samples": 20000, "batch_size": 200, "max_length": 32,
             "const_params": {"options": {"maxiter": 50}}},
            {**default, "function_set": list(DSO_GRAMMARS["smooth_piecewise"]),
             "n_samples": 50000, "batch_size": 200, "max_length": 32,
             "const_params": {"options": {"maxiter": 50}}},
            {**default, "function_set": list(DSO_GRAMMARS["smooth_no_piecewise"]),
             "n_samples": 50000, "batch_size": 200, "max_length": 32,
             "const_params": {"options": {"maxiter": 50}}},
            {**default, "function_set": list(DSO_GRAMMARS["compact_piecewise"]),
             "n_samples": 50000, "batch_size": 500, "max_length": 16,
             "const_params": {"options": {"maxiter": 100}}},
            {**default, "function_set": list(DSO_GRAMMARS["smooth_piecewise"]),
             "n_samples": 20000, "batch_size": 500, "max_length": 16,
             "const_params": {"options": {"maxiter": 100}}},
        ]
        return rows
    if model == "green_basis":
        default = copy.deepcopy(template["model_params"])
        return [
            {**default, "degree": degree, "rcond": rcond}
            for degree, rcond in ((0, 1e-10), (1, 1e-10), (2, 1e-10), (3, 1e-10),
                                  (4, 1e-10), (5, 1e-10), (2, 1e-8), (3, 1e-8))
        ]
    raise ValueError(model)


def development_split(dataset, seed):
    """Carve early-stop forcings from train; reserve validation/test columns."""
    import numpy as np

    split = dataset.split(seed)
    train = np.asarray(split["train"], dtype=int)
    rng = np.random.default_rng(48151 + seed)
    shuffled = rng.permutation(train)
    n_early = max(1, int(math.ceil(len(shuffled) * 0.2)))
    early = shuffled[:n_early]
    fit = shuffled[n_early:]
    validation = np.asarray(split["validation"], dtype=int)
    test = np.asarray(split["test"], dtype=int)
    groups = [set(map(int, values)) for values in (fit, early, validation, test)]
    if any(groups[i] & groups[j] for i in range(len(groups)) for j in range(i + 1, len(groups))):
        raise RuntimeError("Green forcing partitions overlap")
    return dict(fit=fit.tolist(), early_stop=early.tolist(),
                validation=validation.tolist(), test=test.tolist(),
                protocol="fit/early_stop/validation/test whole_forcing split",
                source_split=split)


def rank_candidates(rows, expected_per_candidate):
    ranking = []
    for index in sorted({row["config_index"] for row in rows}):
        selected = [row for row in rows if row["config_index"] == index]
        valid = [row for row in selected if row["status"] == "ok"
                 and row.get("validation_nrmse") is not None
                 and math.isfinite(row["validation_nrmse"])
                 and row.get("expression_complexity") is not None]
        failures = expected_per_candidate - len(valid)
        loss = sum(math.log10(max(row["validation_nrmse"], 1e-12))
                   + 0.1 * row["expression_complexity"] for row in valid)
        ranking.append(dict(config_index=index, valid=len(valid), expected=expected_per_candidate,
                            failures=failures,
                            loss=(loss + 6 * failures) / expected_per_candidate))
    return sorted(ranking, key=lambda row: (row["failures"], row["loss"], row["config_index"]))


def worker(job_path):
    import numpy as np
    import run_benchmark as runner
    from kd.benchmark_execution import PhaseClock, fit_call
    from kd.dataset._green import load_green

    job = json.loads(job_path.read_text())
    clock = PhaseClock(job_path.parent / "phase.json",
                       started=float(os.environ["KD_BENCHMARK_STARTED"]), policy=job["policy"])
    try:
        dataset = load_green(job["dataset"])
        split = job["split"]
        view = dataset.training_view({"train": split["fit"], "validation": split["early_stop"]})
        model = runner._new_model(job["model"], job["parameters"])
        with clock:
            fit_call(model.fit, view)
        kernel = model.kernel(dataset.kernel_inputs)
        columns = split["validation"]
        prediction = dataset.forward(kernel, columns)
        truth = dataset.U[:, columns]
        scale = max(float(np.sqrt(np.mean(view["response"] ** 2))), 1e-15)
        nrmse = float(np.sqrt(np.mean((prediction - truth) ** 2)) / scale)
        if not np.isfinite(nrmse):
            raise ValueError("Nonfinite Green validation response error")
        expression = getattr(model, "best_expression_", getattr(model, "expression_", ""))
        complexity = runner.expression_metrics(expression)["expression_complexity"]
        result = dict(status="ok", validation_nrmse=nrmse,
                      expression=str(expression), expression_complexity=complexity,
                      fit_forcings=split["fit"], early_stop_forcings=split["early_stop"],
                      validation_forcings=columns, test_forcings=split["test"],
                      validation_total_responses=int(prediction.size),
                      kernel_shape=list(kernel.shape), stop_reason=getattr(model, "stop_reason_", None))
    except Exception as exc:
        traceback.print_exc()
        result = dict(status="error", error=f"{type(exc).__name__}: {exc}")
    result.update(clock.times())
    write(job_path.parent / "worker_result.json", result)


def probe(output, models):
    from kd.benchmark_execution import execution_policy, supervise
    from kd.benchmark_identity import source_fingerprint
    from kd.benchmark_resources import validate_host, worker_command

    protocol = json.loads((output / "protocol.json").read_text())
    if list(models) != protocol["models"]:
        raise ValueError("Probe models must match the immutable protocol")
    if source_fingerprint(ROOT)["sha256"] != protocol["source_fingerprint"]["sha256"]:
        raise ValueError("Source fingerprint changed after protocol preparation")
    checks = {}
    dataset_name, seed = DATASETS[0], 0
    from kd.dataset._green import load_green
    dataset = load_green(dataset_name)
    split = development_split(dataset, seed)
    for model in models:
        slot = protocol["resource_slots"][model]
        validate_host(slot)
        parameters = copy.deepcopy(protocol["candidate_parameters"][model][0])
        if model == "green_dso":
            parameters["seed"] = seed
            parameters["device"] = "cuda:0"
        job = dict(model=model, config_index=0, dataset=dataset_name, seed=seed,
                   stage="probe", parameters=parameters, split=split,
                   policy=execution_policy(15, setup_timeout=120, score_timeout=60,
                                           resource_policy=slot),
                   case=copy.deepcopy(protocol["templates"][model]))
        directory = output / "probes" / digest(job)
        directory.mkdir(parents=True, exist_ok=True)
        write(directory / "job.json", job)
        outcome = supervise(
            worker_command([sys.executable, str(Path(__file__).resolve()),
                            "--worker", str(directory / "job.json")], slot),
            cwd=directory, log_path=directory / "run.log",
            phase_path=directory / "phase.json", policy=job["policy"],
            device=slot["slot"], model=model,
        )
        if outcome["resource_limit"] or outcome["timeout_phase"] or outcome["returncode"]:
            result = dict(status="resource_limit" if outcome["resource_limit"] else
                          "timeout" if outcome["timeout_phase"] else "error")
        elif (directory / "worker_result.json").exists():
            result = json.loads((directory / "worker_result.json").read_text())
        else:
            result = dict(status="error", error="Missing probe worker result")
        result.update(model=model, dataset=dataset_name, seed=seed, supervision=outcome)
        checks[model] = result
        write(output / "probe_summary.json", {"checks": checks, "formal_run_ready": False})
    if any(result["status"] != "ok" for result in checks.values()):
        raise RuntimeError("Green deployment probe failed; full calibration was not started")


def prepare(output, models):
    import run_benchmark as runner
    from kd.benchmark_identity import asset_fingerprints, environment_fingerprint, source_fingerprint
    from kd.benchmark_resources import slot_policy
    from kd.dataset._green import GREEN_SPECS

    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if set(models) - set(METHODS) or not models:
        raise ValueError(f"models must be selected from {METHODS}")
    catalog, _ = runner.dataset_catalog()
    templates = {}
    cases = []
    for model in models:
        rows = runner.build_experiments(catalog, tasks=("green",), models=[model],
                                        datasets=list(DATASETS), profile="full")
        by_dataset = {row["dataset"]: row for row in rows}
        if set(by_dataset) != set(DATASETS):
            raise RuntimeError(f"Incomplete Green template coverage for {model}")
        templates[model] = copy.deepcopy(by_dataset[DATASETS[0]])
        cases.extend(rows)
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < (8 if "green_dso" in models and "green_basis" in models else 4):
        raise RuntimeError("Separate four-core CPU/GPU slots required for the selected Green methods")
    slot_cpus = {"cpu": cpus[:4], "gpu": cpus[4:8] if len(cpus) >= 8 else cpus[:4]}
    protocol = {
        "purpose": "whole_forcing_green_development_selection",
        "formal_run_ready": False,
        "models": models,
        "datasets": list(DATASETS),
        "dataset_source_paths": {name: GREEN_SPECS[name]["path"] for name in DATASETS},
        "templates": templates,
        "assets": asset_fingerprints(ROOT, cases)[0],
        "candidate_parameters": {model: candidates(model, templates[model]) for model in models},
        "screen": {"split_seeds": [0], "seconds": 60},
        "confirm": {"split_seeds": [1, 2], "seconds": 300, "top_k": 2},
        "split": "base split 60/20/20 by whole forcing; carve 20% of training forcings for DSO early stopping; validate only on validation forcing; test forcing is never used in selection",
        "selection": "fewest failed dataset/split fits, then mean(log10(max(validation NRMSE,1e-12))+0.1*expression token complexity); missing fit loss=6; ties by config index",
        "scientific_scope": "Six registered base families only; noisy and parameter variants are separate matrix targets. Their forcing-column equivalence is not certified.",
        "resource_slots": {model: slot_policy("gpu" if model == "green_dso" else "cpu",
                                                cpus=slot_cpus["gpu" if model == "green_dso" else "cpu"],
                                                memory_limit_mb=8192)
                           for model in models},
        "source_fingerprint": source_fingerprint(ROOT),
        "environment_fingerprint": environment_fingerprint(),
    }
    output.mkdir(parents=True)
    write(output / "protocol.json", protocol)
    print(json.dumps({"output": str(output), "models": models,
                      "screen_fits_per_model": 8 * len(DATASETS),
                      "confirm_fits_per_model": 2 * len(DATASETS) * 2}, indent=2))


def run(output, models):
    from kd.benchmark_execution import case_lock, execution_policy, supervise
    from kd.benchmark_identity import asset_fingerprints, source_fingerprint
    from kd.benchmark_resources import validate_host, worker_command
    from kd.dataset._green import load_green

    output = output.resolve()
    protocol = json.loads((output / "protocol.json").read_text())
    if list(models) != protocol["models"]:
        raise ValueError("Run models must match the immutable protocol")
    probe_path = output / "probe_summary.json"
    if not probe_path.is_file():
        raise ValueError("Run the bounded deployment probe before Green calibration")
    probe_checks = json.loads(probe_path.read_text()).get("checks", {})
    if set(probe_checks) != set(models) or any(row.get("status") != "ok" for row in probe_checks.values()):
        raise ValueError("Green deployment probes must pass before calibration")
    if source_fingerprint(ROOT)["sha256"] != protocol["source_fingerprint"]["sha256"]:
        raise ValueError("Source fingerprint changed after protocol preparation")
    for model in models:
        slot = protocol["resource_slots"][model]
        validate_host(slot)
    catalog, _ = __import__("run_benchmark").dataset_catalog()
    cases = [row for model in models for row in __import__("run_benchmark").build_experiments(
        catalog, tasks=("green",), models=[model], datasets=list(DATASETS), profile="full")]
    actual_assets = asset_fingerprints(ROOT, cases)[0]
    if actual_assets != protocol["assets"]:
        raise ValueError("Green input asset identity changed after protocol preparation")

    datasets = {name: load_green(name) for name in DATASETS}
    splits = {(name, seed): development_split(datasets[name], seed)
              for name, seed in itertools.product(DATASETS, (0, 1, 2))}

    def trial(model, index, dataset_name, seed, stage):
        slot = protocol["resource_slots"][model]
        template = copy.deepcopy(protocol["templates"][model])
        parameters = copy.deepcopy(protocol["candidate_parameters"][model][index])
        if model == "green_dso":
            parameters["seed"] = seed
            parameters["device"] = "cuda:0"
        case = template
        split = splits[(dataset_name, seed)]
        seconds = protocol[stage]["seconds"]
        policy = execution_policy(seconds, setup_timeout=120, score_timeout=60,
                                  resource_policy=slot)
        job = dict(model=model, config_index=index, dataset=dataset_name, seed=seed,
                   stage=stage, parameters=parameters, split=split,
                   policy=policy, case=case)
        directory = output / "trials" / digest(job)
        directory.mkdir(parents=True, exist_ok=True)
        terminal = directory / "result.json"
        with case_lock(directory):
            if terminal.exists():
                return json.loads(terminal.read_text())
            if (directory / "worker.json").exists():
                raise RuntimeError(f"Interrupted Green worker requires audit: {directory}")
            write(directory / "job.json", job)
            outcome = supervise(
                worker_command([sys.executable, str(Path(__file__).resolve()),
                                "--worker", str(directory / "job.json")], slot),
                cwd=directory, log_path=directory / "run.log",
                phase_path=directory / "phase.json", policy=policy, device=slot["slot"],
                model=model,
            )
            if outcome["resource_limit"] or outcome["timeout_phase"] or outcome["returncode"]:
                result = dict(status="resource_limit" if outcome["resource_limit"] else
                              "timeout" if outcome["timeout_phase"] else "error")
            elif (directory / "worker_result.json").exists():
                result = json.loads((directory / "worker_result.json").read_text())
            else:
                result = dict(status="error", error="Missing worker result")
            result.update(model=model, config_index=index, dataset=dataset_name,
                          seed=seed, stage=stage, trial_id=directory.name,
                          supervision=outcome)
            write(terminal, result)
            print(f"{model} {stage} c{index} {dataset_name} s{seed}: "
                  f"{result['status']} {result.get('validation_nrmse')}", flush=True)
            return result

    all_rows = []
    expected_keys = set()
    for model in models:
        rows = []
        for stage in ("screen", "confirm"):
            spec = protocol[stage]
            indices = range(8) if stage == "screen" else [row["config_index"] for row in ranking[:2]]
            stage_rows = []
            for index, dataset_name, seed in itertools.product(indices, DATASETS, spec["split_seeds"]):
                row = trial(model, index, dataset_name, seed, stage)
                rows.append(row)
                stage_rows.append(row)
                all_rows.append(row)
                expected_keys.add((model, stage, index, dataset_name, seed))
                write(output / f"{model}_{stage}_progress.json",
                      {"completed_jobs": len(stage_rows), "status_counts": {
                          status: sum(item["status"] == status for item in stage_rows)
                          for status in sorted({item["status"] for item in stage_rows})}})
            ranking = rank_candidates(stage_rows, len(DATASETS) * len(spec["split_seeds"]))
            write(output / f"{model}_{stage}_ranking.json", ranking)
        winner = ranking[0]
        recommendation = dict(
            status=("blocked_no_valid_candidate" if not ranking or ranking[0]["valid"] == 0
                    else "development_candidate" if winner["failures"] == 0
                    else "candidate_with_failures"),
            formal_run_ready=False, selected=winner,
            parameters=protocol["candidate_parameters"][model][winner["config_index"]],
            confirm_ranking=ranking,
            test_forcings="held out in every development split; no test score used for selection")
        write(output / f"{model}_recommendation.json", recommendation)
    actual_keys = [(row["model"], row["stage"], row["config_index"], row["dataset"], row["seed"])
                   for row in all_rows]
    if len(actual_keys) != len(set(actual_keys)) or set(actual_keys) != expected_keys:
        raise RuntimeError("Green calibration coverage has duplicate, extra, or missing jobs")
    audit = {"expected_jobs": len(expected_keys), "actual_jobs": len(actual_keys),
             "duplicates": len(actual_keys) - len(set(actual_keys)),
             "missing": sorted(expected_keys - set(actual_keys)),
             "status_counts": {status: sum(row["status"] == status for row in all_rows)
                               for status in sorted({row["status"] for row in all_rows})},
             "formal_run_ready": False}
    write(output / "completion_audit.json", audit)
    write(output / "completed.json", dict(models=models, formal_run_ready=False,
                                            completion_audit="completion_audit.json"))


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
        if args.output_dir is None:
            parser.error("--output-dir is required with --prepare")
        prepare(args.output_dir, args.models)
    elif args.probe:
        if args.output_dir is None:
            parser.error("--output-dir is required with --probe")
        probe(args.output_dir.resolve(), args.models)
    else:
        if args.output_dir is None:
            parser.error("--output-dir is required")
        run(args.output_dir, args.models)
