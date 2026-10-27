"""Inventory and adapter audit for the proposed formal benchmark; never fits models.

Run probes on the experiment server; --offline exports only local metadata.
Each PDE loader gets an isolated bounded process in server mode.
This records capability, not numerical accuracy or admission to a result table.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({
            k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
            for k, v in row.items()
        } for row in rows)


def worker(name, output):
    import run_benchmark as runner
    from kd.benchmark_capabilities import failure_status, validate_pde
    from kd.dataset._equations import targets

    catalog, _ = runner.dataset_catalog()
    cases = runner.build_experiments(catalog, datasets=[name], profile="full")
    seen, pairs = [], []
    # Explicit generation seed: algorithms must not receive different equations.
    for case in cases:
        if name == "pdeformer_sinus":
            case["dataset_params"]["seed"] = 0
    try:
        for instance, data in runner._load_instances(cases[0]):
            seen.append(str(instance))
            for case in cases:
                try:
                    if case["task"] in {"pde", "steady_pde"}:
                        validate_pde(data, case["model"])
                        bindings = [t.to_dict() for t in targets(data)]
                    else:
                        # Preparation only; do not instantiate or fit any model.
                        import numpy as np
                        problems = list(runner._case_problems(data, case))
                        if not problems:
                            raise ValueError("No target prepared")
                        bindings = []
                        for problem in problems:
                            shapes = {}
                            for key in ("X_train", "y_train", "X_test", "y_test"):
                                if key in problem:
                                    value = np.asarray(problem[key])
                                    if not np.isfinite(value).all():
                                        raise ValueError(f"Nonfinite prepared {key}")
                                    shapes[key] = list(value.shape)
                            bindings.append({"key": problem["target"], "shapes": shapes})
                    status, reason = "supported", ""
                except Exception as exc:
                    status, reason = failure_status(exc), f"{type(exc).__name__}: {exc}"
                    bindings = []
                pairs.append({
                    "dataset": name, "instance": str(instance), "model": case["model"],
                    "status": status, "reason": reason,
                    "targets": bindings,
                })
        result = {"dataset": name, "enumeration_complete": True, "instances": seen,
                  "pairs": pairs, "fit_evidence": "not_run"}
    except Exception as exc:
        result = {"dataset": name, "enumeration_complete": False, "instances": seen,
                  "pairs": pairs, "status": failure_status(exc),
                  "reason": f"{type(exc).__name__}: {exc}", "fit_evidence": "not_run"}
    write(output, result)


def runtime_worker(model, output):
    import run_benchmark as runner
    from kd.benchmark_compatibility import _runtime
    catalog, _ = runner.dataset_catalog()
    case = next(c for c in runner.build_experiments(
        catalog, datasets=list(catalog), models=[model], profile="full"))
    if os.environ.get("KD_AUDIT_RUNTIME_CONFIG"):
        overrides = json.loads(Path(os.environ["KD_AUDIT_RUNTIME_CONFIG"]).read_text())
        case["model_params"].update(overrides.get(model, {}))
    write(output, _runtime(runner, model, case["model_params"]))


def disposition(card):
    if not card["schedulable"]:
        role = card.get("benchmark_role")
        if card.get("role") == "test_only":
            return "paired_test", "Used only with rubber_train; not an independent fit"
        if role in {"duplicate", "training_asset", "fixed_sample_variant"}:
            return role, "; ".join(card.get("requirements", []))
        return "unintegrated", "; ".join(card.get("requirements", []))
    if card.get("benchmark_role") == "development":
        return "development", "Preserve existing development designation; exclude from independent main score"
    if card.get("source") == "symbolic" or card.get("benchmark_role") == "core_main":
        return "main_candidate", "Requires frozen configuration and validation"
    return "extension_candidate", "Separate scientific track; requires source and protocol checks"


def audit(output, timeout, *, offline=False, all_tasks=False):
    import run_benchmark as runner
    from scripts.export_dataset_inventory import coverage_inventory

    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory; preserve earlier audit evidence")
    output.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        inventory = coverage_inventory(expand_instances=True)
    write(output / "dataset_inventory.json", inventory)
    catalog, _ = runner.dataset_catalog()
    cases = runner.build_experiments(catalog, datasets=list(catalog), profile="full")
    by_pair = {(c["dataset"], c["model"]): c for c in cases}
    resolved = {}
    for case in cases:
        key = f'{case["model"]}/{case["task"]}'
        resolved.setdefault(key, {
            "model": case["model"], "task": case["task"],
            "model_params": case["model_params"], "run_params": case["run_params"],
            "default_device": case["device"], "status": "existing_defaults_not_approved",
        })
    write(output / "current_resolved_defaults.json", resolved)
    child_env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                 "MKL_NUM_THREADS": "2", "JULIA_PKG_OFFLINE": "true"}
    probes = {}
    names = [n for n, c in catalog.items() if c.get("role") != "test_only" and
             (all_tasks or c["task"] in {"pde", "steady_pde"})]
    for index, name in enumerate([] if offline else names, 1):
        destination = output / "probes" / f"{name}.json"
        log = destination.with_suffix(".log")
        destination.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with log.open("w", encoding="utf-8") as stream:
            try:
                completed = subprocess.run(
                    [sys.executable, __file__, "--worker", name, "--output-dir", str(destination)],
                    stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, env=child_env,
                )
                if not destination.exists():
                    write(destination, {"dataset": name, "status": "probe_error",
                                        "reason": f"worker exit {completed.returncode}"})
            except subprocess.TimeoutExpired:
                write(destination, {"dataset": name, "status": "probe_timeout",
                                    "reason": f"Loader/capability exceeded {timeout}s; no fit attempted"})
        probes[name] = json.loads(destination.read_text(encoding="utf-8"))
        print(f"{index}/{len(names)} {name}: "
              f"{probes[name].get('status', 'enumerated')} {time.monotonic()-started:.1f}s", flush=True)
    runtimes = {model: {"status": "not_checked"} for model in runner.BASELINES}
    for model in ([] if offline else runner.BASELINES):
        destination = output / "runtime" / f"{model}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.with_suffix(".log").open("w", encoding="utf-8") as stream:
            try:
                completed = subprocess.run(
                    [sys.executable, __file__, "--runtime-worker", model,
                     "--output-dir", str(destination)],
                    stdout=stream, stderr=subprocess.STDOUT, timeout=60, env=child_env,
                )
                if not destination.exists():
                    write(destination, {"status": "error", "error": f"worker exit {completed.returncode}"})
            except subprocess.TimeoutExpired:
                write(destination, {"status": "timeout", "error": "runtime import/check exceeded 60s"})
        runtimes[model] = json.loads(destination.read_text(encoding="utf-8"))
        print(f"runtime {model}: {runtimes[model]['status']}", flush=True)

    ledger, matrix = [], []
    for card in inventory["rows"]:
        name = card["dataset"]
        role, note = disposition(card)
        ledger.append({
            "dataset": name, "task": card["numerical_task"], "scientific_task": card["scientific_task"],
            "physical_family": card["physical_family"], "disposition": role, "reason": note,
            "in_catalog": name in catalog,
            "asset_check_location": "local" if offline else "server",
            "assets_present": card["available"], "missing_patterns": card["missing_patterns"],
            "n_instances": card.get("n_instances"),
            "n_targets_per_method_seed": card.get("n_targets_per_method_seed"),
            "requirements": card["requirements"],
        })
        if name not in catalog:
            continue
        for model in runner.BASELINES:
            status, reason = "task_unsupported", "Baseline has no adapter for this task"
            if role == "paired_test":
                status, reason = role, note
            elif (name, model) in by_pair:
                status, reason = "capability_not_probed", "Task adapter declared; full server preflight required"
                if not card["available"]:
                    status, reason = "missing_asset", "; ".join(card["missing_patterns"])
                elif name in probes:
                    probe = probes[name]
                    rows = [p for p in probe.get("pairs", []) if p["model"] == model]
                    if not probe.get("enumeration_complete"):
                        status, reason = probe.get("status", "probe_error"), probe.get("reason", "incomplete enumeration")
                    elif rows:
                        failures = [p for p in rows if p["status"] != "supported"]
                        status = "supported" if not failures else (
                            failures[0]["status"] if len(failures) == len(rows) else "mixed_instances")
                        reason = "; ".join(sorted({p["reason"] for p in failures}))
                    else:
                        status, reason = "probe_error", "No instance enumerated"
                if name == "pdeformer_sinus" and status == "supported":
                    status, reason = "library_review_required", (
                        "Target API passes; unknown coefficient functions require an explicitly validated library")
            matrix.append({
                "dataset": name, "model": model, "task": card["numerical_task"], "disposition": role,
                "adapter_status": status, "reason": reason,
                "runtime_import_status": runtimes[model]["status"],
                "configuration_status": "not_frozen", "fit_evidence": "not_run",
                "task_adapter_declared": (name, model) in by_pair,
            })
    assert len({row["dataset"] for row in ledger}) == len(ledger)
    assert {row["dataset"] for row in ledger if row["in_catalog"]} == set(catalog)
    assert len(matrix) == len(catalog) * len(runner.BASELINES)
    assert len({(r["dataset"], r["model"]) for r in matrix}) == len(matrix)
    table(output / "coverage_ledger.csv", ledger)
    table(output / "baseline_dataset_matrix.csv", matrix)
    write(output / "runtime_checks.json", runtimes)
    write(output / "scope_proposal.json", {
        "status": "proposal_not_launch_config", "formal_run_ready": False,
        "seeds": [0, 1, 2, 3, 4], "fit_seconds_per_target": 300,
        "tasks": list(runner.TASKS), "baselines": list(runner.BASELINES),
        "baseline_tasks": {m: list(v["tasks"]) for m, v in runner.BASELINES.items()},
        "explicit_catalog_datasets": list(catalog),
        "excluded_from_independent_main": [r for r in ledger if r["disposition"] in
            {"development", "paired_test", "duplicate", "fixed_sample_variant", "training_asset", "unintegrated"}],
        "required_gates": ["all_assets_reconciled", "independent_development_calibration",
                           "candidate_library_audit", "all_instance_target_preflight",
                           "frozen_parameters_data_seeds_resources_and_evaluator"],
    })
    summary = {
        "catalog_names": len(catalog), "ledger_names": len(ledger), "baselines": len(runner.BASELINES),
        "matrix_rows": len(matrix), "catalog_tasks": dict(Counter(c["task"] for c in catalog.values())),
        "dispositions": dict(Counter(r["disposition"] for r in ledger)),
        "adapter_statuses": dict(Counter(r["adapter_status"] for r in matrix)),
        "audit_mode": "offline_metadata" if offline else "server_capability",
        "missing_asset_names": [r["dataset"] for r in ledger if not r["assets_present"]],
        "opt_in_catalog_names": sum(bool(c.get("opt_in")) for c in catalog.values()),
        "declared_task_pairs_one_seed": len(cases),
        "declared_task_pairs_by_task": dict(Counter(c["task"] for c in cases)),
        "datasets_probed": len(probes),
        "enumerations_complete": sum(bool(p.get("enumeration_complete")) for p in probes.values()),
        "pde_datasets_probed": sum(catalog[n]["task"] in {"pde", "steady_pde"} for n in probes),
        "pde_enumerations_complete": sum(bool(p.get("enumeration_complete")) for n, p in probes.items()
                                         if catalog[n]["task"] in {"pde", "steady_pde"}),
        "all_ledger_names_unique": True, "all_catalog_method_pairs_present": True,
        "runtime_ok": sum(r["status"] == "ok" for r in runtimes.values()),
        "formal_run_ready": False, "fits_executed": 0,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write(output / "audit_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker")
    parser.add_argument("--runtime-worker")
    parser.add_argument("--loader-timeout", type=float, default=90)
    parser.add_argument("--offline", action="store_true",
                        help="Local metadata only: no loader probes, model imports, fits or connections")
    parser.add_argument("--all-tasks", action="store_true", help="Probe every schedulable dataset, not just PDE")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.output_dir)
    elif args.runtime_worker:
        runtime_worker(args.runtime_worker, args.output_dir)
    else:
        audit(args.output_dir, args.loader_timeout, offline=args.offline, all_tasks=args.all_tasks)
