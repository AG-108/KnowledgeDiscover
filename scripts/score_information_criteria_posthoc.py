"""Post-hoc AIC/BIC/AICc (and optional PDE PIC) for finished benchmark rows.

This is a separate, versioned scoring artifact.  It never refits a baseline and
never modifies source result rows: it reads each selected terminal row's
expression plus the frozen case configuration, rebuilds the training data
with the same loader/split code, and writes new files under ``--output``.

Reconstruction checks per row (recorded, never silently ignored):
* ``n_train``/``n_test`` equal the stored values;
* the held-out MSE recomputed from the exported expression is compared with the
  stored ``test_mse`` (SR/ODE) or ``equation_residual_mse`` (PDE).  The stored
  value may come from the model's own ``predict``; a mismatch therefore flags
  either different data or an expression export that differs from the model.

Usage (kd-env):
  python scripts/score_information_criteria_posthoc.py \
      --results /tmp/kd_exp1_zip/effective_results_1995.json \
      --evidence /tmp/kd_exp1_zip/ev --output results/analysis/ic_posthoc_20261117 \
      [--tasks sr ode pde] [--pic-config configs/benchmark/pic_posthoc_experiment1.json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kd.benchmark_differentiation as differentiation  # noqa: E402
import run_benchmark as rb  # noqa: E402
from kd.benchmark_identity import canonical_case  # noqa: E402
from kd.benchmark_identity import file_digest as sha256  # noqa: E402
from kd.benchmark_noise import array_hash, pde_observations  # noqa: E402
from kd.benchmark_preparation import prepare_pde, temporal_block_holdout  # noqa: E402
from kd.benchmark_record import RECORD, case_rows, read_record, terminal_inputs  # noqa: E402
from kd.benchmark_sampling import input_directory, pde_from_view, requires_clean_field  # noqa: E402

SCRIPT_VERSION = "ic-posthoc-v3-frozen-fields"
SOURCE_FILES = (
    "run_benchmark.py", "kd/evaluation/information_criteria.py",
    "kd/metrics/pic_torch.py", "kd/metrics/physics_informed.py",
    "scripts/score_information_criteria_posthoc.py", "kd/benchmark_record.py",
    "kd/benchmark_noise.py", "kd/benchmark_sampling.py", "kd/benchmark_differentiation.py",
)
KEEP = ("name", "target_id", "task", "model", "dataset", "seed", "instance", "target",
        "status", "expression", "n_train", "n_test", "test_mse", "equation_residual_mse",
        "expression_complexity")


def relative_difference(a, b):
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return None
    return abs(a - b) / max(abs(b), 1e-300)


def _row_number(row, key):
    value = row.get(key)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def heldout_mse_regression(expression, problem):
    parsed = rb.expression_sympy(expression, problem["variable_names"])
    if parsed is None:
        return None
    import sympy as sp

    X = np.asarray(problem["X_test"], dtype=float)
    namespace = rb._regression_namespace(problem["variable_names"], X)
    free = sorted(parsed.free_symbols, key=str)
    if any(str(s) not in namespace for s in free):
        return None
    with np.errstate(all="ignore"):
        prediction = np.asarray(sp.lambdify(free, parsed, "numpy")(*(namespace[str(s)] for s in free)))
        if np.iscomplexobj(prediction):
            prediction = np.where(prediction.imag == 0, prediction.real, np.nan)
    prediction = np.broadcast_to(np.asarray(prediction, dtype=float), problem["y_test"].shape)
    if not np.all(np.isfinite(prediction)):
        return None
    return float(np.mean((prediction - problem["y_test"]) ** 2))


class CaseCache:
    """Load each case's data once; PDE views are shared per dataset."""

    def __init__(self, noise_protocol_root=None, noise_protocol_sha256=None):
        self.case_problems = {}
        self.pde_views = {}
        self.pde_evidence = {}
        self.frozen_cases = {}
        self.frozen_jobs = {}
        self.noise_protocol = None
        if noise_protocol_root is not None:
            root = Path(noise_protocol_root)
            if noise_protocol_sha256 is None or sha256(root / "execution_protocol.frozen.json") != noise_protocol_sha256:
                raise ValueError("Frozen noise protocol SHA256 is required and must match")
            self.noise_protocol = json.loads((root / "execution_protocol.frozen.json").read_text())
            for name, field in [("scope_cases.json", "scope_sha256"), ("expected_jobs.json", "expected_jobs_sha256"),
                                ("input_evidence.json", "input_evidence_sha256")]:
                if sha256(root / name) != self.noise_protocol[field]:
                    raise ValueError(f"Frozen noise control file changed: {name}")
            self.frozen_cases = {c["name"]: c for c in json.loads((root / "scope_cases.json").read_text())}
            self.frozen_jobs = {(j["case"], j["target_id"]): j for j in json.loads((root / "expected_jobs.json").read_text())}
            source = json.loads((root / "manifest/benchmark_manifest.json").read_text())
            if sha256(ROOT / "kd/benchmark_noise.py") != source["identity"]["code"]["files"]["kd/benchmark_noise.py"]:
                raise ValueError("Noise intervention implementation differs from frozen source")

    def verify_row(self, row, case):
        self.verify_case(case)
        if case.get("noise_intervention") is not None:
            job = self.frozen_jobs.get((row["name"], row["target_id"]))
            if job is None or any(row.get(k) != job.get(k) for k in ("task", "model", "dataset", "seed", "instance", "target")):
                raise ValueError("Source row is outside the frozen noise target roster")

    def verify_case(self, case):
        if case.get("noise_intervention") is None:
            return
        frozen = self.frozen_cases.get(case["name"])
        if frozen is None or canonical_case(frozen) != canonical_case(case):
            raise ValueError("Noise reconstruction requires the exact frozen case and explicit protocol")

    def verify_input(self, case, evidence):
        if case.get("noise_intervention") is None:
            return {"reconstruction_input_status": "clean_case"}
        self.verify_case(case)
        expected = case["noise_intervention"]["expected_input_hash"]
        if not evidence or evidence.get("input_hash") != expected:
            raise ValueError("Posthoc noise input hash differs from frozen expected input")
        return {"reconstruction_input_status": "verified_frozen_noise_input",
                "reconstructed_input_hash": evidence["input_hash"], "expected_input_hash": expected,
                "noise_fraction": case["noise_intervention"]["fraction"]}

    def problems(self, case):
        self.verify_case(case)
        key = json.dumps(case, sort_keys=True)
        if key not in self.case_problems:
            loaded = []
            for _, dataset in rb._load_instances(case):
                loaded.append(list(rb._case_problems(dataset, case)))
            self.case_problems[key] = loaded
        return self.case_problems[key]

    def pde_views_for(self, case):
        self.verify_case(case)
        if requires_clean_field(case):
            # Batches share the same dataset name and fit seed but differ in initial conditions.
            (_, dataset), = rb._load_instances(case)
            train, evaluation, _ = temporal_block_holdout(
                prepare_pde(dataset, case["model"]), case["run_params"]["test_size"])
            return train, evaluation
        if case.get("sampling_intervention"):
            train, evaluation, _ = pde_from_view(input_directory(ROOT, "input_views"), case)
            return train, evaluation
        key = (case["dataset"], json.dumps(case["dataset_params"], sort_keys=True),
               case["run_params"]["test_size"], json.dumps(case.get("noise_intervention"), sort_keys=True))
        if key not in self.pde_views:
            (_, dataset), = list(rb._load_instances(case))
            common = prepare_pde(dataset, "sindy")
            train, evaluation, _ = temporal_block_holdout(common, case["run_params"]["test_size"])
            train, evidence = pde_observations(train, evaluation, case)
            self.pde_evidence[key] = evidence
            self.pde_views[key] = (train, evaluation)
        train, evaluation = self.pde_views[key]
        self.verify_input(case, self.pde_evidence[key])
        return train, evaluation


def score_regression(row, case, cache):
    instance_index = int(row["target_id"][1:5])
    target_index = int(row["target_id"][7:11])
    problem = cache.problems(case)[instance_index][target_index]
    if problem["target"] != row["target"]:
        return {"reconstruction_status": "target_mismatch"}
    out = {"reconstructed_n_train": int(len(problem["X_train"])),
           "reconstructed_n_test": int(len(problem["X_test"]))}
    out.update(cache.verify_input(case, problem.get("metadata", {}).get("noise_intervention")))
    out["n_match"] = (out["reconstructed_n_train"] == _row_number(row, "n_train")
                      and out["reconstructed_n_test"] == _row_number(row, "n_test"))
    recomputed = heldout_mse_regression(row["expression"], problem)
    stored = _row_number(row, "test_mse")
    out.update(heldout_mse_recomputed=recomputed, heldout_mse_stored=stored,
               heldout_mse_relative_difference=relative_difference(recomputed, stored))
    out.update(rb.regression_training_information_criteria(row["expression"], problem))
    return out


def score_pde(row, case, cache, pic_config, pic_memo):
    train_options = {}
    test_options = {}
    if requires_clean_field(case):
        train, evaluation = cache.pde_views_for(case)
        if "clean_field" in row and row["clean_field"] != case["clean_field"]:
            raise ValueError("Source row does not match the verified clean_field")
    elif case.get("differentiation_intervention"):
        train, evaluation, _, train_ref, test_ref = differentiation.pde_from_view(
            input_directory(ROOT, "input_views"), case)
        if row.get("differentiation_intervention") != differentiation.evidence(case):
            raise ValueError("Differentiation source row does not match the verified view")
        if train_ref is not None:
            train_options["derivatives"] = train_ref
        test_options["derivatives"] = test_ref
    else:
        train, evaluation = cache.pde_views_for(case)
    out = {"reconstructed_n_train": int(np.asarray(train.usol).size),
           "pde_common_view": "temporal_block_holdout_shared"}
    if "clean_field" in case:
        out.update(reconstruction_input_status="verified_frozen_clean_field",
                   reconstructed_input_hash=case["clean_field"]["sha256"], batch=case["batch"])
    if case.get("noise_intervention") is not None:
        out.update(reconstruction_input_status="verified_frozen_noise_input",
                   reconstructed_input_hash=case["noise_intervention"]["expected_input_hash"],
                   expected_input_hash=case["noise_intervention"]["expected_input_hash"],
                   noise_fraction=case["noise_intervention"]["fraction"])
    if case.get("sampling_intervention") is not None:
        out.update(reconstruction_input_status="verified_frozen_sampling_input",
                   pde_common_view="frozen_sampling_training_view",
                   sampling_level=case["sampling_intervention"]["level"],
                   reconstructed_input_hash=case["sampling_intervention"]["sha256"])
    if case.get("differentiation_intervention"):
        spec = differentiation.configuration(case)
        out.update(reconstruction_input_status="verified_frozen_differentiation_input",
                   pde_common_view="frozen_differentiation_observation_view",
                   derivative_channel=spec["channel"], observation_fraction=spec["observation_fraction"],
                   reconstructed_input_hash=spec["sha256"])
    residual = rb.pde_equation_residual(row["expression"], evaluation, **test_options)
    stored = _row_number(row, "equation_residual_mse")
    recomputed = residual.get("equation_residual_mse")
    out.update(heldout_mse_recomputed=recomputed, heldout_mse_stored=stored,
               heldout_mse_relative_difference=relative_difference(recomputed, stored))
    out.update(rb.pde_training_information_criteria(row["expression"], train, **train_options))
    if pic_config is not None:
        out.update(score_pic(row, case, train, pic_config, pic_memo))
    return out


def score_pic(row, case, train, pic_config, pic_memo):
    """PIC is structure-only (coefficients refit by TLS); identical term sets on the
    same reference are deterministic, so they are computed once and reused."""
    try:
        terms, _ = rb.pde_pic_candidate(row["expression"])
    except Exception:
        terms = None
    # Equal structures can only share PIC on the exact same observed training
    # field and backend, including across noise levels.
    view_hash = (array_hash(train.x), array_hash(train.t), array_hash(train.usol))
    memo_key = (case["dataset"], int(case["seed"]), view_hash,
                json.dumps(pic_config, sort_keys=True), terms)
    if terms is not None and memo_key in pic_memo:
        reused = dict(pic_memo[memo_key][0])
        reused["pic_reused_from"] = pic_memo[memo_key][1]
        reused["pic_original_coefficients"] = list(rb.pde_pic_candidate(row["expression"])[1])
        reused["pic_evaluation_executed"] = False
        reused["pic_seconds_incremental"] = 0.0
        return reused
    pic_case = copy.deepcopy(case)
    pic_case.setdefault("evaluation", {})["physics_informed_pic"] = copy.deepcopy(pic_config)
    result = {"expression": row["expression"], "status": "ok"}
    started = time.perf_counter()
    rb._apply_physics_informed_pic(result, train, pic_case)
    result["pic_seconds"] = time.perf_counter() - started
    result["pic_seconds_incremental"] = result["pic_seconds"]
    result["pic_evaluation_executed"] = True
    result.pop("expression"), result.pop("status")
    if terms is not None:
        pic_memo[memo_key] = (result, f"{row['name']}/{row['target_id']}")
    return result


def selected_inputs(terminal_path, row):
    """Accept a first terminal or its exact summary projection in a results export."""
    case_data, terminal = terminal_inputs(terminal_path)
    first = json.loads(terminal)
    if first == {k: v for k, v in row.items() if k != "selected_terminal_relative"}:
        return case_data, terminal
    directory = terminal_path.parents[2]
    if (directory / RECORD).is_file():
        metadata = {"selected_terminal_relative", "original_case", "selection_policy", "selected_implementation"}
        selected = {k: v for k, v in row.items() if k not in metadata}
        for projected in case_rows(read_record(directory)):
            if projected["target_id"] == first["target_id"] and projected == selected:
                return case_data, terminal
    raise ValueError("Selected source row differs from its immutable terminal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tasks", nargs="+", default=["sr", "ode", "pde"])
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--pic-config")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--noise-protocol-root")
    parser.add_argument("--noise-protocol-sha256")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows_path = output / "rows.jsonl"
    if rows_path.exists():
        raise SystemExit(f"refusing to overwrite existing evidence: {rows_path}")
    rows = json.loads(Path(args.results).read_text())
    if isinstance(rows, dict):
        rows = rows.get("rows", rows.get("results"))
    pic_config = json.loads(Path(args.pic_config).read_text()) if args.pic_config else None
    if pic_config is not None and pic_config.get("cache_dir"):
        pic_config["cache_dir"] = str((output / "pic_reference_cache").resolve())
    selected = [r for r in rows if r.get("task") in args.tasks
                and (not args.models or r.get("model") in args.models)]
    if args.limit:
        selected = selected[:args.limit]
    cache, pic_memo, counts = CaseCache(args.noise_protocol_root, args.noise_protocol_sha256), {}, {}
    if args.noise_protocol_root:
        from threadpoolctl import threadpool_info
        pools = [p for p in threadpool_info() if p.get("user_api") == "blas"]
        if not pools or any(p["num_threads"] != 4 for p in pools):
            raise RuntimeError("Frozen noise reconstruction requires four BLAS threads, as in original input preflight")
    else:
        pools = []
    if len({(r["name"], r["target_id"]) for r in selected}) != len(selected):
        raise ValueError("Duplicate source target rows")
    started = time.time()
    with rows_path.open("x") as handle:
        for index, row in enumerate(selected):
            record = {key: row.get(key) for key in KEEP}
            terminal_path = Path(args.evidence) / row["selected_terminal_relative"]
            case_data, terminal = selected_inputs(terminal_path, row)
            case = json.loads(case_data)
            cache.verify_row(row, case)
            record.update(case_json_sha256=hashlib.sha256(case_data).hexdigest(),
                          selected_terminal_relative=row["selected_terminal_relative"],
                          source_terminal_sha256=hashlib.sha256(terminal).hexdigest())
            if row.get("status") != "ok" or not row.get("expression"):
                record["posthoc_status"] = "not_scored_source_row_not_ok"
                record["reconstruction_input_status"] = "not_reconstructed_source_failure_retained"
            else:
                t0 = time.perf_counter()
                try:
                    if row["task"] == "pde":
                        record.update(score_pde(row, case, cache, pic_config, pic_memo))
                    else:
                        record.update(score_regression(row, case, cache))
                    record["posthoc_status"] = "scored"
                except Exception as exc:  # reconstruction/evaluator failure is recorded
                    record.update(posthoc_status="reconstruction_error",
                                  posthoc_error=f"{type(exc).__name__}: {exc}")
                record["posthoc_seconds"] = time.perf_counter() - t0
            if terminal_inputs(terminal_path) != (case_data, terminal):
                raise ValueError("Source case or terminal changed during posthoc scoring")
            key = (record["task"], record.get("posthoc_status"), record.get("information_criterion_status"))
            counts[str(key)] = counts.get(str(key), 0) + 1
            handle.write(json.dumps(record, default=float) + "\n")
            handle.flush()
            if index % 50 == 0:
                print(f"[{index + 1}/{len(selected)}] {time.time() - started:.0f}s", flush=True)
    summary = {
        "script_version": SCRIPT_VERSION,
        "results_file": str(args.results), "results_sha256": sha256(args.results),
        "tasks": args.tasks, "models": args.models, "n_rows": len(selected),
        "pic_config": pic_config, "counts": counts,
        "noise_protocol_sha256": args.noise_protocol_sha256,
        "noise_protocol_root": args.noise_protocol_root,
        "baseline_refits": 0,
        "reconstruction_blas_pools": pools,
        "scoring_optimization": "IC locally optimizes expression constants; PIC trains its auxiliary reference/PINN. Neither reruns baseline search.",
        "wall_seconds": time.time() - started,
        "source_sha256": {name: sha256(ROOT / name) for name in SOURCE_FILES},
        "rows_sha256": sha256(rows_path),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
