"""Worker supervision and selection shared by development calibrations."""

import hashlib
import json
import math
import sys
from pathlib import Path

from kd.benchmark_store import read_json


def write(path, value):
    # Keep the runner import out of worker startup until needed.
    from run_benchmark import write_json

    write_json(path, value)


def digest(job, length=20):
    """Preserve the original trial directory names (16 hex digits for PDE)."""
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:length]


def run_worker(directory, script, job, device, *, slot=None, missing="Missing worker result"):
    """Run a single bounded probe or trial, preserving the supervisor's failure precedence."""
    from kd.benchmark_execution import supervise

    directory.mkdir(parents=True, exist_ok=True)
    job_path = directory / "job.json"
    write(job_path, job)
    command = [sys.executable, str(Path(script).resolve()), "--worker", str(job_path)]
    if slot is not None:
        from kd.benchmark_resources import worker_command

        command = worker_command(command, slot)
    outcome = supervise(
        command,
        cwd=directory,
        log_path=directory / "run.log",
        phase_path=directory / "phase.json",
        policy=job["policy"],
        device=device,
        model=job["model"],
    )
    output = directory / "worker_result.json"
    if outcome["resource_limit"]:
        result = {"status": "resource_limit"}
    elif outcome["timeout_phase"]:
        result = {"status": "timeout"}
    elif outcome["returncode"]:
        result = {"status": "error"}
    elif output.exists():
        result = read_json(output)
    else:
        result = {"status": "error", "error": missing}
    result["supervision"] = outcome
    return result


def run_trial(
    directory, script, job, device, fields, *, slot=None, missing="Missing worker result"
):
    """Lock and reuse sealed trials. Each caller supplies its own recorded fields."""
    from kd.benchmark_execution import case_lock

    terminal = directory / "result.json"
    with case_lock(directory):
        if terminal.exists():
            return read_json(terminal)
        if (directory / "worker.json").exists():
            raise RuntimeError(f"Interrupted worker requires explicit audit: {directory}")
        result = run_worker(directory, script, job, device, slot=slot, missing=missing)
        result.update(fields, trial_id=directory.name)
        write(terminal, result)
        print(f"{fields} {result['status']}", flush=True)
        return result


def rank_by_nrmse(rows, expected_per_candidate, metric):
    """SR and Green use the same loss but calculate NRMSE on different samples."""
    ranking = []
    for index in sorted({row["config_index"] for row in rows}):
        valid = [
            row
            for row in rows
            if row["config_index"] == index
            and row["status"] == "ok"
            and row.get(metric) is not None
            and math.isfinite(row[metric])
            and row.get("expression_complexity") is not None
        ]
        failures = expected_per_candidate - len(valid)
        loss = sum(
            math.log10(max(row[metric], 1e-12)) + 0.1 * row["expression_complexity"]
            for row in valid
        )
        ranking.append(
            dict(
                config_index=index,
                valid=len(valid),
                expected=expected_per_candidate,
                failures=failures,
                loss=(loss + 6 * failures) / expected_per_candidate,
            )
        )
    return sorted(ranking, key=lambda row: (row["failures"], row["loss"], row["config_index"]))
