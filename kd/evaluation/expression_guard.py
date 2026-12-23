"""Proposed opt-in symbolic guard; no existing benchmark caller enables it.

The legacy expression metric remains unchanged. This new wrapper computes its
structural/coefficient fields first, then isolates strict algebraic equality.
The experiment protocol must explicitly approve and identify this variant.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .expression import expression_metrics, SR_COEFFICIENT_METRIC_VERSION

PROTOCOL = "regression-symbolic-guard-v3"


def _worker_command():
    return [sys.executable, "-B", str(Path(__file__).with_name("_expression_algebraic_worker.py"))]


def expression_metrics_guarded(expression, ground_truth=None, variable_names=(), *,
                               algebraic_timeout=30.,
                               coefficient_metric_version=SR_COEFFICIENT_METRIC_VERSION):
    """Return legacy metrics plus explicit unknowns if the algebraic worker fails.

    ``algebraic_timeout`` includes child startup. The caller's overall scoring
    deadline and process-tree resource monitor must still cover this call.
    This function does not fit, predict, change a numerical tolerance, or modify
    any saved result. Structural evaluation remains under the caller's deadline.
    """
    if (isinstance(algebraic_timeout, bool) or not isinstance(algebraic_timeout, (int,float))
            or not math.isfinite(algebraic_timeout) or algebraic_timeout <= 0):
        raise ValueError("algebraic_timeout must be finite and positive")
    metrics = expression_metrics(expression, ground_truth, variable_names,
                                 evaluate_algebraic=False,
                                 coefficient_metric_version=coefficient_metric_version)
    metrics.update(algebraic_evaluator_protocol=PROTOCOL,
                   algebraic_evaluator_timeout_seconds=float(algebraic_timeout),
                   algebraic_evaluator_status="not_applicable",
                   algebraic_evaluator_seconds=0., algebraic_evaluator_returncode=None,
                   symbolic_evaluation_status="not_applicable")
    if ground_truth in (None, ""):
        return metrics
    payload = json.dumps({"expression": None if expression is None else str(expression),
                          "ground_truth": str(ground_truth),
                          "variable_names": list(variable_names)}, allow_nan=False)
    start = time.monotonic()
    try:
        proc = subprocess.run(_worker_command(), input=payload, text=True,
                              encoding="utf-8", errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=algebraic_timeout, check=False)
    except subprocess.TimeoutExpired:
        # subprocess.run kills and reaps only the child it just created.
        metrics.update(algebraic_evaluator_status="timeout", symbolic_evaluation_status="partial")
    except OSError as exc:
        metrics.update(algebraic_evaluator_status="worker_start_error",
                       algebraic_evaluator_error=str(exc), symbolic_evaluation_status="partial")
    else:
        metrics["algebraic_evaluator_returncode"] = proc.returncode
        if proc.returncode != 0:
            metrics.update(algebraic_evaluator_status="worker_error",
                           algebraic_evaluator_error=proc.stderr[-1000:],
                           symbolic_evaluation_status="partial")
        else:
            try:
                result = json.loads(proc.stdout)
                value, status = result["algebraic_exact_recovery"], result["status"]
                if not (value is None or type(value) is int and value in (0,1)):
                    raise ValueError("Malformed algebraic recovery value")
                if status not in {"evaluated", "unparsed", "evaluator_error"}:
                    raise ValueError("Malformed algebraic evaluator status")
                if status == "evaluated" and value is None:
                    raise ValueError("Evaluated algebraic equality requires a known score")
                if status != "evaluated" and value is not None:
                    raise ValueError("Unknown algebraic evaluation must not have a score")
            except (ValueError, TypeError, KeyError) as exc:
                metrics.update(algebraic_evaluator_status="invalid_worker_result",
                               algebraic_evaluator_error=str(exc), symbolic_evaluation_status="partial")
            else:
                metrics.update(algebraic_exact_recovery=value,
                               algebraic_evaluator_status=status,
                               symbolic_evaluation_status="complete" if status == "evaluated" else "partial")
                if result.get("error"):
                    metrics["algebraic_evaluator_error"] = result["error"]
    metrics["algebraic_evaluator_seconds"] = time.monotonic()-start
    return metrics
