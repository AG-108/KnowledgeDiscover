"""Rewrite-tolerant structural recovery for algebraic / ODE-RHS expressions.

Used by Beyond-Library Discovery, where an ablated grammar forces a correct
answer to be written differently (``cos(z - 1.5708)`` for ``sin(z)``,
``exp(0.5*log(x))`` for ``sqrt(x)``).  ``structural_recovery`` compares
syntactic additive support and cannot accept such rewrites, and
``approximate_equivalence`` demands 1e-6 numerical agreement, which fitted
coefficients never meet.

Definition (``rewrite-tolerant-recovery-v1``): the submitted expression is
recovered iff there are constants, each within ``rtol`` (+``atol``) of its
submitted value, for which the expression equals the ground truth on the fixed
probe set to relative residual <= ``equality_tol``.  Equivalently: the method's
structure contains an exact rewriting of the truth and its fitted constants
are already within the coefficient tolerance of that rewriting.  A spurious
additive term with a non-negligible coefficient fails (refitting must move it
to zero); a missing term fails (no constants reproduce the truth).

This is a sampled numerical criterion, not a symbolic proof.
"""

import numpy as np

VERSION = "rewrite-tolerant-recovery-v1"
RESCORE_VERSION = "rewrite-tolerant-recovery-v1.1"
PROBES = 384
SEED = 20261110


def _probe_values(names):
    # Same probe construction as expression-fast-v4 (kd/evaluation/expression_fast._numerical).
    rng = np.random.Generator(np.random.PCG64(SEED))
    scales = np.resize(np.array([.25, 1., 4.]), PROBES)
    values = {}
    for name in names:
        signs = rng.choice(np.array([-1., 1.]), PROBES)
        signs[:PROBES // 3] = 1.
        values[name] = rng.uniform(.05, 2., PROBES) * scales * signs
    return values


def _real(function, arguments, theta):
    with np.errstate(all="ignore"):
        value = np.asarray(function(*arguments, *theta))
        if np.iscomplexobj(value):
            value = np.where(value.imag == 0, value.real, np.nan)
    return np.broadcast_to(np.asarray(value, dtype=float), (PROBES,))


def _exclude_by_interval(template, variables, arguments, symbols, submitted, radii,
                         mask, target, scale, equality_tol):
    """A single probe can rule out the entire admissible parameter box.

    Used only when squaring the initial residual overflows. Enclose the
    canonical real expression by outward-rounded intervals. Unsupported
    operations and inconclusive bounds cannot establish a mismatch.
    """
    import math
    from mpmath import iv
    import sympy as sp

    bounds = {s: iv.mpf(float(v)) + iv.mpf([-1, 1]) * float(d)
              for s, v, d in zip(symbols, submitted, radii)}

    def enclose(node):
        if node in bounds:
            return bounds[node]
        if isinstance(node, sp.Rational):
            return iv.mpf(int(node.p)) / int(node.q)
        if node.is_Add:
            return sum(map(enclose, node.args))
        if node.is_Mul:
            return math.prod(map(enclose, node.args))
        if node.is_Pow and node.exp.is_Integer:
            return enclose(node.base) ** int(node.exp)
        if node.func is sp.exp:
            return iv.exp(enclose(node.args[0]))
        if node.func in (sp.sin, sp.cos):
            return iv.mpf([-1, 1])
        raise ValueError("Unsupported interval operation")

    denominator = iv.mpf(float(scale)) * iv.sqrt(int(mask.sum()))
    for i in np.flatnonzero(mask):
        bounds.update({v: iv.mpf(float(x[i])) for v, x in zip(variables, arguments)})
        try:
            bound = abs(enclose(template) - float(target[i])) / denominator
        except (ArithmeticError, ValueError, TypeError):
            return None
        if bound > equality_tol:
            lower = float(np.nextafter(float(bound.a), -np.inf))
            if lower > equality_tol:
                return {"rewrite_recovery": 0, "rewrite_recovery_status": "excluded_by_interval",
                        "rewrite_recovery_probe_index": int(i),
                        "rewrite_recovery_relative_residual_lower_bound": lower}
    return None


def rewrite_tolerant_recovery(expression, ground_truth, variable_names, *, rtol=0.05, atol=1e-8,
                              equality_tol=1e-6, minimum_common=64, version=VERSION):
    import sympy as sp
    from scipy.optimize import least_squares

    from kd.evaluation.expression import expression_sympy
    from kd.evaluation.information_criteria import parameterize_constants

    if version not in (VERSION, RESCORE_VERSION):
        raise ValueError(f"Unknown rewrite version: {version}")
    revised = version == RESCORE_VERSION
    result = {"rewrite_recovery": None, "rewrite_recovery_version": version,
              "rewrite_recovery_rtol": rtol}
    try:
        found = expression_sympy(expression, variable_names, elementwise_extrema=revised)
        truth = expression_sympy(ground_truth, variable_names, elementwise_extrema=revised)
        if found is None or truth is None:
            return {**result, "rewrite_recovery_status": "unparsed"}
        template, symbols, submitted = parameterize_constants(found)
        names = [str(s) for s in sorted((template.free_symbols | truth.free_symbols) - set(symbols), key=str)]
        unknown = [n for n in names if n not in set(variable_names)]
        if unknown:
            return {**result, "rewrite_recovery_status": "unknown_symbols"}
        values = _probe_values(variable_names)
        arguments = [values[n] for n in names]
        variables = [sp.Symbol(n) for n in names]
        f = sp.lambdify(variables + symbols, template, "numpy")
        g = sp.lambdify(variables, truth, "numpy")
        target = _real(g, arguments, [])
        start = _real(f, arguments, submitted)
        mask = np.isfinite(target) & np.isfinite(start)
        if revised:
            result.update(rewrite_recovery_common_probes=int(mask.sum()),
                          rewrite_recovery_free_constants=len(submitted))
        if int(mask.sum()) < minimum_common:
            return {**result, "rewrite_recovery_status": "insufficient_common_domain"}
        scale = max(float(np.sqrt(np.mean(target[mask] ** 2))), 1e-12)

        def residual(theta):
            r = (_real(f, arguments, theta)[mask] - target[mask]) / scale
            return np.where(np.isfinite(r), r, 1e6)

        theta = np.asarray(submitted, dtype=float)
        if revised:
            if not np.isfinite(scale):
                return {**result, "rewrite_recovery_status": "nonfinite_target_scale"}
            with np.errstate(over="ignore", invalid="ignore"):
                rss = np.sum(((start[mask] - target[mask]) / scale) ** 2)
            if not np.isfinite(rss):
                exclusion = _exclude_by_interval(
                    template, variables, arguments, symbols, theta, rtol * np.abs(theta) + atol,
                    mask, target, scale, equality_tol)
                return {**result, **(exclusion or {"rewrite_recovery_status": "residual_overflow"})}
        if len(theta):
            fit = least_squares(residual, theta, method="trf", x_scale="jac",
                                xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=200 * (len(theta) + 1))
            theta = fit.x
        rel = float(np.sqrt(np.mean(residual(theta) ** 2)))
        within = bool(np.all(np.abs(theta - submitted) <= rtol * np.abs(submitted) + atol)) if len(theta) else True
        recovered = int(rel <= equality_tol and within)
        return {**result, "rewrite_recovery": recovered, "rewrite_recovery_status": "evaluated_sampled",
                "rewrite_recovery_relative_residual": rel,
                "rewrite_recovery_constants_within_tolerance": within,
                "rewrite_recovery_free_constants": len(submitted)}
    except Exception as exc:  # auxiliary metric
        return {**result, "rewrite_recovery_status": "evaluator_error",
                "rewrite_recovery_error": f"{type(exc).__name__}: {exc}"}
