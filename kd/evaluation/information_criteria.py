"""Information criteria with explicit statistical provenance.

``information_criteria`` is the generic calculator.  ``expression_training_ic``
applies it to a discovered closed-form expression under one declared,
method-independent convention (protocol ``TRAINING_IC_PROTOCOL``):

* likelihood: i.i.d. Gaussian residuals with the variance profiled out
  (``gaussian_mle_variance``), evaluated on the benchmark's shared *training*
  target (never held-out data);
* free parameters: every numeric constant node of the canonical SymPy form that
  is not structural (``PARAMETER_COUNT_RULE``), plus one variance parameter;
* estimation: constants are locally re-optimized by least squares, starting
  from the submitted values, so the reported likelihood is a (local) maximum
  conditional on the discovered structure.  The as-submitted score is kept.

Adaptive structure search is not penalized; criteria are comparable only
between rows sharing the same observations, target and residual domain.
"""

import math


def information_criteria(*, n_observations, n_free_parameters, log_likelihood=None,
                         residual_sum_squares=None, likelihood_model=None):
    """Return AIC/BIC only when parameter and likelihood provenance is declared.

    ``likelihood_model='gaussian_mle_variance'`` permits the usual RSS-based
    maximized Gaussian likelihood (up to its data-independent constant).  It is
    deliberately opt-in; expression token counts are never parameter counts.
    """
    if isinstance(n_observations, bool) or not isinstance(n_observations, int) or n_observations <= 0:
        raise ValueError("n_observations must be a positive integer")
    if isinstance(n_free_parameters, bool) or not isinstance(n_free_parameters, int) or n_free_parameters < 0:
        raise ValueError("n_free_parameters must be a non-negative integer")
    if log_likelihood is None:
        if likelihood_model != "gaussian_mle_variance" or residual_sum_squares is None:
            raise ValueError("declare log_likelihood or an explicit supported likelihood_model")
        rss = float(residual_sum_squares)
        if not math.isfinite(rss) or rss <= 0:
            raise ValueError("residual_sum_squares must be finite and positive")
        log_likelihood = -0.5 * n_observations * (
            math.log(2 * math.pi) + 1 + math.log(rss / n_observations)
        )
    log_likelihood = float(log_likelihood)
    if not math.isfinite(log_likelihood):
        raise ValueError("log_likelihood must be finite")
    variance_parameters = 1 if likelihood_model == "gaussian_mle_variance" else 0
    k = n_free_parameters + variance_parameters
    return {
        "aic": 2 * k - 2 * log_likelihood,
        "bic": math.log(n_observations) * k - 2 * log_likelihood,
        "information_criterion_n": n_observations,
        "information_criterion_k": k,
        "information_criterion_structural_k": n_free_parameters,
        "information_criterion_variance_parameters": variance_parameters,
        "likelihood_model": likelihood_model or "externally_supplied_log_likelihood",
    }


TRAINING_IC_PROTOCOL = "training-gaussian-ic-v1"
PARAMETER_COUNT_RULE = "numeric-constant-nodes-v1"
# Rationals with a denominator up to this bound (1/2, 2/3, ...) and all
# integers are treated as structural, e.g. exponents, ``-x`` or ``x/2``.
STRUCTURAL_RATIONAL_MAX_DENOMINATOR = 12


def _is_free_number(node, *, exponent):
    import sympy as sp

    if not isinstance(node, sp.Number) or node in (sp.nan, sp.oo, -sp.oo, sp.zoo):
        return False
    if isinstance(node, sp.Integer):
        return False
    if isinstance(node, sp.Rational):
        return node.q > STRUCTURAL_RATIONAL_MAX_DENOMINATOR
    # Floats: an integer-valued float used as an exponent (x**2.0) is structural.
    return not (exponent and float(node).is_integer())


def parameterize_constants(expr):
    """Replace each free numeric node by its own symbol (positional, not by value).

    Returns ``(template, symbols, values)``.  SymPy's automatic evaluation has
    already folded constant sub-trees (``sin(-0.011)``, ``x/x``) and merged
    identical additive terms, so this counts the constants of the canonical
    form rather than raw syntax tokens.
    """
    import sympy as sp

    symbols, values = [], []

    def visit(node, exponent=False):
        if _is_free_number(node, exponent=exponent):
            symbol = sp.Dummy(f"theta{len(symbols)}")
            symbols.append(symbol)
            values.append(float(node))
            return symbol
        if not node.args or isinstance(node, sp.Number):
            return node
        if isinstance(node, sp.Pow):
            base, power = node.args
            return sp.Pow(visit(base), visit(power, exponent=True), evaluate=False)
        return node.func(*(visit(arg) for arg in node.args), evaluate=False)

    template = visit(sp.sympify(expr))
    return template, symbols, values


def _residuals(function, theta, arguments, target):
    """Real residuals; complex-valued predictions become NaN, never their real part."""
    import numpy as np

    with np.errstate(all="ignore"):
        prediction = np.asarray(function(*arguments, *theta))
        if np.iscomplexobj(prediction):
            prediction = np.where(prediction.imag == 0, prediction.real, np.nan)
    prediction = np.broadcast_to(np.asarray(prediction, dtype=float), target.shape)
    return prediction - target


def expression_training_ic(expr, namespace, target, *, refit=True, max_nfev_per_parameter=100):
    """Gaussian AIC/BIC/AICc of a SymPy expression on training observations.

    ``namespace`` maps every free symbol name of ``expr`` to an array that
    broadcasts to ``target``.  Never raises on candidate defects: they become
    an explicit ``information_criterion_status``.
    """
    import numpy as np
    import sympy as sp

    result = {"information_criterion_protocol": TRAINING_IC_PROTOCOL,
              "information_criterion_parameter_rule": PARAMETER_COUNT_RULE,
              "information_criterion_data_role": "training"}
    target = np.asarray(target, dtype=float).reshape(-1)
    if target.size < 2 or not np.all(np.isfinite(target)):
        return {**result, "information_criterion_status": "abstained_invalid_training_target"}
    try:
        template, symbols, values = parameterize_constants(expr)
        free = sorted(template.free_symbols - set(symbols), key=str)
        missing = [str(s) for s in free if str(s) not in namespace]
        if missing:
            return {**result, "information_criterion_status": "abstained_unknown_symbols",
                    "information_criterion_error": ",".join(missing)}
        function = sp.lambdify(free + symbols, template, modules="numpy")
        arguments = [np.asarray(namespace[str(s)], dtype=float).reshape(-1)
                     if np.ndim(namespace[str(s)]) else namespace[str(s)] for s in free]
        submitted = _residuals(function, values, arguments, target)
    except Exception as exc:  # parse/lambdify/evaluation defects of the candidate
        return {**result, "information_criterion_status": "abstained_evaluation_error",
                "information_criterion_error": f"{type(exc).__name__}: {exc}"}
    if not np.all(np.isfinite(submitted)):
        return {**result, "information_criterion_status": "nonfinite_training_prediction"}
    k_structural = len(symbols)
    n = int(target.size)
    rss_submitted = float(submitted @ submitted)
    rss, refit_status, theta = rss_submitted, "no_free_parameters", list(values)
    if refit and k_structural:
        from scipy.optimize import least_squares

        def objective(parameters):
            residual = _residuals(function, parameters, arguments, target)
            return np.where(np.isfinite(residual), residual, 1e150)

        try:
            fitted = least_squares(objective, np.asarray(values, dtype=float), method="trf",
                                   x_scale="jac", max_nfev=max_nfev_per_parameter * (k_structural + 1))
            candidate = _residuals(function, fitted.x, arguments, target)
            rss_candidate = float(candidate @ candidate) if np.all(np.isfinite(candidate)) else math.inf
            if rss_candidate < rss_submitted:
                rss, theta = rss_candidate, fitted.x.tolist()
                refit_status = "improved_converged" if fitted.success else "improved_budget_exhausted"
            else:
                refit_status = "submitted_is_local_optimum"
        except Exception as exc:
            refit_status = f"refit_failed: {type(exc).__name__}"
    result.update(
        information_criterion_n=n,
        information_criterion_structural_k=k_structural,
        information_criterion_refit_status=refit_status,
        training_rss_submitted=rss_submitted,
        training_rss=rss,
        information_criterion_constants_submitted=list(values),
        information_criterion_constants_refit=theta,
    )
    for label, value in (("", rss), ("_submitted", rss_submitted)):
        if value <= 0 or not math.isfinite(value):
            return {**result, "information_criterion_status": "degenerate_zero_training_residual"}
        scores = information_criteria(n_observations=n, n_free_parameters=k_structural,
                                      residual_sum_squares=value,
                                      likelihood_model="gaussian_mle_variance")
        k = scores["information_criterion_k"]
        aicc = scores["aic"] + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else None
        result.update({f"aic{label}": scores["aic"], f"bic{label}": scores["bic"],
                       f"aicc{label}": aicc})
        if not label:
            result.update(information_criterion_k=k,
                          information_criterion_variance_parameters=1,
                          likelihood_model="gaussian_mle_variance")
    result["information_criterion_status"] = "ok"
    return result
