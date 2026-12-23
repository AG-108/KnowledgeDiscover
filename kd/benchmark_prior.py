"""Optional, predeclared term interventions and original-variable export."""
from __future__ import annotations

import numpy as np

from kd.evaluation.expression import expression_sympy
from kd.evaluation.expression_fast import _parse

TEXT = "Domain knowledge (may be incomplete): the expression contains a term of the form <{}>."


def term_expression(term, names):
    import sympy as sp

    if not isinstance(term, str) or "=" in term:
        raise ValueError("A prior requires one explicit term")
    _parse(term, names)
    expression = expression_sympy(term, names)
    if expression is None or isinstance(expression, sp.Add) or not expression.free_symbols:
        raise ValueError(f"Not one nonconstant prior term: {term!r}")
    if expression.free_symbols - set(map(sp.Symbol, names)):
        raise ValueError("Unknown variable in prior term")
    return expression


def term_values(term, variables, *, require_finite=True):
    import sympy as sp

    expression = term_expression(term, tuple(variables))
    symbols = sorted(expression.free_symbols, key=str)
    function = sp.lambdify(symbols, expression, modules="numpy")
    with np.errstate(all="ignore"):
        column = np.asarray(function(*(variables[str(symbol)] for symbol in symbols)))
    if np.iscomplexobj(column) or (require_finite and not np.isfinite(column).all()):
        raise ValueError(f"Non-real or nonfinite prior column: {term}")
    return np.broadcast_to(column, np.shape(next(iter(variables.values())))).astype(float)


def configuration(case, target):
    spec = case.get("prior_intervention")
    if spec is None:
        return None
    conditions = {"none", "correct", "misleading", "anonymous_none"}
    row = spec["targets"][target]
    condition = spec["condition"]
    if condition not in conditions or (condition in {"correct", "misleading"}) != bool(row.get("term")):
        raise ValueError("Invalid prior intervention condition or target")
    return {**row, "condition": condition}


def extra_feature(term, names, X):
    column = term_values(term, dict(zip(names, np.asarray(X).T, strict=True)))
    return np.column_stack((X, column))


def back_substitute(expression, alias, term, names):
    import sympy as sp

    value = expression if isinstance(expression, sp.Basic) else expression_sympy(expression, (*names, alias))
    if value is None:
        raise ValueError("Unable to export PySR expression with its prior feature")
    return str(value.xreplace({sp.Symbol(alias): term_expression(term, names)}))


def adopted_term(expression, term, names):
    import sympy as sp

    parsed = expression_sympy(expression, names)
    if parsed is None:
        return None
    target = term_expression(term, names).as_coeff_Mul()[1]
    return int(any(candidate.as_coeff_Mul()[1] == target for candidate in sp.Add.make_args(sp.expand_mul(parsed))))


def thresholds(labels, base, terms, scale):
    if not np.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("prior_threshold_scale must be in (0, 1]")
    if not terms:
        return base
    return np.asarray([base * scale if name in terms else base for name in labels])
