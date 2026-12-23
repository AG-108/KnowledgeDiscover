"""Automatic training AIC/BIC (training-gaussian-ic-v1) and the PIC monomial grammar."""

import math

import numpy as np
import pytest
import sympy as sp

import run_benchmark as benchmark
from kd.evaluation.expression import expression_sympy
from kd.evaluation.information_criteria import expression_training_ic, parameterize_constants


def _count(text, names):
    return len(parameterize_constants(expression_sympy(text, names))[1])


def test_parameter_count_uses_canonical_constants_not_tokens():
    # gplearn constant sub-trees fold; x/x is structural 1.
    assert _count("mul(sub(div(mul(X0, sub(sub(sin(-0.011), X0), X0)), exp(exp(-0.011))), "
                  "div(X0, X0)), X0)", ["x"]) == 2
    # Identical additive terms are merged into one identifiable coefficient.
    assert _count("(-3.9)*x1+(-3.9)*x1+(0.5)*x2", ["x1", "x2"]) == 2
    # Integers, small rationals and integer float exponents are structural.
    assert _count("x**2.0 + sqrt(x) + x/2 - 3*x", ["x"]) == 0
    # Large rationals produced by rationalized constants are fitted parameters.
    assert _count("-38188317372827*x*(x*sin(x) + 1)/40000000000000", ["x"]) == 1
    assert _count("u_t = 0.1*u_xx - 1.0*u*u_x", ["u", "u_x", "u_xx"]) == 2


def test_training_ic_refits_constants_and_keeps_submitted_score():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 200)
    y = 1.5 * np.sin(2 * x) + 0.01 * rng.normal(size=200)
    result = expression_training_ic(expression_sympy("1.4*sin(2.1*x)", ["x"]), {"x": x}, y)
    assert result["information_criterion_status"] == "ok"
    assert result["information_criterion_structural_k"] == 2
    assert result["information_criterion_k"] == 3  # plus Gaussian variance
    assert result["training_rss"] < result["training_rss_submitted"]
    assert result["aic"] < result["aic_submitted"]
    n, k = 200, 3
    expected = n * math.log(result["training_rss"] / n) + n * (math.log(2 * math.pi) + 1) + 2 * k
    assert result["aic"] == pytest.approx(expected)
    assert result["bic"] - result["aic"] == pytest.approx(k * math.log(n) - 2 * k)
    assert result["aicc"] == pytest.approx(result["aic"] + 2 * k * (k + 1) / (n - k - 1))
    assert np.allclose(result["information_criterion_constants_refit"], [1.5, 2.0], atol=0.01)


@pytest.mark.parametrize("text,namespace,status", [
    ("a*x", {"x": np.arange(5.0)}, "abstained_unknown_symbols"),
    ("1/(x-2)", {"x": np.arange(5.0)}, "nonfinite_training_prediction"),
    ("2*x", {"x": np.arange(5.0)}, "degenerate_zero_training_residual"),
    # gplearn/PhySO exports may be complex under plain SymPy semantics: the real
    # part must never be silently scored.
    ("x/(sqrt(-0.023) - 0.9)", {"x": np.arange(5.0)}, "nonfinite_training_prediction"),
])
def test_training_ic_reports_candidate_defects(text, namespace, status):
    parsed = sp.sympify(text)
    assert expression_training_ic(parsed, namespace, 2 * np.arange(5.0))[
        "information_criterion_status"] == status


def _problem():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (60, 2))
    y = 0.7 * X[:, 0] - 0.2 * X[:, 1] ** 2 + 0.01 * rng.normal(size=60)
    return {"X_train": X, "y_train": y, "variable_names": ["x1", "x2"]}


def test_pipeline_training_ic_is_default_on_and_disable_or_legacy_is_respected():
    problem = _problem()
    compute = lambda: benchmark.regression_training_information_criteria(  # noqa: E731
        "0.7*x1 - 0.2*x2**2", problem)
    row = benchmark._apply_training_information_criteria(
        {"status": "ok", "expression": "0.7*x1"}, None, compute)
    assert row["information_criterion_status"] == "ok"
    assert row["information_criterion_target"] == "shared_training_response"
    assert row["information_criterion_n"] == 60
    disabled = benchmark._apply_training_information_criteria(
        {"status": "ok", "expression": "x1"}, {"enabled": False}, compute)
    assert disabled["information_criterion_status"] == "disabled" and "aic" not in disabled
    failed = benchmark._apply_training_information_criteria(
        {"status": "error", "expression": "x1"}, None, compute)
    assert "information_criterion_status" not in failed
    legacy = {"n_free_parameters": 2, "likelihood_model": "gaussian_mle_variance"}
    untouched = benchmark._apply_training_information_criteria(
        {"status": "ok", "expression": "x1"}, legacy, compute)
    assert "information_criterion_status" not in untouched


def test_dso_positional_names_are_resolved_for_ode_variables():
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, (40, 2))
    problem = {"X_train": X, "y_train": 0.9 * X[:, 1], "variable_names": ["x", "v"]}
    result = benchmark.regression_training_information_criteria("0.9*x2 + 1e-3", problem)
    assert result["information_criterion_status"] == "ok"
    assert result["information_criterion_structural_k"] == 2


class _Grid:
    legacy = True
    n_response = 1
    spatial_vars = ["x"]

    def __init__(self, x, t, usol):
        self.coords_spatial = {"x": x}
        self.t, self.usol = t, usol


def test_pde_training_ic_prefers_true_heat_structure_on_shared_fd_target():
    x = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    t = np.linspace(0, 1, 60)
    usol = np.exp(-0.1 * t)[None, :] * np.sin(x)[:, None]  # u_t = 0.1*u_xx
    grid = _Grid(x, t, usol)
    true = benchmark.pde_training_information_criteria("u_t = 0.1*u_xx", grid)
    wrong = benchmark.pde_training_information_criteria("u_t = 0.3*u_x", grid)
    assert true["information_criterion_status"] == "ok"
    assert true["information_criterion_n"] == usol.size
    assert true["information_criterion_target"] == "finite_difference_u_t_training_frames"
    assert true["information_criterion_structural_k"] == 1
    assert true["aic"] < wrong["aic"] and true["bic"] < wrong["bic"]


def test_sga_native_score_no_longer_masquerades_as_aic():
    source = open(benchmark.__file__, encoding="utf-8").read()
    assert '"aic": float(model.best_score_)' not in source
    assert '"sga_native_aic": float(model.best_score_)' in source


def test_pic_candidate_accepts_monomials_and_keeps_legacy_names():
    terms, coefficients = benchmark.pde_pic_candidate("u_t = 0.1*u_xx - u*u_x + 0.02*u_x**2")
    assert terms == ("u_xx", "u*u_x", "u_x^2")
    assert coefficients == pytest.approx((0.1, -1.0, 0.02))
    terms, _ = benchmark.pde_pic_candidate("u_t = -0.8*u*u_x*x**2 + 0.3*u**2*u_x - u**3")
    assert terms == ("u^3", "u*u_x*x^2", "u^2*u_x")
    for bad in ("u_t = 1/u", "u_t = sin(u)", "u_t = nan*u", "u_t = u**3/x**3"):
        with pytest.raises(ValueError):
            benchmark.pde_pic_candidate(bad)


def test_pic_library_builds_monomials_with_coordinate():
    torch = pytest.importorskip("torch")
    from kd.metrics import parse_monomial_term
    from kd.metrics.pic_torch import _library

    u = torch.tensor([[2.0], [3.0]])
    ux = torch.tensor([[5.0], [7.0]])
    x = torch.tensor([[1.0], [10.0]])
    lib = _library(("1", "u^2*u_x", "u_x*x"), u, ux, ux, ux, x)
    assert lib.tolist() == [[1.0, 20.0, 5.0], [1.0, 63.0, 70.0]]
    assert parse_monomial_term("u^2*u_x") == {"u": 2, "u_x": 1}
    with pytest.raises(ValueError):
        parse_monomial_term("u_x*u")  # non-canonical order
