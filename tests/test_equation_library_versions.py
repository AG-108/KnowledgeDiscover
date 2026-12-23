"""Versioned grammar contracts; analytic jets are not PDE solver evidence."""

import numpy as np
import pytest

from kd.model.kd_equation import SparseEquationModel, library


def analytic_namespace():
    rng = np.random.default_rng(88303)
    x, y = rng.uniform(-1, 1, (2, 400))
    # Exact derivatives of a smooth spatial field, avoiding derivative estimator error.
    return {"1": np.ones_like(x), "x": x, "y": y,
            "u": np.exp(x) + y**3, "u_x": np.exp(x), "u_xx": np.exp(x),
            "u_y": 3*y**2, "u_yy": 6*y, "u_t": np.zeros_like(x),
            "p": x+y, "p_x": np.ones_like(x)}


@pytest.mark.parametrize("implicit", [False, True])
def test_versioned_products_and_legacy_columns(implicit):
    ns = analytic_namespace()
    old, old_terms = library(ns, ["u", "p"], implicit=implicit)
    explicit_old, explicit_terms = library(ns, ["u", "p"], implicit=implicit,
                                           library_version="legacy-v1")
    np.testing.assert_array_equal(old, explicit_old)
    assert old_terms == explicit_terms
    new, terms = library(ns, ["u", "p"], implicit=implicit,
                         library_version="nonlinear-diffusion-v2")
    assert set(terms) - set(old_terms) == {"u*u_xx", "u*u_yy", "u_x**2", "u_y**2"}
    np.testing.assert_array_equal(new[:, [terms.index(t) for t in old_terms]], old)
    # Product rule: div(u grad(u)), checked against an independently written formula.
    actual = sum(new[:, terms.index(t)] for t in ("u*u_xx", "u*u_yy", "u_x**2", "u_y**2"))
    x, y = ns["x"], ns["y"]
    expected = (np.exp(x)+y**3)*(np.exp(x)+6*y) + np.exp(2*x) + 9*y**4
    np.testing.assert_allclose(actual, expected)
    assert not any("u_t" in t for t in terms if t != "u_t")


def test_coordinate_basis_multiplies_new_terms():
    ns = analytic_namespace()
    matrix, terms = library(ns, ["u"], coordinate_basis=["x"],
                            library_version="nonlinear-diffusion-v2")
    np.testing.assert_allclose(matrix[:, terms.index("u*u_xx*x")], ns["x"]*ns["u"]*ns["u_xx"])


@pytest.mark.parametrize("version", ["v2", "", None])
def test_unknown_version_rejected(version):
    with pytest.raises(ValueError, match="library version"):
        library(analytic_namespace(), ["u"], library_version=version)
    with pytest.raises(ValueError, match="library version"):
        SparseEquationModel(library_version=version)


def test_non_linear_diffusion_coefficients_on_independent_jets():
    # Independent jets deliberately remove spatial collinearity. This tests sparse
    # regression/grammar only, not realizability as a trajectory or PDE discovery.
    rng = np.random.default_rng(88304)
    ns = {k: rng.normal(size=600) for k in ("u", "u_x", "u_xx")}
    ns["1"] = np.ones(600)
    matrix, terms = library(ns, ["u"], library_version="nonlinear-diffusion-v2")
    rhs = 0.7*ns["u"]*ns["u_xx"] + 0.3*ns["u_x"]**2
    model = SparseEquationModel(threshold=0.01, library_version="nonlinear-diffusion-v2")
    model.fit(matrix, terms, rhs)
    assert set(model.diagnostics_["support"]) == {"u*u_xx", "u_x**2"}
    np.testing.assert_allclose([model.coefficients_[terms.index(t)] for t in
                               ("u*u_xx", "u_x**2")], [0.7, 0.3], atol=1e-12)
