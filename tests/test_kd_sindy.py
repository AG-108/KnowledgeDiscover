"""Numerical checks for the internal and PySINDy sparse regressors."""

import numpy as np

from kd.model.kd_sindy import PySINDyModel, SINDyModel


def polynomial_problem():
    X = np.linspace(-2, 2, 201)[:, None]
    y = 1.5 - 2.0 * X[:, 0] + 0.75 * X[:, 0] ** 2
    return X, y


def test_internal_sindy_recovers_polynomial():
    X, y = polynomial_problem()
    model = SINDyModel(threshold=1e-8, alpha=1e-12).fit(X, y, variable_names=["x"])
    np.testing.assert_allclose(model.predict(X), y, atol=1e-8)
    assert "x**2" in model.best_expression_


def test_pysindy_sr3_fits_polynomial():
    X, y = polynomial_problem()
    model = PySINDyModel(reg_weight_lam=1e-8, tolerance=1e-8, max_iter=100).fit(
        X, y, variable_names=["x"]
    )
    np.testing.assert_allclose(model.predict(X), y, atol=1e-5)
    assert "x**2" in model.best_expression_


def test_sindy_division_library_recovers_state_ratio():
    rng = np.random.default_rng(42)
    x = rng.uniform(-1.0, 1.0, 400)
    z = rng.uniform(1.0, 3.0, 400)
    X = np.column_stack([x, z])
    y = 0.4 + 1.7 * x / z - 0.8 / z
    model = SINDyModel(
        polynomial_degree=1,
        threshold=1e-7,
        alpha=1e-12,
        feature_library="poly_trig_division",
        normalize_columns=True,
        debias=True,
    ).fit(X, y, variable_names=["x", "z"])
    np.testing.assert_allclose(model.predict(X), y, atol=1e-6)
    assert "x/z" in model.feature_names_
    assert "1/z" in model.feature_names_


def test_sindy_scaled_shifted_rational_library_uses_training_scale():
    X = np.linspace(1.0, 3.0, 200)[:, None]
    y = -2.0 + 1.4 * X[:, 0] / (X[:, 0] + 1.0)
    model = SINDyModel(
        polynomial_degree=1,
        threshold=1e-7,
        alpha=1e-12,
        feature_library="poly_trig_rational",
        rational_shift_scales=(0.5,),
        normalize_columns=True,
        debias=True,
    ).fit(X, y, variable_names=["s"])
    np.testing.assert_allclose(model.predict(X), y, atol=1e-6)
    assert "s/(s+1)" in model.feature_names_
    assert model.rational_shifts_ == [(1.0,)]


def test_sindy_rational_library_excludes_training_poles_without_dropping_rows():
    X = np.linspace(-2.0, 0.0, 101)[:, None]
    y = 2.0 * X[:, 0]
    model = SINDyModel(
        polynomial_degree=1,
        feature_library="poly_trig_rational",
        rational_shift_scales=(1.0,),
        alpha=1e-12,
        threshold=1e-8,
    ).fit(X, y, variable_names=["x"])
    assert "1/(x+1)" in model.excluded_features_
    assert "x/(x+1)" in model.excluded_features_
    assert model.n_library_rows_ == len(X)
    assert len(model.predict(X)) == len(X)
    assert np.isfinite(model.predict(X)).all()
