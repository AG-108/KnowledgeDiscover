"""Reject undefined candidate regressions before entering the native SVD."""
import numpy as np
import pytest

from kd.model.discover.stridge import STRidge


@pytest.mark.parametrize('location', ['rhs','lhs'])
@pytest.mark.parametrize('value', [np.nan,np.inf,-np.inf])
def test_nonfinite_candidate_never_reaches_lapack(monkeypatch,location,value):
    solver = object.__new__(STRidge)
    solver.add_const = False
    rhs = np.ones((8,2))
    lhs = np.ones((8,1))
    (rhs if location=='rhs' else lhs)[3,0] = value
    def forbidden(*args,**kwargs):
        pytest.fail('Nonfinite input reached least squares')
    monkeypatch.setattr(np.linalg,'lstsq',forbidden)
    result = solver.coef_calculate(rhs,lhs)
    assert result[2] is True and result[4]=='nonfinite_str'


def test_finite_candidate_preserves_native_least_squares():
    solver = object.__new__(STRidge)
    solver.add_const = False
    rhs = np.random.default_rng(17).normal(size=(40,2))
    original = rhs.copy()
    lhs = rhs @ np.array([[-.7],[.13]])
    predicted,coefficients,invalid,_,_,design = solver.coef_calculate(rhs,lhs)
    assert invalid is False
    np.testing.assert_allclose(coefficients,[-.7,.13],atol=1e-12)
    np.testing.assert_allclose(predicted,lhs,atol=1e-12)
    np.testing.assert_array_equal(design,original)
    np.testing.assert_array_equal(rhs,original)
