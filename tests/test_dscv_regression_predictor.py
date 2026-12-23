"""Fixed-coefficient contracts with independent analytic and native-training oracles."""
from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp

from kd.model.discover.const import Dummy, ScipyMinimize
from kd.model.discover.functions import function_map
from kd.model.discover.library import Token, PlaceholderConstant
from kd.model.discover.regression_predictor import FrozenRegressionPredictor


def variable(index, state=False):
    return Token(None, f'u{index+1}' if state else f'x{index+1}', 0, 1,
                 **({'state_var': index} if state else {'input_var': index}))


def program(terms, coefficients, *, intercept=False, normalized=False, protected=False):
    def forbidden(*args, **kwargs):
        pytest.fail('Prediction reentered coefficient fitting/term mutation')
    return SimpleNamespace(task=SimpleNamespace(task_type='symbolic_regression',
        normalize_y=normalized, y_mean=7., y_std=3., protected=protected),
        const_optimizer=Dummy(), cached_terms=None, w=list(coefficients), execute=forbidden,
        STRidge=SimpleNamespace(terms_token=terms, add_const=intercept, evaluate_terms=forbidden))


def test_feature_mapping_precision_normalization_and_snapshot_independence():
    constant=PlaceholderConstant(0.123456789012345)
    p=program([[function_map['mul'],constant,variable(1)], [variable(0, state=True)]],
              [1.23456789012345,-.76543210987654, .32109876543210],intercept=True,normalized=True)
    predictor=FrozenRegressionPredictor(p,['position','velocity'])
    X=np.array([[2.,4.],[-3.,6.],[7.,-1.]])
    expected=(1.23456789012345*.123456789012345*X[:,1]-.76543210987654*X[:,0]+.32109876543210)*3+7
    p.w[:]=[99,99,99];constant.value[:]=99;p.task.y_mean=99;p.STRidge.terms_token.clear()
    np.testing.assert_allclose(predictor.predict(X),expected,rtol=1e-14,atol=1e-14)
    expression=sp.sympify(predictor.expression)
    predicted=sp.lambdify(sp.symbols('position velocity'),expression,'numpy')(*X.T)
    np.testing.assert_allclose(predicted,expected,rtol=1e-14,atol=1e-14)
    assert predictor.provenance()['prediction_uses_test_labels'] is False


def test_native_dropped_intercept_and_constant_terms():
    p=program([[variable(0)]],[2.],intercept=True)
    predictor=FrozenRegressionPredictor(p,['state'])
    np.testing.assert_allclose(predictor.predict([[2.],[-1.]]),[4.,-2.])
    assert predictor.provenance()['configured_intercept'] and not predictor.add_const
    constant=FrozenRegressionPredictor(program([[PlaceholderConstant(2.3456789)]],[1.3]),['state'])
    np.testing.assert_allclose(constant.predict([[2.],[-1.],[8.]]),1.3*2.3456789)


def test_protected_numeric_semantics_are_not_exported_as_strict_division():
    p=program([[function_map['protected_div'],variable(0),variable(1)]],[2.],protected=True)
    predictor=FrozenRegressionPredictor(p,['a','b'])
    np.testing.assert_allclose(predictor.predict([[3.,0.],[6.,2.]]),[2.,6.])
    assert predictor.expression is None and 'Protected' in predictor.expression_error


def test_nonfinite_points_remain_in_shared_scoring_denominator():
    import run_benchmark as runner
    predictor=FrozenRegressionPredictor(program([[function_map['div'],variable(0),variable(1)]],[1.]),['a','b'])
    result=runner._score_regression({'expression':predictor.expression},[1.,1.],
        lambda:predictor.predict([[1.,0.],[2.,2.]]))
    assert result['status']=='error' and result['prediction_finite_coverage']==.5
    assert result.get('test_mse') is None


def test_invalid_coefficients_inputs_and_unqualified_optimizer_rejected():
    for coefficients in ([1.,2.],[np.nan]):
        with pytest.raises(ValueError):FrozenRegressionPredictor(program([[variable(0)]],coefficients),['x'])
    p=program([[variable(0)]],[1.]);p.const_optimizer=ScipyMinimize()
    with pytest.raises(ValueError,match='STRidge'):FrozenRegressionPredictor(p,['x'])
    predictor=FrozenRegressionPredictor(program([[variable(0)]],[1.]),['x'])
    for X in ([1.,2.],[[1.,2.]],[[np.nan]]):
        with pytest.raises(ValueError):predictor.predict(X)


def test_real_native_stridge_training_prediction_is_preserved():
    from kd.data import RegularData
    from kd.model.kd_dscv import KD_DSCV, Program
    from kd.model.discover.program import from_str_tokens
    rng=np.random.default_rng(913)
    X=rng.normal(size=(40,2));coefficients=np.array([1.234567891,-.765432198])
    y=X@coefficients
    model=KD_DSCV(n_iterations=1,n_samples_per_batch=4,binary_operators=['add','mul'],unary_operators=[])
    model.data_class=RegularData('analytic_development')
    model.data_class.load_regression_data(X=X,y=y,variable_names=['state_a','state_b'],n_input_dim=2)
    model.dataset='analytic_development'
    model.config_task.update(task_type='symbolic_regression',dataset=model.dataset,spatial_error=False)
    model.setup()
    Program.task.x=[X[:,i:i+1] for i in range(2)]
    selected=from_str_tokens('add,x1,x2',skip_cache=True)
    assert np.isfinite(selected.r_ridge) and not selected.invalid
    predictor=FrozenRegressionPredictor(selected,['state_a','state_b'])
    np.testing.assert_allclose(predictor.predict(X),np.asarray(selected.y_hat_rhs).reshape(-1),atol=1e-12)
    heldout=rng.normal(size=(17,2))
    np.testing.assert_allclose(predictor.predict(heldout),heldout@coefficients,atol=1e-12)


def test_sr_allows_input_terms_but_pde_and_depth_constraints_remain():
    from kd.model.discover.stridge import Regulations
    terms=[[variable(1)]]
    assert 'violate physical constraint' in Regulations().check_single_term(terms,[0])[1]
    regression=Regulations(require_state_variable=False,max_depth=3)
    assert regression.check_single_term(terms,[0])==([],[])
    assert 'depth_limit' in regression.check_single_term(terms,[4])[1]


def test_runner_bridge_scores_fixed_model_and_never_uses_heldout_labels_for_fit(monkeypatch):
    import run_benchmark as runner
    from kd.model.kd_dscv import Program
    p=program([[variable(0)],[variable(1)]],[1.23456789,-.33333333])
    monkeypatch.setattr(Program,'task',p.task)
    model=SimpleNamespace(config_task={},out_path=None,setup=lambda:None,
        train=lambda **kwargs:dict(program=p,expression='rounded native display',r=.9))
    monkeypatch.setattr(runner,'_new_model',lambda *args:model)
    X=np.array([[1.,2.],[2.,1.],[3.,4.]])
    problem = dict(X_train=X, y_train=X @ np.array(p.w), X_test=X+1,
                   y_test=(X+1) @ np.array(p.w), variable_names=['a','b'], metadata={})
    case=dict(dataset='analytic_development',run_params={'dscv_epochs':1})
    first=runner._train_dscv_regression(problem,case,{})
    second=runner._train_dscv_regression({**problem,'y_test':problem['y_test']+10},case,{})
    assert first['test_mse']<1e-25 and second['test_mse']==pytest.approx(100.)
    assert first['expression']==second['expression']
    assert first['method_provenance']==second['method_provenance']
