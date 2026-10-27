"""Coefficient signs, native reward parity and explicit task grammar."""
import numpy as np
import pytest
import sympy as sp

torch = pytest.importorskip('torch')
from kd.model.eqgpt.export import EVOLUTION_TERMS, evolution_mask, fit_evolution_rhs
from kd.model.eqgpt.reward import calculate_reward, get_mask_invalid
from kd.model.eqgpt.vocab import id2word, word2id


def tokens(*words):
    return [word2id[word] for word in words]


def test_export_recovers_coefficients_with_native_reward_sign():
    rng = np.random.default_rng(14)
    u, ux, uxx = rng.normal(size=(3, 80))
    ut = -.65*u*ux + .07*uxx
    cache = {'u':u, 'ux':ux, 'uxx':uxx, 'ut':ut}
    sentence = tokens('ut','+','u','*','ux','+','uxx','E')
    result = fit_evolution_rhs(sentence, cache)
    np.testing.assert_allclose(result['rhs_coefficients'], [-.65,.07], atol=1e-12)
    predicted = sp.lambdify(('u','u_x','u_xx'),sp.sympify(result['expression']),'numpy')(u,ux,uxx)
    np.testing.assert_allclose(predicted,ut,atol=1e-12)
    reward, _, _ = calculate_reward(sentence,None,None,cache,get_mask_invalid(['x','t'],'cpu'),['x','t'],.02)
    assert reward == pytest.approx(1-.02*np.log10(3))


def test_export_keeps_column_symbols_aligned_after_native_deduplication():
    rng = np.random.default_rng(4)
    u, ux, uxx = rng.normal(size=(3, 40))
    # Distinct vocabulary columns can coincide on a particular surrogate.
    cache = {'u':u,'ux':ux,'uxx':uxx,'x':u.copy(),'ut':.2*u-.4*uxx}
    result = fit_evolution_rhs(tokens('ut','+','u','+','x','+','uxx','E'),cache)
    assert result['rhs_terms'] == ['u','u_xx']
    np.testing.assert_allclose(result['rhs_coefficients'],[.2,-.4],atol=1e-12)


def test_export_coordinate_division_and_nonfinite_rows_match_native_fit():
    rng = np.random.default_rng(9)
    x = np.linspace(0,1,50)
    ux, uxx = rng.normal(size=(2,50))
    with np.errstate(divide='ignore'):
        ut = .09*ux/x + .09*uxx
    result = fit_evolution_rhs(tokens('ut','+','ux','/','x','+','uxx','E'),
                               {'ut':ut,'ux':ux,'uxx':uxx,'x':x})
    assert result['finite_rows'] == 49 and result['total_rows'] == 50
    np.testing.assert_allclose(result['rhs_coefficients'],[.09,.09],atol=1e-12)


def test_mask_excludes_rhs_time_derivatives_and_higher_spatial_orders():
    mask = evolution_mask(get_mask_invalid(['x','t'],'cpu'),list(EVOLUTION_TERMS))
    for word in ['ut','utt','uxt','uxxtt','uxxxx','uxxxxx','(uux)t']:
        assert mask[word2id[word]] == 0
    for word in EVOLUTION_TERMS:
        assert mask[word2id[word]] == 1
    for word in ['+','*','/','E']:
        assert mask[word2id[word]] == 1


@pytest.mark.parametrize('sentence',[
    tokens('utt','+','uxx','E'),
    tokens('ut','+','ut','*','u','E'),
    tokens('ut','*','u','+','ux','E'),
])
def test_export_rejects_wrong_time_target(sentence):
    cache = {w:np.arange(1,6,dtype=float) for w in ['ut','utt','u','ux','uxx']}
    with pytest.raises(ValueError):
        fit_evolution_rhs(sentence,cache)


def test_native_constructor_remains_unrestricted_and_invalid_library_rejected():
    from kd.model.kd_eqgpt import KD_EqGPT
    assert KD_EqGPT().equation_form == 'native'
    with pytest.raises(ValueError):
        KD_EqGPT(equation_form='evolution_1d',spatial_terms=['utt'])
    with pytest.raises(ValueError):
        KD_EqGPT(spatial_terms=['u'])


def test_tiny_explicit_fit_exports_a_coefficient_equation():
    from kd.dataset import load_kdv_equation
    from kd.model.kd_eqgpt import KD_EqGPT
    model = KD_EqGPT(gpt_pretrain_epochs=1,augment_times=2,surrogate_iters=20,
        choose=200,choose_validate=50,optimize_epochs=1,samples=3,meta_nx=5,meta_nt=5,
        device='cpu',verbose=False,seed=0,equation_form='evolution_1d')
    model.fit(load_kdv_equation(),equation_name='kdv')
    assert model.best_pde_.startswith('ut+')
    assert model.equation_export_status_ == 'surrogate_lstsq_evolution_1d_v1'
    expr = sp.sympify(model.best_expression_)
    assert {str(s) for s in expr.free_symbols} <= {'u','u_x','u_xx','u_xxx','x','t'}
    assert model.coefficient_export_['coefficient_source'] == 'native_reward_surrogate_least_squares'
