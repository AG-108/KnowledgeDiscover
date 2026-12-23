"""Effective derivative metadata must match the configured ND library order."""
import numpy as np
import pytest
from kd.dataset import GridPDEDataset
from kd.dataset._equations import equation_spec, targets
from kd.evaluation.equation import problems


def fixture():
    x,t=np.linspace(-1,1,13),np.linspace(0,1,9)
    return GridPDEDataset('contract_fixture',None,None,0.0,x=x,t=t,
                          usol=x[:,None]**3+t[None,:],legacy=True)


def test_historical_default_is_second_order_and_third_order_is_explicit():
    d=fixture();target=targets(d)[0]
    old=equation_spec(d,target)
    new=equation_spec(d,target,spatial_order=3)
    assert old==equation_spec(d,target,spatial_order=2)
    assert {tuple(v['spatial_orders']) for v in old['derivative_ast'] if v['time_order']==0}=={(1,),(2,)}
    assert {tuple(v['spatial_orders']) for v in new['derivative_ast'] if v['time_order']==0}=={(1,),(2,),(3,)}
    assert old['target']==new['target'] and old['mixed_derivative_ast']==new['mixed_derivative_ast']


def test_problem_metadata_uses_case_order_without_observation_or_reference_selection():
    d=fixture();case=dict(model='pdefind_nd',model_params={'spatial_order':3})
    a=list(problems(d,case))
    d.usol[:]=123;d.sym_true='secret';d.coef_dict={'secret':999}
    b=list(problems(d,case))
    assert a[0]['metadata']==b[0]['metadata']
    assert any(v['spatial_orders']==(3,) for v in a[0]['metadata']['derivative_ast'])
    assert len(a)==len(b)==1 and a[0]['target']==b[0]['target']=='u_t'


@pytest.mark.parametrize('bad',[-1,5,True,2.5,'3'])
def test_derivative_metadata_rejects_unsupported_orders(bad):
    d=fixture()
    with pytest.raises(ValueError):equation_spec(d,targets(d)[0],spatial_order=bad)


def test_frozen_target_metadata_carries_third_order(monkeypatch):
    import run_benchmark as runner
    catalog,_=runner.dataset_catalog()
    case=runner.build_experiments(catalog,models=['pdefind_nd'],datasets=['burgers'],seeds=[0])[0]
    case['model_params']['spatial_order']=3
    d=fixture()
    monkeypatch.setattr(runner,'_load_instances',lambda case:iter([('contract_fixture',d)]))
    specs=runner._prepare_targets(case)
    assert len(specs)==1
    assert any(v['spatial_orders']==(3,) for v in specs[0]['data_metadata']['derivative_ast'])
