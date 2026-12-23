"""Contracts for the new development search, no model fitting."""
import copy
import json
from pathlib import Path

import pytest
from scripts.calibrate_postformal_development import candidates,rank,validation_start,digest


def templates():
    return dict(pdefind_nd=dict(threshold=.02,max_iter=30,max_terms=3,null_tolerance=.01,library_version='nonlinear-diffusion-v2',spatial_order=3,coordinate_basis=[],seed=0),eqgpt=dict(gpt_pretrain_epochs=2,optimize_epochs=2,samples=16,surrogate_iters=1000,pinn_epochs=500,pinn_refine=True,pinn_coefficient_solver='lstsq',pinn_data_weight=1.,pinn_pde_weight=.01,spatial_terms=['u','ux','uxx','uxxx'],seed=0),green_dso=dict(n_samples=50000,batch_size=500,max_length=16,function_set=['add','sub','mul','div','abs','const','lt'],const_params={'options':{'maxiter':100}},seed=0,device='cuda:0'),green_basis=dict(degree=0,rcond=1e-10))


def test_candidates_preserve_algorithm_libraries_and_original_control():
    t=templates();original=copy.deepcopy(t);c=candidates(t);assert t==original
    assert all(len(v)==4 for v in c.values())
    for key,values in c.items():assert values[0]=={k:v for k,v in t[key].items() if k!='seed'}
    assert [p['threshold'] for p in c['pdefind_nd']]==[.02,.002,.01,.05]
    assert all(p['max_terms']==3 and p['spatial_order']==3 for p in c['pdefind_nd'])
    assert all(p['function_set']==t['green_dso']['function_set'] for p in c['green_dso'])
    assert all(p['spatial_terms']==t['eqgpt']['spatial_terms'] and p['pinn_coefficient_solver']=='lstsq' for p in c['eqgpt'])
    assert [p['degree'] for p in c['green_basis']]==[0,1,2,3]


@pytest.mark.parametrize('row,expected',[({'n_train_time':120},(120,123)),({'split':{'train_frame_stop':120,'test_frame_start':122}},(120,123)),({'split':{'train_frame_stop':117,'test_frame_start':123}},(117,123))])
def test_validation_is_disjoint_from_actual_fit_frames(row,expected):
    stop,start=validation_start(row,151);assert (stop,start)==expected and start>=stop+3


def test_short_validation_fails_instead_of_overlapping_training():
    with pytest.raises(ValueError):validation_start({'n_train_time':143},151)


def row(index,job,score,status='ok',complexity=1):return dict(config_index=index,job_id=job,validation_nrmse=score,status=status,expression_complexity=complexity)


def test_ranking_keeps_failure_in_denominator():
    rows=[row(0,'a',1e-9),row(0,'b',None,'timeout'),row(1,'c',.2),row(1,'d',.3)]
    result=rank(rows,[0,1],2);assert result[0]['config_index']==1 and result[1]['failures']==1
    assert result[1]['expected']==2


def test_accuracy_precedes_complexity_and_ties_are_deterministic():
    result=rank([row(0,'a',.01,complexity=100),row(1,'b',.1,complexity=1)],[0,1],1)
    assert result[0]['config_index']==0
    result=rank([row(0,'a',.1),row(1,'b',.1)],[1,0],1);assert result[0]['config_index']==0


@pytest.mark.parametrize('rows',[[row(0,'same',.1),row(0,'same',.2)],[row(0,'only',.1)]])
def test_incomplete_or_duplicate_job_set_cannot_select(rows):
    with pytest.raises(ValueError):rank(rows,[0],2)


def test_nan_is_failure_and_job_identity_binds_data_and_parameters():
    result=rank([row(0,'a',float('nan'))],[0],1);assert result[0]['failures']==1
    assert digest({'fixture_sha256':'a','threshold':.02})!=digest({'fixture_sha256':'b','threshold':.02})
    assert digest({'fixture_sha256':'a','threshold':.02})!=digest({'fixture_sha256':'a','threshold':.01})


@pytest.mark.parametrize('model',['pdefind_nd','eqgpt'])
def test_pde_worker_plumbing_uses_disjoint_validation_without_real_fit(tmp_path,monkeypatch,model):
    import numpy as np
    import time
    import run_benchmark as runner
    from scripts.calibrate_postformal_development import worker,file_sha
    import kd.evaluation.equation as equation
    x=np.linspace(-2,2,32);t=np.linspace(0,1,151);u=np.sin(x[:,None]+.2*t[None,:])
    fixture=tmp_path/'fixture.npz';np.savez(fixture,x=x,t=t,u=u)
    def fake(data,case):
        assert case['ground_truth'] is None and 'reference_scoring_only' not in case
        return dict(expression='.2*u_x',n_train_time=120,split={'train_frame_stop':120,'test_frame_start':122})
    monkeypatch.setattr(runner,'run_pde',fake)
    monkeypatch.setattr(equation,'run',lambda data,problem,case:fake(data,case))
    monkeypatch.setenv('KD_BENCHMARK_STARTED',str(time.perf_counter()))
    params=templates()[model]
    job=dict(model=model,fixture='transport',fixture_path=str(fixture),fixture_sha256=file_sha(fixture),fit_seed=89171,parameters=params,reference_scoring_only='.2*u_x',policy={'timeout':300,'soft_deadline':True})
    path=tmp_path/'job.json';path.write_text(json.dumps(job));worker(path)
    result=json.loads((tmp_path/'worker_result.json').read_text())
    assert result['status']=='ok' and result['validation_nrmse']<1e-3
    assert result['validation_partition']['selection_frame_start']==123
    assert result['validation_partition']['fit_frame_stop_exclusive']==120


def test_green_worker_does_not_fit_or_select_on_unused_columns(tmp_path,monkeypatch):
    import numpy as np
    import time
    import run_benchmark as runner
    from scripts.calibrate_postformal_development import worker,file_sha
    from scripts.calibrate_green_development import development_split
    from kd.dataset._green import GreenOperatorDataset
    x=np.linspace(0,1,10);y=np.linspace(0,1,12);F=np.ones((12,100));U=np.ones((10,100));hom=np.zeros(10)
    data=GreenOperatorDataset('dev',x,y,F,U,hom);split=development_split(data,89371)
    class FakeModel:
        best_expression_='0'
        def fit(self,view):
            # Controlled plumbing double: no actual estimator is trained.
            assert view['response'].shape==(10,48)
            assert np.all(view['response']==1) and np.all(view['validation_response']==1)
        def kernel(self,inputs):return np.zeros((10,12))
    monkeypatch.setattr(runner,'_new_model',lambda name,p:FakeModel())
    scores=[]
    for index in range(2):
        directory=tmp_path/str(index);directory.mkdir()
        observed=U.copy()
        if index:observed[:,split['test']]=1e30
        fixture=directory/'fixture.npz';np.savez(fixture,X=x,Y=y,F=F,U=observed,U_hom=hom)
        job=dict(model='green_basis',fixture='laplace',fixture_path=str(fixture),fixture_sha256=file_sha(fixture),fit_seed=89371,parameters={'degree':0,'rcond':1e-10},policy={'timeout':300,'soft_deadline':True})
        path=directory/'job.json';path.write_text(json.dumps(job));monkeypatch.setenv('KD_BENCHMARK_STARTED',str(time.perf_counter()));worker(path)
        result=json.loads((directory/'worker_result.json').read_text());assert result['status']=='ok';scores.append(result['validation_nrmse'])
    assert scores==[1.,1.]
