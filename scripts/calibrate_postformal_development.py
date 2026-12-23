"""New user-requested development tuning; never read formal results for ranking.

This module is not a formal benchmark runner. Old terminals remain immutable;
recommendations are exploratory after formal exposure, not fresh test evidence.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
import traceback

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from kd.benchmark_identity import file_digest as file_sha  # noqa: E402
from kd.benchmark_store import read_json as read  # noqa: E402
from scripts._calibration import write  # noqa: E402

MODELS=("pdefind_nd","eqgpt","green_dso","green_basis")
PDE_FIXTURES=("transport","reaction","dispersion")
GREEN_FIXTURES=("laplace","negative_helmholtz","helmholtz","advection","jump_green")



def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def candidates(templates):
    out={key:[copy.deepcopy(templates[key]) for _ in range(4)] for key in MODELS}
    # max_terms/null_tolerance do not change this explicit STLS branch's fit.
    for p,threshold in zip(out['pdefind_nd'],[.02,.002,.01,.05]):p['threshold']=threshold
    out['eqgpt'][1].update(gpt_pretrain_epochs=8)
    out['eqgpt'][2].update(optimize_epochs=6,samples=32)
    out['eqgpt'][3].update(surrogate_iters=3000,pinn_epochs=1000)
    out['green_dso'][1].update(batch_size=128,max_length=16,const_params={'options':{'maxiter':30}})
    out['green_dso'][2].update(batch_size=256,max_length=24,const_params={'options':{'maxiter':30}})
    out['green_dso'][3].update(n_samples=100000,batch_size=128,max_length=24)
    # Existing diagnostic model's original capacity family, not a new operator.
    for p,degree in zip(out['green_basis'],range(4)):p.update(degree=degree,rcond=1e-10)
    for values in out.values():
        for p in values:p.pop('seed',None)
    assert all(p['library_version']==templates['pdefind_nd']['library_version'] and p['spatial_order']==3 for p in out['pdefind_nd'])
    assert all(p['spatial_terms']==templates['eqgpt']['spatial_terms'] and p['pinn_coefficient_solver']=='lstsq' and p['pinn_data_weight']==1 and p['pinn_pde_weight']==.01 for p in out['eqgpt'])
    assert all(p['function_set']==templates['green_dso']['function_set'] for p in out['green_dso'])
    return out


def validation_start(row,nt):
    split=row.get('split')
    if isinstance(split,dict):
        stop=int(split['train_frame_stop']);test=int(split['test_frame_start'])
    else:stop=test=int(row['n_train_time'])
    start=max(stop+3,test)
    if stop<5 or nt-start<9:raise ValueError('Insufficient disjoint FD7 validation support')
    return stop,start


def rank(rows,ids,expected):
    ranked=[]
    for index in ids:
        group=[r for r in rows if r['config_index']==index]
        if len(group)!=expected or len({r['job_id'] for r in group})!=expected:
            raise ValueError('Incomplete or duplicated development job set')
        good=[r for r in group if r['status']=='ok' and r.get('validation_nrmse') is not None and math.isfinite(r['validation_nrmse']) and r['validation_nrmse']>=0]
        failures=expected-len(good)
        loss=(sum(math.log10(max(r['validation_nrmse'],1e-12)) for r in good)+6*failures)/expected
        complexity=sum(r.get('expression_complexity',0) or 0 for r in good)/max(1,len(good))
        ranked.append(dict(config_index=index,valid=len(good),expected=expected,failures=failures,mean_log10_validation_nrmse_with_failure_penalty=loss,mean_complexity_tiebreaker=complexity))
    return sorted(ranked,key=lambda r:(r['failures'],r['mean_log10_validation_nrmse_with_failure_penalty'],r['mean_complexity_tiebreaker'],r['config_index']))


def worker(job_path):
    import numpy as np
    from kd.benchmark_execution import PhaseClock
    import run_benchmark as runner
    job=read(job_path);directory=job_path.parent
    clock=PhaseClock(directory/'phase.json',policy=job['policy'],started=float(os.environ['KD_BENCHMARK_STARTED']))
    result={}
    try:
        if file_sha(job['fixture_path'])!=job['fixture_sha256']:raise ValueError('Frozen development fixture changed')
        fixture=np.load(job['fixture_path'],allow_pickle=False)
        np.random.seed(job['fit_seed']);random.seed(job['fit_seed'])
        if job['model'] in {'eqgpt','green_dso'}:
            import torch
            torch.manual_seed(job['fit_seed']);torch.set_num_threads(4)
        params=copy.deepcopy(job['parameters'])
        if job['model']!='green_basis':params['seed']=job['fit_seed']
        if job['model']=='eqgpt':params['device']='cuda:0'
        case=dict(task='green' if job['model'].startswith('green_') else 'pde',model=job['model'],dataset='development_'+job['fixture'],seed=job['fit_seed'],model_params=params,run_params={'test_size':.2,'max_train_samples':None},device='cuda:0' if job['model'] in {'eqgpt','green_dso'} else 'cpu',profile='full',evaluation={},ground_truth=None)
        if case['task']=='pde':
            from kd.dataset import GridPDEDataset
            from kd.benchmark_preparation import slice_pde_time
            from scripts.calibrate_pde_development import score
            data=GridPDEDataset('development_'+job['fixture'],None,None,0.,x=fixture['x'],t=fixture['t'],usol=fixture['u'],legacy=True)
            with clock:
                if job['model']=='pdefind_nd':
                    from kd.evaluation.equation import problems,run
                    raw=run(data,next(problems(data,case)),case)
                else:raw=runner.run_pde(data,case)
                result=dict(raw)
                stop,start=validation_start(raw,len(data.t))
                selection=score(raw.get('expression'),slice_pde_time(data,start,len(data.t)))
                result=dict(raw,validation_nrmse=selection['nrmse'],validation_selection=selection,validation_partition={'fit_frame_stop_exclusive':stop,'selection_frame_start':start,'selection_frame_stop_exclusive':len(data.t),'gap_at_least_frames':3},development_structure_diagnostic=runner.pde_structure_metrics(raw.get('expression'),job['reference_scoring_only']))
        else:
            from kd.dataset._green import GreenOperatorDataset
            from scripts.calibrate_green_development import development_split
            from kd.benchmark_execution import fit_call
            data=GreenOperatorDataset('development_'+job['fixture'],fixture['X'],fixture['Y'],fixture['F'],fixture['U'],fixture['U_hom'],metadata={'family':'development_'+job['fixture']})
            split=development_split(data,job['fit_seed'])
            view=data.training_view({'train':split['fit'],'validation':split['early_stop']})
            model=runner._new_model(job['model'],params)
            with clock:
                fit_call(model.fit,view)
                kernel=model.kernel(data.kernel_inputs);prediction=data.forward(kernel,split['validation']);truth=data.U[:,split['validation']]
                if not np.isfinite(prediction).all():raise ValueError('Incomplete finite validation response')
                scale=max(float(np.sqrt(np.mean(view['response']**2))),1e-15)
                nrmse=float(np.sqrt(np.mean((prediction-truth)**2))/scale)
                if not math.isfinite(nrmse):raise ValueError('Nonfinite Green validation score')
                expression=getattr(model,'best_expression_',getattr(model,'expression_',None))
                result=dict(validation_nrmse=nrmse,expression=str(expression),expression_complexity=runner.expression_metrics(expression)['expression_complexity'],prediction_finite_coverage=1.,validation_partition=split,stop_reason=getattr(model,'stop_reason_',None))
        result.update(status=result.get('status','ok'),**clock.times())
    except Exception as exc:
        traceback.print_exc();result.update(status='error',error=f'{type(exc).__name__}: {exc}',**clock.times())
    write(directory/'worker_result.json',result)


def prepare(output,templates):
    import numpy as np
    import psutil
    from kd.benchmark_identity import source_fingerprint
    from scripts.calibrate_pde_development import generate
    from scripts.generate_green_independent import GaussianForcings,collocation,independent_solutions,CRITERIA
    output.mkdir(parents=True,exist_ok=False);fixtures=output/'fixtures';fixtures.mkdir()
    params=candidates(templates)
    protocol=dict(version='post-formal-development-tuning-v1',user_authority='User explicitly requested fine-tuning ND/EqGPT/Green on10November',role='Exploratory tuning after formal exposure; no direct formal response in selection; no independent-test claim',models=list(MODELS),candidate_parameters=params,source_sha256=source_fingerprint(ROOT)['sha256'],fit_policy={'fit':300,'grace':5,'setup':300,'score':300},cpus=[26,27,32,33],memory_limit_decimal_gb=28,screen_candidates=4,confirm_candidates=2,ranking='Failures first, mean log10 validationNRMSE (failurepenalty6), meancomplexity tiebreak, candidateindex',confirmation_role='Fresh development instances used for final selection, not independent formal tests',basis_capacity_scope='Existing diagnostic degree0..3 hyperparameter family; capacity versions explicitly distinct',no_automatic_formal_retest=True,predecessor='formal_stage30_20261110_green_confirmed5_42003_v1')
    write(output/'protocol.json',protocol)
    cpu_before=sum(psutil.Process().cpu_times()[:2]);manifest={}
    for stage,pde_seed,green_seed,fit_seed in [('screen',89171,89371,89571),('confirm',89271,89471,89671)]:
        for i,name in enumerate(PDE_FIXTURES):
            field,truth=generate(name,pde_seed+i,nx=64,nt=151)
            path=fixtures/f'{stage}_{name}.npz';np.savez_compressed(path,x=field.x,t=field.t,u=field.usol)
            manifest[f'{stage}/{name}']=dict(path=str(path),sha256=file_sha(path),data_seed=pde_seed+i,fit_seed=fit_seed+i,reference_scoring_only=truth,role='synthetic_development_only')
        for i,name in enumerate(GREEN_FIXTURES):
            forcing=GaussianForcings(green_seed+i);x=np.linspace(0,1,100);xi=np.linspace(0,1,200)
            coarse,_=collocation(name,forcing,x,128);fine,boundary=collocation(name,forcing,x,256)
            scale=max(float(np.max(abs(fine))),1e-12);columns=[0,37,99,100]
            independent=independent_solutions(name,forcing,x,columns)
            mesh=float(np.max(abs(coarse-fine))/scale);other=float(np.max(abs(fine[:,columns]-independent))/scale)
            if mesh>CRITERIA['mesh_relative_max_error'] or other>CRITERIA['independent_relative_max_error'] or boundary/scale>CRITERIA['boundary_relative_max_error']:raise ValueError('Development generator checks failed')
            U,F=fine[:,:100],forcing(xi);norm=float(np.max(abs(U))) if name in {'laplace','negative_helmholtz','helmholtz'} else 1.
            path=fixtures/f'{stage}_{name}.npz';np.savez_compressed(path,X=x,Y=xi,F=F/norm,U=U/norm,U_hom=fine[:,100])
            manifest[f'{stage}/{name}']=dict(path=str(path),sha256=file_sha(path),data_seed=green_seed+i,fit_seed=fit_seed+10+i,mesh_relative_error=mesh,independent_bvp_relative_error=other,role='fresh_GP_development_only_not_formal500')
    write(output/'fixture_manifest.json',manifest)
    write(output/'preparation_cost.json',dict(controller_cpu_seconds=sum(psutil.Process().cpu_times()[:2])-cpu_before,competition='Data generation/hash can overlap predecessorGreenfit; no isolated throughput claim'))
    # Constructor-only preflight; no fit and no formal data are loaded.
    import run_benchmark as runner
    for model in MODELS:
        for p in params[model]:runner._new_model(model,p)
    write(output/'preflight.json',dict(parameter_sets=16,constructor_checks='passed',fitting_executed=0,expected_screen=64,expected_confirm=32,maximum_new_fits=96,formal_fits_planned=0,fixtures=16))


class SlotSampler:
    def __init__(self):self.peak=0;self.error=None;self.exceeded=False;self.stop=threading.Event()
    def sample(self):
        import psutil
        while not self.stop.is_set():
            try:
                root=psutil.Process();values={root.pid:root}
                values.update({p.pid:p for p in root.children(recursive=True)})
                total=0
                for p in values.values():
                    try:total+=p.memory_info().rss
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                self.peak=max(self.peak,total);self.exceeded|=total>28_000_000_000
            except Exception as exc:self.error=repr(exc)
            self.stop.wait(.05)
    def __enter__(self):self.thread=threading.Thread(target=self.sample,daemon=True);self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join()


def run_job(output,model,stage,index,fixture):
    from kd.benchmark_execution import execution_policy,supervise
    from kd.benchmark_resources import slot_policy
    protocol=read(output/'protocol.json');data=read(output/'fixture_manifest.json')[f'{stage}/{fixture}']
    policy=execution_policy(300,timeout_grace=5,setup_timeout=300,score_timeout=300,resource_policy=slot_policy('gpu' if model in {'eqgpt','green_dso'} else 'cpu',cpus=[26,27,32,33],memory_limit_mb=28_000_000_000/1024**2))
    job=dict(model=model,stage=stage,config_index=index,fixture=fixture,parameters=protocol['candidate_parameters'][model][index],fixture_path=data['path'],fixture_sha256=data['sha256'],fit_seed=data['fit_seed'],reference_scoring_only=data.get('reference_scoring_only'),policy=policy,protocol_sha256=file_sha(output/'protocol.json'))
    identity=digest(job);directory=output/'jobs'/identity;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'job.json').exists():
        if read(directory/'job.json')!=job:raise ValueError('Existing job identity changed')
    else:write(directory/'job.json',job)
    if (directory/'result.json').exists():return read(directory/'result.json')
    if any((directory/n).exists() for n in ['worker_result.json','supervision.json','phase.json','run.log']):raise RuntimeError('Interrupted attempt exists; preserve cost and require explicit recovery, no automatic retry')
    with SlotSampler() as slot:
        outcome=supervise([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',str(directory/'job.json')],cwd=directory,log_path=directory/'run.log',phase_path=directory/'phase.json',policy=policy,device='cuda:0' if model in {'eqgpt','green_dso'} else 'cpu',model=model)
    write(directory/'supervision.json',outcome)
    if outcome['returncode'] or outcome['timeout_phase'] or outcome['resource_limit'] or outcome['resource_monitor_error']:
        result=dict(status='timeout' if outcome['timeout_phase'] else 'resource_limit' if outcome['resource_limit'] else 'error',validation_nrmse=None,error='Worker supervision failed; all partial output and costs retained')
        if (directory/'worker_result.json').exists():result['partial_worker_output']=read(directory/'worker_result.json')
    else:result=read(directory/'worker_result.json') if (directory/'worker_result.json').exists() else dict(status='error',error='Missing worker result')
    result.update(job_id=identity,model=model,stage=stage,config_index=index,fixture=fixture,fit_seed=data['fit_seed'],supervision=outcome,controller_plus_worker_peak_rss_bytes_sampled=slot.peak,slot_memory_exceeded=slot.exceeded,slot_monitor_error=slot.error)
    write(directory/'result.json',result)
    if slot.exceeded or slot.error:raise RuntimeError('Whole-slot resource accounting failed; stop subsequent fits and do not admit this result')
    return result


def run(output,state_path):
    from kd.benchmark_identity import source_fingerprint
    from run_benchmark import case_lock
    from kd.benchmark_resources import gpu_uuid
    protocol=read(output/'protocol.json')
    if source_fingerprint(ROOT)['sha256']!=protocol['source_sha256']:raise ValueError('Frozen tuning source changed')
    all_rows=[]
    with contextlib.ExitStack() as locks:
        lockroot=Path(tempfile.gettempdir())/'kd-benchmark-slot-locks'
        for cpu in [26,27,32,33]:locks.enter_context(case_lock(lockroot/f'cpu-{cpu}'))
        locks.enter_context(case_lock(lockroot/('gpu-'+hashlib.sha256(gpu_uuid('0').encode()).hexdigest()[:16])))
        for model in MODELS:
            fixtures=PDE_FIXTURES if model in {'pdefind_nd','eqgpt'} else GREEN_FIXTURES
            screen=[]
            for fixture in fixtures:
                for index in range(4):
                    write(state_path,dict(phase='tuning',model=model,stage='screen',fixture=fixture,config_index=index))
                    row=run_job(output,model,'screen',index,fixture);screen.append(row);all_rows.append(row);write(output/'progress.json',all_rows)
            ranking=rank(screen,list(range(4)),len(fixtures));top=[r['config_index'] for r in ranking[:2]]
            write(output/f'{model}_screen_ranking.json',ranking)
            write(output/f'{model}_shortlist_freeze.json',dict(config_indices=top,ranking_sha256=file_sha(output/f'{model}_screen_ranking.json')))
            confirmation=[]
            for fixture in fixtures:
                for index in top:
                    write(state_path,dict(phase='tuning',model=model,stage='confirm',fixture=fixture,config_index=index))
                    row=run_job(output,model,'confirm',index,fixture);confirmation.append(row);all_rows.append(row);write(output/'progress.json',all_rows)
            final=rank(confirmation,top,len(fixtures));selected=final[0]
            write(output/f'{model}_confirmation_ranking.json',final)
            write(output/f'{model}_recommendation.json',dict(status='development_selected_has_failures' if selected['failures'] else 'development_selected_needs_freeze_review',selected=selected,parameters=protocol['candidate_parameters'][model][selected['config_index']],source_sha256=protocol['source_sha256'],scope='Fresh development response selection after prior formal exposure; not independent formal validation',formal_retests_submitted=0,all_failures_retained=True))
    write(output/'completion.json',dict(rows=len(all_rows),expected=96,formal_submitted=0,source_sha256=protocol['source_sha256']))
    assert len(all_rows)==96


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',type=Path,required=True);args=parser.parse_args();worker(args.worker)
