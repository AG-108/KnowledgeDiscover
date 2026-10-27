"""Bounded PDE calibration on generated development fields, separate from benchmarks.

The worker calls existing benchmark adapters and supervision. References are used
only after fitting; selection uses held-out observations and expression size.
Run on Linux on the experiment server, never in a frozen benchmark directory.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METHODS = ("pdefind", "pysindy", "weakform", "sindy", "dscv", "sga",
           "dlga", "deepmod", "spr", "eqgpt")
FIXTURES = ("transport", "reaction", "dispersion", "nonlinear_diffusion",
            "advection_diffusion", "radial_diffusion")


def write(path, value):
    from kd.benchmark_execution import atomic_json
    from run_benchmark import _json_safe
    atomic_json(path, _json_safe(value))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def generate(name, seed=61729, nx=128, nt=151):
    """Smooth independent observations; no reference derivatives are model inputs."""
    import numpy as np
    from scipy.integrate import solve_ivp
    from kd.dataset import GridPDEDataset

    rng = np.random.default_rng(seed)
    x = np.linspace(-np.pi, np.pi, nx, endpoint=False)
    t = np.linspace(0, 1.5, nt)
    phases = rng.uniform(-np.pi, np.pi, 3)
    u0 = .35*np.sin(x+phases[0]) + .2*np.cos(2*x+phases[1]) + .08*np.sin(3*x+phases[2])
    k = np.fft.fftfreq(nx, d=1/nx)

    def derivative(u, order):
        return np.fft.ifft((1j*k)**order*np.fft.fft(u)).real

    if name in {"advection_diffusion", "dispersion"}:
        linear = -.7j*k - .13*k*k if name == "advection_diffusion" else -.35j*k + .018j*k**3
        u = np.fft.ifft(np.fft.fft(u0)[:, None]*np.exp(linear[:, None]*t), axis=0).real
        truth = "-0.7*u_x+0.13*u_xx" if name == "advection_diffusion" else "-0.35*u_x-0.018*u_xxx"
    elif name == "radial_diffusion":
        x = np.linspace(.3, 3., nx)
        X, T = np.meshgrid(x, t, indexing="ij")
        u = sum(a*s/(s+.36*T)*np.exp(-X**2/(s+.36*T)) for a,s in ((.8,.6),(.35,1.7)))
        truth = "0.09*u_xx+0.09*u_x/x"
    else:
        if name == "nonlinear_diffusion":
            u0 = 1.2 + u0

        def rhs(_t, u):
            ux, uxx = derivative(u, 1), derivative(u, 2)
            if name == "transport":
                return -.65*u*ux + .07*uxx
            if name == "reaction":
                return .025*uxx + .6*u - .35*u**3
            return .12*(u*uxx+ux**2) + .03*uxx

        solution = solve_ivp(rhs, (t[0], t[-1]), u0, t_eval=t,
                             method="DOP853", rtol=2e-10, atol=2e-12)
        if not solution.success:
            raise RuntimeError(solution.message)
        u = solution.y
        truth = {"transport": "-0.65*u*u_x+0.07*u_xx",
                 "reaction": "0.025*u_xx+0.6*u-0.35*u**3",
                 "nonlinear_diffusion": "0.12*u*u_xx+0.12*u_x**2+0.03*u_xx"}[name]
    dataset = GridPDEDataset("development_"+name, None, None, 0., x=x, t=t, usol=u, legacy=True)
    return dataset, truth


def score(expression, data):
    """One fixed FD7 interior domain; never mask candidate-specific invalid values."""
    import numpy as np
    import sympy as sp
    from kd.dataset._derivatives import axis_derivative
    from run_benchmark import _pde_rhs_sympy

    u, x, t = data.usol, data.x, data.t
    X, T = np.meshgrid(x, t, indexing="ij")
    values = {"u": u, "u1": u, "x": X, "x1": X, "t": T}
    for order in (1,2,3):
        values["u_"+"x"*order] = axis_derivative(u, x, order, 0, 7)
    target = axis_derivative(u, t, 1, 1, 7)
    region = (slice(3,-3), slice(3,-3))
    parsed = _pde_rhs_sympy(expression, tuple(values))
    if parsed is None or any(str(s) not in values for s in parsed.free_symbols):
        raise ValueError("Expression not evaluable in declared observation namespace")
    symbols = sorted(parsed.free_symbols, key=str)
    prediction = np.broadcast_to(np.asarray(sp.lambdify(symbols, parsed, "numpy")(
        *[values[str(s)] for s in symbols]), dtype=float), u.shape)[region]
    y = target[region]
    if not np.isfinite(prediction).all() or not np.isfinite(y).all() or np.std(y) <= 1e-12:
        raise ValueError("Nonfinite prediction or unidentifiable validation derivative scale")
    nrmse = float(np.sqrt(np.mean((prediction-y)**2))/np.std(y))
    terms = len(sp.Add.make_args(sp.expand(parsed)))
    return {"nrmse": nrmse, "terms": terms,
            "selection_loss": float(np.log10(max(nrmse, 1e-12))+.1*terms),
            "points": int(y.size), "metric": "development_fd7_interior_std_nrmse"}


def candidates(model):
    """Eight declared candidates, including the current full defaults as control."""
    def product(**kwargs):
        return [dict(zip(kwargs, v)) for v in itertools.product(*kwargs.values())]

    if model == "pdefind":
        changes = product(library_kind=["compact","extended"], threshold=[.002,.02], ridge=[1e-8,1e-4])
        shared = dict(solver="stridge", coordinate_terms=True, stencil=9, derivative_order=3)
    elif model == "pysindy":
        changes = product(library_kind=["compact","extended"], reg_weight_lam=[.0005,.005], relax_coeff_nu=[.1,1.])
        shared = dict(coordinate_terms=True, stencil=9, max_iter=500, tolerance=1e-8, debias=True)
    elif model == "weakform":
        changes = product(support_fraction=[.08,.16], sparsity_tradeoff=[.25,.75], ridge=[0.,1e-6])
        shared = dict(coordinate_terms=True, polynomial_degree=3, max_derivative=3)
    elif model == "sindy":
        changes = product(library_kind=["compact","extended"], threshold=[.005,.05],
                          alpha=[1e-8,1e-4])
        shared = dict(normalize_columns=True, derivative_order=3,
                      coordinate_terms=True, stencil=9)
    elif model == "deepmod":
        changes = product(hidden_layers=[[32,32],[64,64,64]], threshold=[.005,.02], library_kind=["compact","extended"])
        shared = dict(training_variant="scheduled", coordinate_terms=True, precision="float64",
                      warmup_steps=300, max_steps=6000, sparsity_interval=100, lbfgs_steps=1000,
                      learning_rate=.002, batch_size=1024, pde_weight=.1)
    elif model == "dlga":
        changes = product(hidden_width=[32,64], epi=[.0001,.001], library_kind=["compact","extended"])
        shared = dict(coordinate_terms=True, normalize_coordinates=True, fitness_kind="normalized",
                      precision="float64", hidden_layers=2, max_iter=500, lbfgs_max_iter=3000,
                      bias_init_scale=1., target_derivative="u_t", learning_rate=.002)
    elif model in {"dscv","spr"}:
        changes = product(n_samples_per_batch=[64,128], n_iterations=[30,100], length=[16,32])
        shared = {}
        for c in changes:
            length=c.pop("length")
            c["config_out"]={"controller":{"max_length":length},
                             "prior":{"length":{"min_":3,"max_":length,"on":True}}}
    elif model == "sga":
        changes = product(depth=[3,5], width=[3,5], num=[20,40])
        shared = dict(sga_run=100, division_mode="strict")
    else:
        compact = ["u","u^2","u^3","ux","ux^2","uxx","uxxx"]
        extended = compact + ["x","x^2","t","sinx","sint","sin(u)"]
        changes = product(surrogate_layers=[2,4], gpt_pretrain_epochs=[2,8],
                          spatial_terms=[compact,extended])
        shared = dict(surrogate_neurons=32, surrogate_iters=1000, augment_times=4,
                      choose=1500, choose_validate=300, optimize_epochs=2, samples=16,
                      equation_form="evolution_1d", epi=.02)
    # One control plus seven uniformly sampled settings, fixed before seeing scores.
    indices = sorted(random.Random(61729).sample(range(len(changes)), 7))
    return [{}]+[{**shared, **changes[i]} for i in indices]


def worker(job_path):
    import numpy as np
    import run_benchmark as runner
    from kd.benchmark_execution import PhaseClock
    from kd.benchmark_preparation import slice_pde_time
    job = json.loads(job_path.read_text())
    directory = job_path.parent
    clock = PhaseClock(directory/"phase.json", policy=job["policy"])
    result = {}
    try:
        np.random.seed(job["seed"]); random.seed(job["seed"])
        import torch
        torch.manual_seed(job["seed"]); torch.set_num_threads(4)
        stored = np.load(job["fixture_path"])
        from kd.dataset import GridPDEDataset
        field = GridPDEDataset("development_"+job["fixture"], None, None, 0.,
                               x=stored["x"], t=stored["t"], usol=stored["u"], legacy=True)
        # Only the first 80% are available for selection; last 20% remain untouched.
        development_stop = int(.8*len(field.t))
        field = slice_pde_time(field, 0, development_stop)
        case = copy.deepcopy(job["case"])
        case.update(seed=job["seed"], dataset=field.equation_name, ground_truth=None, evaluation={})
        if "seed" in case["model_params"]: case["model_params"]["seed"]=job["seed"]
        with clock:
            result=runner.run_pde(field, case)
            split=development_stop-round(.25*development_stop)
            held=slice_pde_time(field, split+1, len(field.t))
            result["selection"]=score(result.get("expression"), held)
            truth=job["reference_scoring_only"]
            result["development_recovery"]=runner.pde_structure_metrics(result.get("expression"), truth)
            result["reference_fd7"]=score(truth, held)
        result.update(status=result.get("status","ok"), **clock.times())
    except Exception as exc:
        traceback.print_exc()
        result.update(status="error", error=f"{type(exc).__name__}: {exc}", **clock.times())
    write(directory/"worker_result.json",result)


def prepare(output, models=METHODS):
    import numpy as np
    import run_benchmark as runner
    from kd.benchmark_resources import slot_for_model, slot_policy
    from kd.benchmark_identity import METHOD_ASSETS, file_digest
    if output.exists():
        raise ValueError("Use a new directory for a new protocol")
    method_assets = {relative:file_digest(ROOT/relative) for model in models
                     for relative in METHOD_ASSETS.get(model, ())}
    output.mkdir(parents=True)
    cpus=sorted(os.sched_getaffinity(0))
    if len(cpus)<8: raise ValueError("Two four-core calibration slots required")
    fixtures={}
    for name in FIXTURES:
        data, truth=generate(name)
        path=output/(name+".npz")
        np.savez_compressed(path,x=data.x,t=data.t,u=data.usol)
        observed_floor=score(truth, data)
        if observed_floor["nrmse"]>.03:
            raise ValueError(f"Development generator/reference check failed: {name}: {observed_floor}")
        fixtures[name]={"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                        "reference_scoring_only":truth,"reference_fd7":observed_floor}
    catalog,_=runner.dataset_catalog()
    templates={c["model"]:c for c in runner.build_experiments(catalog,datasets=["burgers"],
               models=list(models),profile="full")}
    for model,case in templates.items():
        slot=slot_for_model(model)
        case["device"]="cuda:0" if slot=="gpu" else "cpu"
        if "device" in case["model_params"]: case["model_params"]["device"]=case["device"]
        case["run_params"].update(test_size=.25,max_train_samples=6000)
        if model=="dlga": case["run_params"].update(dlga_samples=6000,dlga_population=200,dlga_generations=60)
        if model=="spr": case["run_params"].update(spr_pretrain_epochs=1000,spr_pinn_epochs=200,spr_iterations=2,dscv_epochs=50)
    protocol={"purpose":"independent_generated_PDE_development_calibration",
              "formal_run_ready":False,"data_seed":61729,"fixtures":fixtures,"templates":templates,
              "method_asset_sha256":method_assets,
              "candidate_changes":{m:candidates(m) for m in models},
              "run_parameter_binding":"DISCOVER/SPR dscv_epochs equals the selected model n_iterations",
              "candidate_adaptations":{"sga":"Non-control candidates use explicit strict division; control retains protected division",
                  "eqgpt":"Non-control candidates constrain search to explicit 1D u_t with declared RHS tokens; export native surrogate least-squares coefficients; 1000 surrogate steps and 2x16 search samples; no upstream PINN refinement"},
              "pretraining_note":"EqGPT generated development labels do not exclude handbook families; this is not unseen-equation evidence",
              "screen":{"fixtures":list(FIXTURES[:4]),"seeds":[0],"seconds":60},
              "confirm":{"fixtures":list(FIXTURES),"seeds":[0,1,2],"seconds":300,"top_k":2},
              "selection":"fewest failures, then mean(log10(max(FD7 validation std-NRMSE,1e-12))+0.1*additive_terms); failures=6; ties by candidate index",
              "split":"first 60% train, next 20% validation with gap; final 20% unused",
              "resource_note":"development calibration; device identity is recorded in deployment evidence; reduced memory, not old formal resource policy",
              "resources":{"cpu":slot_policy("cpu",cpus=cpus[:4],memory_limit_mb=8192),
                           "gpu":slot_policy("gpu",cpus=cpus[4:8],memory_limit_mb=14336)},
              "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(output/"protocol.json",protocol)
    print(json.dumps({"fixtures":len(fixtures),"models":len(templates),
                      "screen_fits":len(templates)*8*4,"confirm_fits_max":len(templates)*2*6*3}))


def run(output, models):
    from kd.benchmark_execution import execution_policy, supervise, case_lock
    from kd.benchmark_resources import slot_for_model
    protocol=json.loads((output/"protocol.json").read_text())
    if set(models) != set(protocol["templates"]):
        raise ValueError("Run models must match the prepared protocol scope")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=protocol["script_sha256"]:
        raise ValueError("Calibration script changed after protocol creation")
    for relative, expected in protocol.get("method_asset_sha256", {}).items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Method asset changed: {relative}")
    for fixture in protocol["fixtures"].values():
        if hashlib.sha256(Path(fixture["path"]).read_bytes()).hexdigest()!=fixture["sha256"]:
            raise ValueError("Development asset changed")

    def trial(model,index,fixture,seed,stage):
        case=copy.deepcopy(protocol["templates"][model])
        case["model_params"].update(protocol["candidate_changes"][model][index])
        if model in {"dscv", "spr"}:
            # train(n_epochs=...) overrides constructor n_iterations in this adapter.
            case["run_params"]["dscv_epochs"] = case["model_params"]["n_iterations"]
        slot=slot_for_model(model)
        job={"case":case,"model":model,"config_index":index,"fixture":fixture,"seed":seed,"stage":stage,
             "fixture_path":protocol["fixtures"][fixture]["path"],
             "reference_scoring_only":protocol["fixtures"][fixture]["reference_scoring_only"],
             "policy":execution_policy(protocol[stage]["seconds"],setup_timeout=120,score_timeout=90,
                        resource_policy=protocol["resources"][slot])}
        directory=output/"trials"/digest(job)
        directory.mkdir(parents=True,exist_ok=True)
        terminal=directory/"result.json"
        with case_lock(directory):
            if terminal.exists(): return json.loads(terminal.read_text())
            if (directory/"worker.json").exists():
                raise RuntimeError(f"Interrupted worker requires explicit recovery: {directory}")
            write(directory/"job.json",job)
            outcome=supervise([sys.executable,str(Path(__file__).resolve()),"--worker",str(directory/"job.json")],
                    cwd=directory,log_path=directory/"run.log",phase_path=directory/"phase.json",
                    policy=job["policy"],device=case["device"],model=model)
            if outcome["resource_limit"] or outcome["timeout_phase"] or outcome["returncode"]:
                result={"status":"resource_limit" if outcome["resource_limit"] else
                        "timeout" if outcome["timeout_phase"] else "error"}
            elif (directory/"worker_result.json").exists():
                result=json.loads((directory/"worker_result.json").read_text())
            else: result={"status":"error","error":"Missing worker result"}
            result.update(model=model,config_index=index,fixture=fixture,seed=seed,stage=stage,
                          supervision=outcome,trial_id=directory.name)
            write(terminal,result)
            print(f"{model} {stage} c{index} {fixture} s{seed}: {result['status']} "
                  f"{result.get('selection',{}).get('nrmse')}",flush=True)
            return result

    def ranking(rows):
        ranks=[]
        for index in sorted({r["config_index"] for r in rows}):
            selected=[r for r in rows if r["config_index"]==index]
            valid=[r for r in selected if r["status"]=="ok" and r.get("selection")]
            ranks.append({"config_index":index,"ok":len(valid),"total":len(selected),
                          "loss":sum(r["selection"]["selection_loss"] if r in valid else 6 for r in selected)/len(selected)})
        return sorted(ranks,key=lambda r:(r["total"]-r["ok"],r["loss"]))

    def slot_queue(slot):
        for model in [m for m in models if slot_for_model(m)==slot]:
            rows=[]
            for stage in ("screen","confirm"):
                indices=list(range(8)) if stage=="screen" else [r["config_index"] for r in ranking(rows)[:2]]
                for index in indices:
                    for fixture in protocol[stage]["fixtures"]:
                        for seed in protocol[stage]["seeds"]:
                            rows.append(trial(model,index,fixture,seed,stage))
                            write(output/(model+"_progress.json"),{"stage":stage,"completed":len(rows),
                                  "status_counts":{s:sum(r["status"]==s for r in rows) for s in {r["status"] for r in rows}}})
                current=[r for r in rows if r["stage"]==stage]
                ranks=ranking(current)
                write(output/(model+"_"+stage+"_ranking.json"),ranks)
                if not any(r["ok"] for r in ranks):
                    write(output/(model+"_recommendation.json"),{"status":"blocked_no_valid_candidate",
                          "formal_run_ready":False,"ranking":ranks})
                    break
                if stage=="confirm":
                    best=ranks[0]
                    write(output/(model+"_recommendation.json"),{"status":"development_candidate",
                          "formal_run_ready":False,"best":best,"ranking":ranks,
                          "parameters":{**protocol["templates"][model]["model_params"],
                                        **protocol["candidate_changes"][model][best["config_index"]]}})
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(slot_queue,slot) for slot in ("cpu","gpu")]
        for future in futures: future.result()
    write(output/"completed.json",{"models":models,"formal_run_ready":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--worker",type=Path)
    parser.add_argument("--models",nargs="+",choices=METHODS,default=list(METHODS))
    args=parser.parse_args()
    if args.worker: worker(args.worker)
    elif args.prepare: prepare(args.output_dir.resolve(), args.models)
    else: run(args.output_dir.resolve(),args.models)
