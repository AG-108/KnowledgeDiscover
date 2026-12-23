import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import run_benchmark as runner
from kd import benchmark_differentiation as diff
from kd.benchmark_noise import array_hash
from kd.dataset import GridPDEDataset
from kd.dataset._ode_core import generate_ode_core


def analytic_grid(boundary="periodic"):
    x = np.linspace(0, 2 * np.pi, 24, endpoint=False) if boundary == "periodic" else np.linspace(0, np.pi, 17)
    t = np.linspace(0.0, 1.0, 19)
    u = np.sin(2 * x[:, None]) * np.exp(-4 * t[None, :])
    if boundary != "periodic":
        u[[0, -1]] = 0.0
    domain = {"x": (float(x[0]), float(x[-1])), "t": (0.0, 1.0)}
    return GridPDEDataset("burgers", None, domain, 1.0, x=x, t=t, usol=u, legacy=True)


@pytest.mark.parametrize("boundary", ["periodic", "dirichlet_zero"])
def test_reference_spectral_derivatives_match_analytic_solution(boundary):
    grid = analytic_grid(boundary)
    reference = diff.reference_pde(grid, boundary, "u_xx", max_order=9)
    for order in (1, 2, 3, 5, 9):
        target = 2**order * np.sin(2 * grid.x[:, None] + order * np.pi / 2) * np.exp(-4 * grid.t)
        np.testing.assert_allclose(reference.values["u_" + "x" * order], target, atol=1e-4, rtol=1e-7)
    np.testing.assert_allclose(reference.values["u_t"], -4 * grid.usol, atol=1e-10, rtol=1e-10)
    assert runner.pde_equation_residual("u_t = u_xx", grid, derivatives=reference)["equation_residual_mse"] == 0
    with pytest.raises(ValueError, match="different PDE grid"):
        reference.for_grid(grid.x + 0.01, grid.t)


def test_reference_fft_keeps_nyquist_even_derivative_and_zeroes_odd():
    x = np.arange(16, dtype=float)
    u = np.broadcast_to((-1.0)**x[:, None], (16, 4))
    values = diff.reference_spatial(x, u, "periodic")
    assert np.array_equal(values["u_x"], np.zeros_like(u))
    assert np.array_equal(values["u_xxx"], np.zeros_like(u))
    np.testing.assert_allclose(values["u_xx"], -np.pi**2 * u)


def test_ode_view_only_selects_training_label(tmp_path, monkeypatch):
    dataset = generate_ode_core("damped_oscillator", seed=0, n_points=29)
    case = {"task": "ode", "dataset": "ode_core_damped_oscillator", "seed": 0,
            "run_params": {"test_size": 0.2, "max_train_samples": None}}
    original = list(runner.regression_problems(dataset, case))
    train, test = runner.split_indices(dataset.n_traj, 0.2, 0)
    exact = diff.exact_ode_labels(dataset, train)
    X = np.column_stack([original[0]["X_train"][:, 0], original[0]["X_train"][:, 1]])
    np.testing.assert_allclose(exact, np.column_stack((X[:, 1], -0.26 * X[:, 1] - 1.69 * X[:, 0])))
    arrays, rows = {}, []
    for idx, row in enumerate(original):
        rows.append({key: value for key, value in row.items() if key not in diff.ARRAY_KEYS})
        arrays.update({f"{key}_{idx}": row[key] for key in diff.ARRAY_KEYS})
        arrays[f"exact_y_train_{idx}"] = exact[:, idx]
    spec = diff.write_observation_view(tmp_path / "input_views", case, "clean", arrays, {"problems": rows},
                                       ["X_test_0", "y_test_0", "y_test_1"])
    monkeypatch.setattr(runner, "ROOT", tmp_path / "source")
    for channel in ("exact", "numeric"):
        current = {**case, diff.INTERVENTION: {**spec, "channel": channel, "observation_fraction": 0.0}}
        result = list(runner._case_problems(None, current))
        for idx, row in enumerate(result):
            keys = ("X_train", "X_test", "y_test")
            assert all(array_hash(row[key]) == array_hash(original[idx][key]) for key in keys)
            expected = exact[:, idx] if channel == "exact" else original[idx]["y_train"]
            assert array_hash(row["y_train"]) == array_hash(expected)
    with (tmp_path / "input_views" / spec["file"]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="file SHA256 mismatch"):
        list(runner._case_problems(None, current))


def test_pdefind_external_derivatives_preserve_stencil_mask_and_observations():
    from kd.model.kd_pdefind import PDEFindModel
    from kd.model.pde_library import grid_problem

    clean = analytic_grid()
    reference = diff.reference_pde(clean, "periodic", "u_xx")
    observed = clean.usol + 0.05 * np.cos(clean.x[:, None] + clean.t)
    noisy = GridPDEDataset("burgers", None, clean.domain, 1.0,
                           x=clean.x, t=clean.t, usol=observed, legacy=True)
    numeric, _, numeric_names = grid_problem(noisy, stencil=9)
    design, labels, names = grid_problem(noisy, stencil=9, derivatives=reference)
    assert names == numeric_names and design.shape == numeric.shape
    assert array_hash(design[:, names.index("u")]) == array_hash(observed[4:-4, 4:-4].ravel())
    assert array_hash(labels) == array_hash(reference.values["u_t"][4:-4, 4:-4].ravel())
    model = PDEFindModel(solver="stridge", stencil=9)
    model.fit(noisy, derivatives=reference)
    assert model.n_train_ == design.shape[0]


def test_sga_injects_cropped_context_and_nested_derivative(monkeypatch):
    from kd.model.kd_sga import KD_SGA
    from kd.model.sga.sgapde import pde
    from kd.model.sga.sgapde.PDE_find import Diff2

    grid = analytic_grid()
    reference = diff.reference_pde(grid, "periodic", "u_xx", max_order=9)
    model = KD_SGA(division_mode="strict", delete_edges=True)

    class InspectSolver:
        def __init__(self, config):
            self.config = config

        def run(self, context):
            rows = slice(int(grid.x.size * .1), int(grid.x.size * .9))
            assert array_hash(context.u) == array_hash(grid.usol[rows])
            assert array_hash(context.ut) == array_hash(reference.values["u_t"][rows])
            def leaf(name, values):
                return SimpleNamespace(name=name, child_num=0, var=values, cache=values)

            def derivative():
                return SimpleNamespace(name="d^2", child_num=2, child_st=0, var=Diff2, cache=Diff2)

            tree = [[derivative()], [derivative(), leaf("x", context.x)],
                    [leaf("ux", context.ux), leaf("x", context.x)]]
            def capture(design, target, *_):
                np.testing.assert_allclose(design[:, -1], reference.values["u_xxxxx"][rows].ravel(), atol=1e-12)
                assert array_hash(target) == array_hash(context.ut.reshape(-1, 1))
                return np.zeros((design.shape[1], 1)), 0.0, 0.0, 0.0

            monkeypatch.setattr(pde, "Train", capture)
            pde.evaluate_mse([SimpleNamespace(tree=tree)], context, is_term=True)
            self.best_equation_ = SimpleNamespace(elements=[])
            return SimpleNamespace(elements=[]), 0.0

    monkeypatch.setattr("kd.model.sga.adapter.fitted_rhs", lambda *_: "u_t = u_xx")
    model.fit_dataset(grid, derivatives=reference, solver_cls=InspectSolver)


def test_discover_reference_composite_uses_noisy_zeroth_order(monkeypatch):
    from kd.model.discover.adapter import DSCVRegularAdapter
    from kd.model.discover.functions import create_tokens
    from kd.model.discover.stridge import unsafe_execute
    from kd.model.kd_dscv import KD_DSCV, Program

    grid = analytic_grid()
    reference = diff.reference_pde(grid, "periodic", "u_xx")
    observed = grid.usol + 0.2
    noisy = GridPDEDataset("burgers", None, grid.domain, 1.0,
                           x=grid.x, t=grid.t, usol=observed, legacy=True)
    data = DSCVRegularAdapter(noisy, derivatives=reference).get_data()
    assert array_hash(data["u"]) == array_hash(observed)
    assert array_hash(data["ut"]) == array_hash(reference.values["u_t"])
    tokens = {token.name: token for token in create_tokens(1, ["diff2", "n3"], False, task_type="pde")}
    prefix = [tokens[name] for name in ("diff2", "n3", "u1", "x1")]
    monkeypatch.setattr(KD_DSCV, "setup", KD_DSCV.set_task)
    model = KD_DSCV(out_path=None, binary_operators=["diff2"], unary_operators=["n3"])
    model.import_dataset(noisy, derivatives=reference)
    result, invalid, _, _ = Program.execute_function(prefix, [data["u"]], data["X"])
    assert not invalid
    ux, uxx = (reference.values[key] for key in ("u_x", "u_xx"))
    np.testing.assert_allclose(result, 6 * observed * ux**2 + 3 * observed**2 * uxx)
    model.import_dataset(noisy)
    assert Program.execute_function is unsafe_execute


NATIVE_PROBE = """
import json
import numpy as np
import run_benchmark as runner
from kd.benchmark_noise import array_hash
from kd.dataset import GridPDEDataset
from kd.dataset._ode_core import generate_ode_core
from kd.model.discover.adapter import DSCVRegularAdapter
from kd.model.discover.functions import create_tokens
from kd.model.discover.stridge import unsafe_execute
from kd.model.kd_pdefind import PDEFindModel
from kd.model.pde_library import grid_problem
from kd.model.sga.sgapde.context import ProblemContext
from kd.model.sga.sgapde.config import SolverConfig
from kd.model.sga.sgapde.pde import PDE, evaluate_mse

x = np.linspace(-1, 1, 21)
t = np.linspace(0, 1, 17)
u = np.sin(3 * x[:, None] - t) * np.exp(-t)
grid = GridPDEDataset("burgers", None, {"x": (-1, 1), "t": (0, 1)}, .1, x=x, t=t, usol=u, legacy=True)
theta, target, names = grid_problem(grid, stencil=9)
model = PDEFindModel(solver="stridge", stencil=9)
model.fit(grid)
sga = ProblemContext(SolverConfig("burgers", u_data=u, x_data=x, t_data=t, division_mode="strict"))
candidate = PDE(sga, depth=5, max_width=3, p_var=.5)
sga_score, sga_coef = evaluate_mse(candidate, sga)
data = DSCVRegularAdapter(grid).get_data()
tokens = {token.name: token for token in create_tokens(1, ["diff2", "n3"], False, task_type="pde")}
dscv = unsafe_execute([tokens[name] for name in ("diff2", "n3", "u1", "x1")], [data["u"]], data["X"])[0]
ode = runner.regression_problems(generate_ode_core("damped_oscillator", seed=0, n_points=29), {
    "task": "ode", "dataset": "ode_core_damped_oscillator", "seed": 0,
    "run_params": {"test_size": .2, "max_train_samples": None},
})
value = [names, candidate.visualize(), array_hash(np.asarray(sga_score)), *map(array_hash, (
    theta, target, model.coefficients(), sga.ut, sga.default_terms, np.asarray(sga_coef), data["ut"], dscv,
))]
for row in ode:
    value.extend(array_hash(row[k]) for k in ("X_train", "y_train", "X_test", "y_test"))
print("DIFF_DEFAULT_BYTES=" + json.dumps(value))
"""


def test_numeric_default_bytes_match_frozen_source(tmp_path):
    baseline = os.environ.get("KD_DIFFERENTIATION_FROZEN_SOURCE")
    if not baseline:
        pytest.skip("Read-only frozen source comparison runs on the experimental container")
    candidate = Path(runner.__file__).resolve().parent
    captures = []
    for source in (baseline, candidate):
        env = {**os.environ, "PYTHONPATH": str(source)}
        output = subprocess.run([sys.executable, "-B", "-c", NATIVE_PROBE], env=env, cwd=tmp_path,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        record, = [line for line in output.stdout.splitlines() if line.startswith("DIFF_DEFAULT_BYTES=")]
        captures.append(json.loads(record.split("=", 1)[1]))
    assert captures[0] == captures[1]


def test_cloud_proposed_views_match_noise_five_percent():
    evidence = os.environ.get("KD_DIFFERENTIATION_EVIDENCE")
    if not evidence:
        pytest.skip("Requires the cloud read-only comparison to the frozen Noise experiment")
    root = Path(evidence)
    views = json.loads((root / "input_views_manifest.proposed.json").read_bytes())
    cases = json.loads((root / "scope_cases.proposed.json").read_bytes())
    noise = [view for view in views if view["level"] == "noise5"]
    assert len(noise) == 11
    for view in noise:
        assert len(view["noise_evidence"]) == 3
        assert all(item["fraction"] == 0.05 and len(item["input_hash"]) == 64
                   for item in view["noise_evidence"].values())
        matched = [case for case in cases if case["dataset"] == view["dataset"]
                   and case[diff.INTERVENTION]["level"] == "noise5"]
        assert len(matched) == 6
        assert {case[diff.INTERVENTION]["sha256"] for case in matched} == {view["sha256"]}
        if view["task"] == "ode":
            exact = next(case for case in matched if case[diff.INTERVENTION]["channel"] == "exact")
            numeric = next(case for case in matched if case[diff.INTERVENTION]["channel"] == "numeric")
            for a, b in zip(diff.regression_from_view(root / "input_views", exact),
                            diff.regression_from_view(root / "input_views", numeric)):
                assert all(array_hash(a[key]) == array_hash(b[key]) for key in ("X_train", "X_test", "y_test"))
        else:
            spec = next(case for case in matched if case[diff.INTERVENTION]["channel"] == "exact")
            train, _, _, _, _ = diff.pde_from_view(root / "input_views", spec)
            proof = next(iter(view["noise_evidence"].values()))
            assert array_hash(train.usol) == proof["noisy_observations_sha256"]
