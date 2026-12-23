import numpy as np
import pytest

import run_benchmark as runner
from kd.benchmark_differentiation import write_observation_view
from kd.benchmark_resources import slot_policy, validate_host, worker_command, worker_environment
from kd.benchmark_sampling import load_view, ode_indices, pde_indices, sr_indices, write_view


@pytest.mark.parametrize("kind,local", [("input_views", "results/input_views"), ("assets", "kd/dataset")])
def test_input_directory_prefers_explicit_then_staged_then_local(tmp_path, monkeypatch, kind, local):
    from kd.benchmark_sampling import input_directory

    variable = "KD_BENCHMARK_" + kind.upper()
    monkeypatch.delenv(variable, raising=False)
    root = tmp_path / "source"
    (root / local).mkdir(parents=True)
    assert input_directory(root, kind) == root / local
    (tmp_path / kind).mkdir()
    assert input_directory(root, kind) == tmp_path / kind
    monkeypatch.setenv(variable, str(tmp_path / "absent"))
    assert input_directory(root, kind) == tmp_path / "absent"


def test_frozen_regression_checks_all_targets_before_yielding(monkeypatch):
    from kd.benchmark_noise import array_hash
    from kd.benchmark_sampling import ARRAY_KEYS

    rows = [dict(target=name, **{k: np.arange(3) + offset for k in ARRAY_KEYS})
            for offset, name in enumerate(("a", "b"))]
    hashes = {row["target"]: {k: array_hash(row[k]) for k in ARRAY_KEYS} for row in rows}
    monkeypatch.setattr(runner, "regression_problems", lambda *_: iter(rows))
    case = dict(task="ode", dataset="example", model="sindy", approved_input_sha256=hashes)
    assert list(runner._case_problems(None, case)) == rows
    rows[1]["y_test"][0] += 1
    with pytest.raises(ValueError, match="SHA256 mismatch for b .*y_test"):
        next(runner._case_problems(None, case))
    rows.pop()
    with pytest.raises(ValueError, match="targets differ"):
        list(runner._case_problems(None, case))
    # The earlier chromatography manifests stored the four hashes directly.
    case["approved_input_sha256"] = hashes["a"]
    assert list(runner._case_problems(None, case)) == rows
    del hashes["a"]["X_test"]
    with pytest.raises(ValueError):
        list(runner._case_problems(None, case))


def test_sampling_selection_controls():
    sr = [sr_indices(1000, level, "formula", 0) for level in [1, .5, .25, .1]]
    assert [len(ids) for ids in sr] == [1000, 500, 250, 100]
    assert all(set(small) < set(large) for large, small in zip(sr, sr[1:]))
    regular = ode_indices(241, "stride4", "system", "traj_1", 0)
    irregular = ode_indices(241, "irregular_match_stride4", "system", "traj_1", 0)
    assert len(regular) == len(irregular) == 61
    assert regular[0] == irregular[0] == 0 and regular[-1] == irregular[-1] == 240
    assert np.all(np.diff(irregular) > 0) and not np.array_equal(regular, irregular)
    pde = [pde_indices(160, level) for level in ("stride1", "stride2", "stride4")]
    assert [len(ids) for ids in pde] == [157, 79, 40]
    assert all(ids[-1] == 156 for ids in pde)


def test_saved_arrays_are_verified_and_never_silently_regenerated(tmp_path):
    case = dict(task="sr", dataset="example", seed=0)
    source = {"train": np.array([1., 4., 2.]), "test": np.array([3.])}
    spec = write_view(tmp_path, case, .5, source, {"instance": "example"}, ("test",))
    case["sampling_intervention"] = spec
    actual, info = load_view(tmp_path, case)
    assert info == {"instance": "example"}
    for key in source:
        assert actual[key].tobytes() == source[key].tobytes()
    with pytest.raises(ValueError, match="identity"):
        load_view(tmp_path, {**case, "seed": 1})
    with (tmp_path / spec["file"]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        load_view(tmp_path, case)


def test_unpinned_slot_retains_limits_and_native_thread_counts():
    slot = slot_policy("cpu", bind_affinity=False)
    validate_host(slot)
    assert slot["cpu_affinity"] is None
    assert worker_command(["python", "worker.py"], slot) == ["python", "worker.py"]
    assert slot["memory_limit_mb"] * 1024**2 == 28_000_000_000
    assert worker_environment(slot, {}, model="sindy")["OPENBLAS_NUM_THREADS"] == "4"
    assert worker_environment(slot, {}, model="gplearn")["OPENBLAS_NUM_THREADS"] == "1"


def _field_case(root, batch, *, mismatch=False):
    case = dict(name=f"burgers-{batch}", task="pde", model="pdefind", dataset="burgers",
                seed=0, profile="smoke", device="cpu", source="catalog", dataset_params={},
                model_params={}, run_params={"test_size": .2}, batch=batch, beyond_library_intervention={})
    x, t = np.linspace(0, 1, 21), np.linspace(0, 1, 20)
    u = np.sin(x[:, None] - t + batch)
    arrays = dict(x=x, t=t, u=u, train_t=t[:16], train_u=u[:, :16],
                  test_t=t[15:], test_u=u[:, 15:] + int(mismatch))
    info = dict(equation_name="burgers", instance="burgers", epi=.1, attributes={},
                replication={"index": batch, "fit_seed": 0}, split_index=16,
                rhs=runner.PDE_REFERENCE_RHS["burgers"])
    stage = root / f"stage{batch}"
    spec = write_observation_view(stage, case, "clean", arrays, info, ["x", "test_u", "test_t"])
    filename = spec["file"].replace("__s0__", f"__r{batch}__")
    (stage / spec["file"]).rename(root / filename)
    case["clean_field"] = {**spec, "file": filename, "replicate": batch}
    return case


def test_clean_fields_are_separate_in_loader_compatibility_and_posthoc(tmp_path, monkeypatch):
    from scripts.score_information_criteria_posthoc import CaseCache

    monkeypatch.setenv("KD_BENCHMARK_INPUT_VIEWS", str(tmp_path))
    a, b = [_field_case(tmp_path, i) for i in (0, 1)]
    b["approved_input_sha256"] = {"PDE": b["clean_field"]["sha256"]}
    cache = CaseCache()
    for i, case in enumerate((a, b)):
        (name, grid), = runner._load_instances(case)
        assert name == "burgers"
        np.testing.assert_array_equal(grid.usol, np.sin(grid.x[:, None] - grid.t + i))
        train, test = cache.pde_views_for(case)
        np.testing.assert_array_equal(train.usol, grid.usol[:, :16])
        np.testing.assert_array_equal(test.usol, grid.usol[:, 15:])
    with pytest.raises(ValueError, match="verified clean_field"):
        runner.run_pde(grid, a)
    (tmp_path / b["clean_field"]["file"]).unlink()
    with pytest.raises(FileNotFoundError):
        list(runner._load_instances(b))
    report = runner.check_compatibility([a, b], mode="full", check_runtime=False)
    assert {r["case"]: r["load_status"] for r in report["pairs"]} == {
        a["name"]: "ok", b["name"]: "missing_asset",
    }


def test_clean_field_rejects_unverified_conditions_and_split(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path / "source")
    monkeypatch.delenv("KD_BENCHMARK_INPUT_VIEWS", raising=False)
    case = _field_case(tmp_path / "input_views", 0)
    spec = case["clean_field"]
    for changes in ({"clean_field": {}}, {"batch": 1}, {"clean_field": {**spec, "level": "noise5"}},
                    {"clean_field": {**spec, "replicate": 1}, "batch": 1},
                    {"sampling_intervention": spec}, {"approved_input_sha256": {"PDE": "other"}},
                    {"run_params": {"test_size": .4}}, {"clean_field": {**spec, "file": "../other"}}):
        with pytest.raises(ValueError):
            list(runner._load_instances({**case, **changes}))
    with pytest.raises(ValueError, match="block mismatch"):
        list(runner._load_instances(_field_case(tmp_path / "input_views", 1, mismatch=True)))
    del case["clean_field"]
    with pytest.raises(ValueError, match="clean_field"):
        list(runner._load_instances(case))


def test_sampling_uses_explicit_directory_for_loader_and_problem(tmp_path, monkeypatch):
    case = dict(task="sr", dataset="example", seed=0)
    arrays = {k + "_0": np.array([v]) for v, k in enumerate(("X_train", "y_train", "X_test", "y_test"))}
    info = {"instance": "example", "problems": [{"metadata": {}}]}
    case["sampling_intervention"] = write_view(tmp_path, case, .5, arrays, info, ["y_test_0"])
    monkeypatch.setenv("KD_BENCHMARK_INPUT_VIEWS", str(tmp_path))
    assert list(runner._load_instances(case)) == [("example", None)]
    problem, = runner._case_problems(None, case)
    np.testing.assert_array_equal(problem["y_test"], arrays["y_test_0"])
    monkeypatch.setenv("KD_BENCHMARK_INPUT_VIEWS", "relative")
    with pytest.raises(ValueError, match="absolute path"):
        list(runner._load_instances(case))


def test_hcg_failures_preserve_the_declared_instance_and_targets(tmp_path, monkeypatch):
    import kd.benchmark_hcg as hcg

    monkeypatch.setenv("KD_BENCHMARK_ASSETS", str(tmp_path))
    calls = []

    def missing(name, root, instance):
        calls.append((root, instance))
        raise FileNotFoundError(name)

    monkeypatch.setattr(hcg, "load_instances", missing)

    def case(name, instance, targets):
        return dict(name=instance, dataset=name, model="gplearn", task="ode" if name == "ball_drop" else "sr",
                    seed=0, profile="smoke", device="cpu", dataset_params={}, model_params={},
                    hcg_instance=instance, hcg_fold={"id": "holdout", "targets": targets})

    cases = [case("solid_hardening", "solid_hardening/" + label, ["stress"]) for label in ("A", "B")]
    cases.append(case("ball_drop", "ball_drop", ["d(h)/dt", "d(v)/dt"]))
    report = runner.check_compatibility(cases, mode="full", check_runtime=False)
    assert sorted(calls) == sorted((tmp_path, c["hcg_instance"]) for c in cases)
    assert sorted((r["instance"], r["target"]) for r in report["pairs"]) == sorted(
        (c["hcg_instance"], target) for c in cases for target in c["hcg_fold"]["targets"])
