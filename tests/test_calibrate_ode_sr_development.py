"""Protocol invariants for CPU symbolic-regression ODE selection."""

import hashlib
import json
from pathlib import Path

import pytest

import scripts.calibrate_ode_sr_development as calibration
from scripts.calibrate_ode_sr_development import COMMON_GRAMMAR, METHODS, candidate_settings, seed_pairs


def test_candidate_grids_cover_all_cpu_sr_methods_with_control():
    assert set(METHODS) == {"gplearn", "pyoperon", "pysr", "sisso"}
    for method in METHODS:
        candidates = candidate_settings(method)
        assert len(candidates) == 8
        assert candidates[0]["label"] == "baseline_control"
        assert all("parameters" in candidate for candidate in candidates)


def test_candidate_settings_vary_task_relevant_search_controls():
    assert len({row["parameters"].get("population_size") for row in candidate_settings("gplearn")}) > 1
    assert len({row["parameters"].get("max_length") for row in candidate_settings("pyoperon")}) > 1
    assert len({row["parameters"].get("maxsize") for row in candidate_settings("pysr")}) > 1
    assert len({row["parameters"].get("max_rung") for row in candidate_settings("sisso")}) > 1


def test_shared_development_grammar_is_declared_for_each_adapter():
    assert COMMON_GRAMMAR == ("add", "sub", "mul", "div", "sin", "cos",
                              "exp", "log", "sqrt", "const")


def test_confirmation_seeds_are_paired_instead_of_cartesian_product():
    assert seed_pairs({"data_seeds": [61729, 61730, 61731],
                       "fit_seeds": [0, 1, 2]}) == [
        (61729, 0), (61730, 1), (61731, 2)
    ]


def test_seed_pairs_reject_mismatched_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        seed_pairs({"data_seeds": [61729, 61730], "fit_seeds": [0]})


@pytest.mark.parametrize("seconds", [0, -1])
def test_prepare_rejects_nonpositive_probe_budget(tmp_path, seconds):
    with pytest.raises(ValueError, match="probe_seconds must be positive"):
        calibration.prepare(tmp_path / "invalid", ["pysr"], probe_seconds=seconds)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("frozen_budget", [None, 60])
def test_probe_uses_frozen_budget_and_keeps_partial_rhs_gate(tmp_path, monkeypatch, frozen_budget):
    import kd.benchmark_execution as execution
    import kd.benchmark_identity as identity
    import kd.benchmark_resources as resources

    protocol = {
        "models": ["pysr"], "templates": {"pysr": {"model_params": {}}},
        "candidate_settings": {"pysr": [{"parameters": {}}]},
        "source_fingerprint": {"sha256": "test-source"},
        "script_sha256": hashlib.sha256(Path(calibration.__file__).read_bytes()).hexdigest(),
    }
    if frozen_budget is not None:
        protocol["probe"] = {"seconds": frozen_budget}
    calibration.write(tmp_path / "protocol.json", protocol)
    monkeypatch.setattr(identity, "source_fingerprint", lambda root: {"sha256": "test-source"})
    monkeypatch.setattr(calibration.os, "sched_getaffinity", lambda pid: set(range(4)), raising=False)
    monkeypatch.setattr(resources, "slot_policy", lambda *args, **kwargs: {})
    monkeypatch.setattr(execution, "execution_policy", lambda seconds, **kwargs: {"timeout": seconds})

    def supervise(command, **kwargs):
        job_path = Path(command[-1])
        job = json.loads(job_path.read_text())
        assert job["policy"]["timeout"] == (30 if frozen_budget is None else frozen_budget)
        calibration.write(job_path.parent / "worker_result.json", {
            "status": "partial", "targets": [{"status": "ok", "test_nrmse": 0.1},
                                               {"status": "error"}]})
        return {"returncode": 0, "resource_limit": None, "timeout_phase": None}

    monkeypatch.setattr(execution, "supervise", supervise)
    calibration.probe(tmp_path, ["pysr"])
    result = json.loads((tmp_path / "probe_summary.json").read_text())["checks"]["pysr"]
    assert result["status"] == "ok" and result["valid_rhs"] == 1
    assert result["probe_seconds"] == (30 if frozen_budget is None else frozen_budget)
    assert not (tmp_path / "trials").exists()


def test_controller_dispatches_and_audits_210_paired_jobs_without_refitting(tmp_path, monkeypatch):
    """Exercise the real run loop and audit; replace only fitting/resources."""
    import kd.benchmark_execution as execution
    import kd.benchmark_identity as identity
    import kd.benchmark_resources as resources

    models = ["gplearn", "pyoperon", "sisso"]
    systems = ["oscillator", "population", "chaotic", "brusselator", "rational_development"]
    protocol = {
        "models": models, "systems": systems,
        "templates": {model: {"model_params": {}} for model in models},
        "candidate_settings": {model: candidate_settings(model) for model in models},
        "screen": {"systems": systems, "data_seeds": [61729], "fit_seeds": [0], "seconds": 60},
        "confirm": {"systems": systems, "data_seeds": [61729, 61730, 61731],
                    "fit_seeds": [0, 1, 2], "seconds": 300, "top_k": 2},
        "source_fingerprint": {"sha256": "test-source"},
        "script_sha256": hashlib.sha256(Path(calibration.__file__).read_bytes()).hexdigest(),
    }
    calibration.write(tmp_path / "protocol.json", protocol)
    calibration.write(tmp_path / "probe_summary.json", {
        "checks": {model: {"status": "ok"} for model in models}})
    monkeypatch.setattr(identity, "source_fingerprint", lambda root: {"sha256": "test-source"})
    monkeypatch.setattr(calibration.os, "sched_getaffinity", lambda pid: set(range(4)), raising=False)
    monkeypatch.setattr(resources, "slot_policy", lambda *args, **kwargs: {})
    monkeypatch.setattr(execution, "execution_policy", lambda *args, **kwargs: {})
    dispatched = []
    target_counts = dict(zip(systems, [2, 2, 3, 2, 1]))

    def supervise(command, **kwargs):
        job_path = Path(command[-1])
        job = json.loads(job_path.read_text(encoding="utf-8"))
        dispatched.append((job["model"], job["stage"], job["candidate_index"],
                           job["system"], job["data_seed"], job["fit_seed"]))
        calibration.write(job_path.parent / "worker_result.json", {
            "status": "ok", "targets": [
                {"status": "ok", "test_nrmse": 0.01 * (job["candidate_index"] + 1), "complexity": 1}
                for _ in range(target_counts[job["system"]])]})
        return {"returncode": 0, "resource_limit": None, "timeout_phase": None}

    monkeypatch.setattr(execution, "supervise", supervise)
    calibration.run(tmp_path, models)
    expected = {
        (model, "screen", candidate, system, 61729, 0)
        for model in models for candidate in range(8) for system in systems
    } | {
        (model, "confirm", candidate, system, data_seed, fit_seed)
        for model in models for candidate in (0, 1) for system in systems
        for data_seed, fit_seed in [(61729, 0), (61730, 1), (61731, 2)]
    }
    assert len(dispatched) == len(set(dispatched)) == len(expected) == 210
    assert set(dispatched) == expected
    audit = json.loads((tmp_path / "completion_audit.json").read_text())
    assert audit["expected_jobs"] == audit["actual_jobs"] == 210
    assert audit["duplicates"] == 0
    assert audit["missing_tuples"] == audit["extra_tuples"] == audit["unfinished"] == []
    assert (tmp_path / "completed.json").is_file()
    before = {path: path.read_bytes() for path in (tmp_path / "trials").glob("*/result.json")}
    calibration.run(tmp_path, models)
    assert len(dispatched) == 210
    assert all(path.read_bytes() == content for path, content in before.items())

    # A malformed confirmation stage must fail before any screen is dispatched.
    protocol["confirm"]["fit_seeds"] = [0]
    calibration.write(tmp_path / "protocol.json", protocol)
    with pytest.raises(ValueError, match="equal lengths"):
        calibration.run(tmp_path, models)
    assert len(dispatched) == 210
