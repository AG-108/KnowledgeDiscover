"""Frozen-input reconstruction and PIC reuse must respect observation noise."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kd.benchmark_noise import regression_evidence

spec = importlib.util.spec_from_file_location("posthoc_ic", Path(__file__).parents[1] / "scripts/score_information_criteria_posthoc.py")
posthoc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(posthoc)


def test_noise_guard_rejects_changed_observations_and_preserves_test():
    case = {"task": "sr", "dataset": "Constant-1", "seed": 0,
            "noise_intervention": {"version": "training-observation-gaussian-v1", "fraction": .05}}
    X = np.arange(20.).reshape(10, 2)
    y = np.arange(10.)[:, None]
    test = y.copy()
    observed, evidence = regression_evidence(X, y, X, test, case)
    assert np.array_equal(test, y) and not np.array_equal(observed, y)
    case["noise_intervention"]["expected_input_hash"] = evidence["input_hash"]
    assert regression_evidence(X, y, X, test, case)[1] == evidence
    with pytest.raises(ValueError, match="hash differs"):
        regression_evidence(X, y + .001, X, test, case)


def test_noise_case_requires_exact_frozen_protocol():
    cache = posthoc.CaseCache()
    case = {"name": "noise", "noise_intervention": {"fraction": .01}}
    with pytest.raises(ValueError, match="exact frozen case"):
        cache.verify_case(case)
    cache.frozen_cases["noise"] = copy.deepcopy(case)
    cache.verify_case(case)
    case["noise_intervention"]["expected_input_hash"] = "bad"
    cache.frozen_cases["noise"] = copy.deepcopy(case)
    with pytest.raises(ValueError, match="input hash"):
        cache.verify_input(case, {})


def test_pic_memo_separates_noisy_views_and_reuses_equal_views(monkeypatch):
    calls = []
    monkeypatch.setattr(posthoc.rb, "pde_pic_candidate", lambda e: (("u",), (1.,)))
    def evaluate(row, train, case):
        calls.append(np.array(train.usol))
        row.update(pic=float(np.sum(train.usol)), pic_status="ok")
    monkeypatch.setattr(posthoc.rb, "_apply_physics_informed_pic", evaluate)
    case = {"dataset": "burgers", "seed": 0}
    row = {"name": "n", "target_id": "t", "expression": "u_t=u"}
    grid = SimpleNamespace(x=np.arange(4.), t=np.arange(3.), usol=np.ones((4, 3)))
    memo = {}
    first = posthoc.score_pic(row, case, grid, {"enabled": True}, memo)
    reused = posthoc.score_pic(row, case, copy.deepcopy(grid), {"enabled": True}, memo)
    grid.usol += .01
    other = posthoc.score_pic(row, case, grid, {"enabled": True}, memo)
    assert len(calls) == 2 and first["pic"] != other["pic"]
    assert not reused["pic_evaluation_executed"] and reused["pic_seconds_incremental"] == 0
    posthoc.score_pic(row, case, grid, {"enabled": True, "backend": {"nx": 12}}, memo)
    assert len(calls) == 3
