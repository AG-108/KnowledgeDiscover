"""Scientific contracts for generated SR development selection."""

import numpy as np
import pytest

from scripts.calibrate_sr_development import generated_problem, rank_candidates


def test_generated_holdout_is_reproducible_and_disjoint():
    first = generated_problem("rational", 71821)
    again = generated_problem("rational", 71821)
    other = generated_problem("rational", 71822)
    assert np.array_equal(first["X_train"], again["X_train"])
    assert np.array_equal(first["y_test"], again["y_test"])
    assert not np.array_equal(first["X_train"], other["X_train"])
    assert not set(map(tuple, first["X_train"])) & set(map(tuple, first["X_test"]))
    assert np.isfinite(first["y_train"]).all() and np.isfinite(first["y_test"]).all()


def test_missing_and_nonfinite_predictions_cannot_win_selection():
    rows = [dict(config_index=1, status="ok", test_nrmse=1e-12, expression_complexity=1),
            dict(config_index=2, status="ok", test_nrmse=.1, expression_complexity=1),
            dict(config_index=2, status="ok", test_nrmse=.1, expression_complexity=1),
            dict(config_index=3, status="ok", test_nrmse=float("nan"), expression_complexity=1)]
    rank = rank_candidates(rows, 2)
    assert [r["config_index"] for r in rank] == [2, 1, 3]
    assert rank[1]["failures"] == 1
    assert rank[2]["failures"] == 2


@pytest.mark.parametrize(
    "limit, phase, code, expected",
    [
        ("memory", "fit", 1, "resource_limit"),
        (None, "fit", 1, "timeout"),
        (None, None, 1, "error"),
        (None, None, 0, "ok"),
    ],
)
def test_calibration_preserves_supervision_and_never_refits_sealed_trials(
    tmp_path, monkeypatch, limit, phase, code, expected
):
    import kd.benchmark_execution as execution
    from scripts._calibration import run_trial, write

    job = dict(model="gplearn", stage="screen", policy={"timeout": 10})
    outcome = dict(resource_limit=limit, timeout_phase=phase, returncode=code)
    directory = tmp_path / "trial"

    def supervise(command, **kwargs):
        assert command[-2:] == ["--worker", str(directory / "job.json")]
        assert kwargs["policy"] == job["policy"]
        write(directory / "worker_result.json", {"status": "ok"})
        return outcome

    monkeypatch.setattr(execution, "supervise", supervise)
    result = run_trial(directory, __file__, job, "cpu", {"seed": 2})
    assert result["status"] == expected
    assert result["supervision"] == outcome
    assert result["seed"] == 2
    monkeypatch.setattr(execution, "supervise", lambda *a, **kw: pytest.fail("repeat trial"))
    assert run_trial(directory, __file__, job, "cpu", {"seed": 2}) == result

    interrupted = tmp_path / "interrupted"
    write(interrupted / "worker.json", {"pid": 1})
    with pytest.raises(RuntimeError, match="Interrupted worker"):
        run_trial(interrupted, __file__, job, "cpu", {"seed": 3})
