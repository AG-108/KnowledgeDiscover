"""Scientific contracts for generated SR development selection."""
import numpy as np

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
