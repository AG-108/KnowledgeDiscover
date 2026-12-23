import copy
import math

import pytest

from kd.benchmark_timing import finalize_timing
import run_benchmark as benchmark


def test_algorithm_runtime_never_contains_scoring_or_setup():
    row=dict(runtime=2000.,fit_seconds=13.,score_seconds=1766.,setup_seconds=5.,worker_elapsed_seconds=1784.)
    finalize_timing(row)
    assert row["runtime"] == 13.
    assert row["score_seconds"] == 1766.
    assert row["end_to_end_wall_seconds"] == 1784.
    assert finalize_timing(copy.deepcopy(row)) == row


@pytest.mark.parametrize("fit",[None,float("nan"),float("inf"),-1,True])
def test_missing_fit_is_never_inferred_from_inclusive_runtime(fit):
    row=dict(runtime=123.,fit_seconds=fit,score_seconds=100.)
    assert finalize_timing(row)["runtime"] is None


def test_aggregate_separates_old_inclusive_and_new_fit_only():
    old=dict(model="sindy",task="ode",name="old",status="ok",runtime=100.)
    new=finalize_timing(dict(old,name="new",fit_seconds=2.,score_seconds=90.,setup_seconds=8.))
    rows=benchmark.aggregate_results([old,new])
    groups=[r for r in rows if r["model"] == "sindy"]
    assert len(groups) == 2
    fresh=next(r for r in groups if r["runtime_semantics"] == "fit_search_wall_only")
    assert fresh["runtime_total_seconds"] == 2.
    assert fresh["score_seconds_total"] == 90.
    assert fresh["runtime_measured_rows"] == 1
