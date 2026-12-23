"""Actual subprocess boundaries, no model fitting or formal rescore."""
import json
import os
from pathlib import Path
import signal
import sys

import pytest

from kd.evaluation.expression import expression_metrics
from kd.evaluation import expression_guard as guard


@pytest.mark.parametrize("found,truth,names", [
    ("x+x","2*x",["x"]), ("2*x","3*x",["x"]),
    ("sin(x)**2+cos(x)**2","1",["x"]),
    ("-2.6*x/(2*x+0.9)","-1.3*x/(x+0.45)",["x"]),
])
def test_completed_fields_match_legacy_without_tolerance_change(found,truth,names):
    old=expression_metrics(found,truth,names)
    new=guard.expression_metrics_guarded(found,truth,names)
    assert {key:new[key] for key in old}==old
    assert new["algebraic_evaluator_status"]=="evaluated"


def test_missing_reference_does_not_start_a_child(monkeypatch):
    def forbidden():raise AssertionError("No child needed")
    monkeypatch.setattr(guard,"_worker_command",forbidden)
    result=guard.expression_metrics_guarded("x",None,["x"])
    assert result["algebraic_exact_recovery"] is None
    assert result["algebraic_evaluator_status"]=="not_applicable"


def child(monkeypatch,source):
    monkeypatch.setattr(guard,"_worker_command",lambda:[sys.executable,"-B","-c",source])


def assert_primary_symbolic_fields_preserved(result):
    old=expression_metrics("2*x","3*x",["x"],evaluate_algebraic=False)
    for key in old:assert result[key]==old[key]
    assert result["algebraic_exact_recovery"] is None
    assert result["structural_recovery"]==1 and result["coefficient_error"]>0
    assert result["symbolic_evaluation_status"]=="partial"


def test_timeout_is_unknown_and_owned_child_is_reaped(monkeypatch,tmp_path):
    marker=tmp_path/'pid'
    child(monkeypatch,f"import os,time;open({str(marker)!r},'w').write(str(os.getpid()));time.sleep(60)")
    result=guard.expression_metrics_guarded("2*x","3*x",["x"],algebraic_timeout=.3)
    assert result["algebraic_evaluator_status"]=="timeout"
    assert_primary_symbolic_fields_preserved(result)
    pid=int(marker.read_text())
    with pytest.raises(ProcessLookupError):os.kill(pid,0)


def test_child_segfault_does_not_kill_parent_or_erase_fields(monkeypatch):
    child(monkeypatch,"import os,signal,resource;resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.kill(os.getpid(),signal.SIGSEGV)")
    result=guard.expression_metrics_guarded("2*x","3*x",["x"])
    assert result["algebraic_evaluator_status"]=="worker_error"
    assert result["algebraic_evaluator_returncode"]==-signal.SIGSEGV
    assert_primary_symbolic_fields_preserved(result)


@pytest.mark.parametrize("payload", ["not json",json.dumps({"algebraic_exact_recovery":True,"status":"evaluated"}),json.dumps({"algebraic_exact_recovery":0,"status":"timeout"}),json.dumps({"algebraic_exact_recovery":None,"status":"evaluated"})])
def test_malformed_result_does_not_become_a_false_zero(monkeypatch,payload):
    child(monkeypatch,f"print({payload!r})")
    result=guard.expression_metrics_guarded("2*x","3*x",["x"])
    assert result["algebraic_evaluator_status"]=="invalid_worker_result"
    assert_primary_symbolic_fields_preserved(result)


@pytest.mark.parametrize("seconds", [0,-1,float('inf'),float('nan'),True])
def test_invalid_budget_rejected(seconds):
    with pytest.raises(ValueError):guard.expression_metrics_guarded("x","x",["x"],algebraic_timeout=seconds)


def test_worker_imports_its_sibling_source_from_a_different_cwd(monkeypatch,tmp_path):
    monkeypatch.chdir(tmp_path)
    result=guard.expression_metrics_guarded("x+x","2*x",["x"])
    assert result["algebraic_exact_recovery"]==1


def test_worker_start_failure_keeps_existing_symbolic_fields(monkeypatch,tmp_path):
    monkeypatch.setattr(guard,"_worker_command",lambda:[str(tmp_path/'no_such_worker')])
    result=guard.expression_metrics_guarded("2*x","3*x",["x"])
    assert result["algebraic_evaluator_status"]=="worker_start_error"
    assert_primary_symbolic_fields_preserved(result)


def test_unparsed_expression_keeps_unknown_algebraic_score():
    result=guard.expression_metrics_guarded("x; forbidden", "x", ["x"])
    assert result["algebraic_evaluator_status"]=="unparsed"
    assert result["algebraic_exact_recovery"] is None
    assert result["symbolic_evaluation_status"]=="partial"


def test_invalid_child_output_encoding_does_not_crash_parent(monkeypatch):
    child(monkeypatch,"import sys;sys.stdout.buffer.write(bytes([255]))")
    result=guard.expression_metrics_guarded("2*x","3*x",["x"])
    assert result["algebraic_evaluator_status"]=="invalid_worker_result"
    assert_primary_symbolic_fields_preserved(result)
