"""Coverage checks for the ODE SINDy development-candidate ranking."""

from scripts.calibrate_ode_sindy_development import rank_candidates


def test_rank_excludes_unrun_candidates_and_counts_missing_rhs_as_failure():
    candidates = [
        {"label": "control", "parameters": {}},
        {"label": "screened_candidate", "parameters": {}},
        {"label": "never_run", "parameters": {}},
    ]
    rows = [{
        "candidate_index": 1,
        "data_seed": 61729,
        "fit_seed": 0,
        "targets": [{
            "target": "x",
            "status": "ok",
            "test_nrmse": 0.1,
            "complexity": 1,
        }],
    }]

    ranking = rank_candidates(rows, candidates, ["oscillator"])

    assert [row["candidate_index"] for row in ranking] == [1]
    assert ranking[0]["expected_rhs"] == 2
    assert ranking[0]["ok_rhs"] == 1
    assert ranking[0]["failed_rhs"] == 1


def test_development_scoring_keeps_structure_without_symbolic_simplify(monkeypatch):
    import run_benchmark as runner
    import sympy
    from scripts.calibrate_ode_sindy_development import evaluate_development_problem

    def regress(problem, case):
        assert problem["ground_truth"] is None
        return {"expression": "1.25*x/(0.7+x)", "test_nrmse": 0.01}

    original_simplify = sympy.simplify

    def guarded_simplify(expression, *args, **kwargs):
        # Structure extraction may simplify constant exponents. Comparing the
        # discovered rational expression with the reference must be disabled.
        assert not expression.free_symbols
        return original_simplify(expression, *args, **kwargs)

    monkeypatch.setattr(runner, "run_regression", regress)
    monkeypatch.setattr(sympy, "simplify", guarded_simplify)
    problem = {"ground_truth": "1.3*x/(0.7+x)", "variable_names": ["x"]}
    result = evaluate_development_problem(problem, {})

    assert problem["ground_truth"] == "1.3*x/(0.7+x)"
    assert result["test_nrmse"] == 0.01
    assert result["structural_recovery"] == 1
    assert 0 < result["coefficient_error"] < 0.1
    assert result["algebraic_exact_recovery"] is None
    assert result["algebraic_evaluation_status"] == "disabled_development_selection"
