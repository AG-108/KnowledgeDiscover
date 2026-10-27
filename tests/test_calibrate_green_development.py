"""Protocol invariants for Green development calibration."""

from scripts.calibrate_green_development import DATASETS, candidates, development_split, rank_candidates


class _GreenSplitFixture:
    def split(self, seed):
        import numpy as np

        indices = np.random.default_rng(seed).permutation(20)
        return {"train": indices[:12].tolist(), "validation": indices[12:16].tolist(),
                "test": indices[16:].tolist(), "seed": seed}


def test_whole_forcing_partitions_are_disjoint_and_cover_source_columns():
    split = development_split(_GreenSplitFixture(), 4)
    groups = [set(split[key]) for key in ("fit", "early_stop", "validation", "test")]
    assert set.union(*groups) == set(range(20))
    assert sum(map(len, groups)) == 20
    assert all(not (groups[i] & groups[j])
               for i in range(len(groups)) for j in range(i + 1, len(groups)))


def test_green_selection_counts_missing_and_nonfinite_jobs_as_failures():
    rows = [
        {"config_index": 0, "status": "ok", "validation_nrmse": 1e-8,
         "expression_complexity": 1},
        {"config_index": 1, "status": "ok", "validation_nrmse": float("nan"),
         "expression_complexity": 1},
    ]
    ranked = rank_candidates(rows, expected_per_candidate=2)
    assert [row["config_index"] for row in ranked] == [0, 1]
    assert [row["failures"] for row in ranked] == [1, 2]


def test_green_candidates_cover_registered_families_and_budget_dimensions():
    dso = candidates("green_dso", {"model_params": {"function_set": []}})
    basis = candidates("green_basis", {"model_params": {"degree": 2}})
    assert len(DATASETS) == 6
    assert len(dso) == len(basis) == 8
    assert {"lt", "abs", "const"} <= set(dso[1]["function_set"])
    assert all("seed" not in row for row in basis)
    assert {row["degree"] for row in basis} == set(range(6))
