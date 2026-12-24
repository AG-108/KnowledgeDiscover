"""Storage-only changes must leave terminal selection, denominators and costs intact."""

import json
from pathlib import Path

import pytest

import run_benchmark as runner
from benchmark_helpers import make_case, mock_target_workers
from kd.benchmark_execution import case_lock
from kd.benchmark_identity import file_digest
from kd.benchmark_record import RECORD, build_record, case_rows, read_record, terminal_inputs
from kd.benchmark_store import freeze_run, seal_matrix_plan, verify_freeze, verify_matrix_plan
from kd.evaluation.frozen_report import load_frozen
from scripts.compact_benchmark_cases import convert, main
from scripts.merge_benchmark_results import merge_results


def _run(root, monkeypatch, fmt="json", status="ok"):
    case = make_case()
    manifest = dict(cases=[case], benchmark_mode="diagnostic", execution_policy=runner.execution_policy(2),
                    identity={"sha256": "fixture"}, parent_matrix_hash="matrix", experiment_identity_hash="fixture")
    runner.save_manifest(root, manifest)
    mock_target_workers(monkeypatch, case, [status])
    rows = runner.execute_case(case, root, timeout=2, case_format=fmt)
    runner.save_summary(root, rows)
    freeze_run(root)
    return root / "cases" / case["name"], rows


@pytest.mark.parametrize("status", ["ok", "timeout", "error", "skipped"])
def test_one_record_is_sealed_and_reused(tmp_path, monkeypatch, status):
    case_dir, rows = _run(tmp_path, monkeypatch, status=status)
    path = case_dir / RECORD
    assert [p for p in case_dir.rglob("*.json")] == [path]
    assert not list(case_dir.rglob("*.log"))
    record = read_record(case_dir)
    assert record["targets"][0]["result"]["status"] == status
    assert record["targets"][0]["attempts"][0]["log"] == "attempt 0001"
    assert case_rows(record) == rows
    assert path.relative_to(tmp_path).as_posix() in verify_freeze(tmp_path)["input_sha256"]
    before = path.read_bytes()
    assert runner.execute_case(record["case"], tmp_path, timeout=2, resume=True) == rows
    assert before == path.read_bytes()
    record["targets"][0]["result"]["fit_seconds"] = -1
    runner.write_json(path, record)
    with pytest.raises(ValueError, match="Sealed"):
        verify_freeze(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        runner.execute_case(record["case"], tmp_path, timeout=2, resume=True)


def test_legacy_seal_and_plan_survive_conversion_and_export(tmp_path, monkeypatch):
    run = tmp_path / "run"
    case_dir, rows = _run(run, monkeypatch, "files")
    assets = case_dir / "cache" / "weights.bin"
    assets.parent.mkdir()
    assets.write_bytes(b"separate")
    seal, matrix = verify_freeze(run), seal_matrix_plan(run)
    terminal = next(case_dir.glob("targets/*/result.json"))
    original_inputs = terminal_inputs(terminal)
    report = load_frozen(run, file_digest(run / "benchmark_manifest.json"))
    before = {p.relative_to(case_dir): p.read_bytes() for p in case_dir.rglob("*")
              if p.is_file() and p.name not in (".lock", "weights.bin")}
    main([str(run)])
    assert not (case_dir / RECORD).exists()
    with case_lock(case_dir), pytest.raises(RuntimeError, match="running"):
        convert(case_dir, apply=True)
    main([str(run), "--apply"])
    assert case_rows(read_record(case_dir)) == rows
    assert assets.read_bytes() == b"separate"
    assert verify_freeze(run) == seal and verify_matrix_plan(run) == matrix
    assert terminal_inputs(terminal) == original_inputs
    assert load_frozen(run, file_digest(run / "benchmark_manifest.json")) == report
    assert seal_matrix_plan(run) == matrix
    assert convert(case_dir, apply=True)["old_files"] == 0
    restored = tmp_path / "restored"
    main([str(case_dir), "--export", str(restored)])
    assert {p.relative_to(restored): p.read_bytes() for p in restored.rglob("*") if p.is_file()} == before


def test_new_case_exports_legacy_result_views(tmp_path, monkeypatch):
    case_dir, rows = _run(tmp_path / "run", monkeypatch)
    restored = tmp_path / "restored"
    main([str(case_dir), "--export", str(restored)])
    assert json.loads((restored / "result.json").read_bytes()) == rows
    assert json.loads((restored / "partial.json").read_bytes()) == [
        t["result"] for t in read_record(case_dir)["targets"]
    ]


def test_posthoc_checks_exact_export_and_retains_first_terminal_hash(tmp_path, monkeypatch):
    from scripts.score_information_criteria_posthoc import selected_inputs

    case_dir, rows = _run(tmp_path / "run", monkeypatch)
    path = case_dir / "targets" / rows[0]["target_id"] / "result.json"
    exported = dict(rows[0], selected_terminal_relative=str(path), original_case=case_dir.name)
    assert selected_inputs(path, exported) == terminal_inputs(path)
    with pytest.raises(ValueError, match="differs"):
        selected_inputs(path, dict(exported, fit_seconds=-1))


def test_remove_empty_worker_directories_only(tmp_path, monkeypatch):
    case_dir, _ = _run(tmp_path / "run", monkeypatch, "files")
    work = next(case_dir.glob("targets/*/attempts/0001")) / "work"
    empty = work / "instance_0000/target_00"
    empty.mkdir(parents=True, exist_ok=True)
    model = work / "instance_0000/target_01/model.bin"
    model.parent.mkdir()
    model.write_bytes(b"trained")
    convert(case_dir, apply=True)
    assert not empty.exists()
    assert model.read_bytes() == b"trained"


def test_failure_before_publish_preserves_every_file(tmp_path, monkeypatch):
    case_dir, _ = _run(tmp_path, monkeypatch, "files")
    before = {p: p.read_bytes() for p in case_dir.rglob("*") if p.is_file()}
    replace = Path.replace

    def fail(src, dst):
        if dst.name == RECORD:
            raise OSError("simulated failure")
        return replace(src, dst)

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="simulated"):
        convert(case_dir, apply=True)
    assert not (case_dir / RECORD).exists()
    assert all(p.read_bytes() == data for p, data in before.items())


def test_interrupt_after_publish_can_finish_cleanup_but_never_replace_conflicts(tmp_path, monkeypatch):
    case_dir, rows = _run(tmp_path, monkeypatch, "files")
    original = Path.unlink

    def fail(path, *args, **kwargs):
        if path.name == "targets.json":
            raise OSError("interrupted cleanup")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", fail)
        with pytest.raises(OSError, match="interrupted"):
            convert(case_dir, apply=True)
    assert case_rows(read_record(case_dir)) == rows
    path = case_dir / "targets.json"
    data = path.read_bytes()
    path.write_bytes(b"[]")
    with pytest.raises(ValueError, match="changed"):
        convert(case_dir, apply=True)
    assert path.read_bytes() == b"[]"
    path.write_bytes(data)
    convert(case_dir, apply=True)
    assert not path.exists()
    verify_freeze(tmp_path)


def test_fragment_requires_explicit_opt_in_and_is_not_a_terminal(tmp_path):
    d = tmp_path / "cases/example"
    runner.write_json(d / "targets.json", [{"target_id": "t0"}])
    with pytest.raises(ValueError, match="Unfinished"):
        convert(d, apply=True)
    convert(d, apply=True, fragments=True)
    with pytest.raises(ValueError, match="fragment"):
        case_rows(read_record(d))


def test_mismatching_worker_result_is_not_deleted(tmp_path, monkeypatch):
    d, _ = _run(tmp_path, monkeypatch, "files")
    path = next(d.glob("targets/*/attempts/0001/result.json"))
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Conflicting"):
        build_record(d)
    assert path.read_bytes() == b"{}"


@pytest.mark.parametrize("migrate", [False, True])
def test_merge_reads_both_seal_layouts(tmp_path, monkeypatch, migrate):
    root, parent, output = (tmp_path / n for n in ("shard", "parent", "merged"))
    d, rows = _run(root, monkeypatch, "files" if migrate else "json")
    if migrate:
        main([str(root), "--apply"])
    manifest = json.loads((root / "benchmark_manifest.json").read_bytes())
    runner.save_manifest(parent, manifest)
    record = read_record(d)
    runner.write_json(parent / "cases" / d.name / "targets.json", [e["spec"] for e in record["targets"]])
    seal_matrix_plan(parent)
    assert merge_results(output, [root], parent_manifest=parent / "benchmark_manifest.json") == rows
    assert (output / "cases" / d.name / RECORD).is_file()
    assert not (output / "cases" / d.name / "targets.json").exists()
    assert load_frozen(output, file_digest(output / "benchmark_manifest.json"))[1][0]["status"] == "ok"
