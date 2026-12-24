"""Convert completed target-v2 case directories to structured JSON, without fitting."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kd.benchmark_execution import case_lock
from kd.benchmark_record import (
    RECORD, _bytes, _paths, build_record, case_rows, check_projection, legacy_bytes,
    legacy_values, publish_record, read_record,
)
from kd.benchmark_store import verify_freeze, verify_matrix_plan


def find_cases(root, recursive):
    if root.parent.name == "cases":
        yield root
        return
    if root.name == "cases":
        parents = [root]
    elif recursive:
        parents = []
        for base, dirs, _ in os.walk(root):
            if "cases" in dirs:
                parents.append(Path(base) / "cases")
                dirs.remove("cases")
            dirs[:] = [d for d in dirs if d not in {"source", "external", "input_views", ".git", "work", "cache"}]
    else:
        parents = [root / "cases"]
    for parent in sorted(parents):
        if not parent.is_dir() or parent.is_symlink():
            continue
        for path in sorted(parent.iterdir()):
            if path.is_dir() and not path.is_symlink():
                yield path


def _export(record, destination):
    """Restore logical JSONs and logs into a separate, empty inspection tree."""
    destination.mkdir(parents=True, exist_ok=False)
    for key, value in legacy_values(record):
        path = destination / key
        path.resolve().relative_to(destination.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(legacy_bytes(record, key, value))


def convert(directory, *, apply=False, fragments=False, sealed=False, export=None):
    if directory.is_symlink() or not directory.is_dir() or directory.parent.name != "cases":
        raise ValueError(f"Not a case directory: {directory}")
    with case_lock(directory):
        path = directory / RECORD
        existing = path.exists()
        if existing:
            record = read_record(directory)
            raw = {key: p.read_bytes() for key, p in _paths(directory)}
            check_projection(record, raw, subset=True)
        elif export is not None:
            raise ValueError(f"Missing {path}")
        else:
            record, raw = build_record(directory, allow_fragment=fragments, sealed=sealed)
            check_projection(json.loads(_bytes(record)), raw)
        rows = case_rows(record) if record["state"] == "complete" else []
        if export is not None:
            _export(record, export)
        if apply and raw:
            publish_record(directory, record, raw)
        return Counter({record["state"]: 1, "targets": len(rows), "old_files": len(raw),
                        "old_bytes": sum(map(len, raw.values())), "record_bytes": len(_bytes(record)),
                        "already_converted": int(existing), **Counter(r["status"] for r in rows)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="A cases/NAME directory, cases directory or run root")
    parser.add_argument("--recursive", action="store_true", help="Find multiple runs under ROOT")
    parser.add_argument("--fragments", action="store_true",
                        help="Include retired, incomplete snapshots (not resumable). Never use on a live run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Verify, atomically publish and prune converted files")
    mode.add_argument("--export", type=Path, help="Write old layout into a separate empty destination")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    root = args.root.resolve(strict=True)
    if args.export and (args.export.exists() or args.export.resolve().is_relative_to(root)):
        parser.error("--export must be a new location outside the input tree")
    groups = {}
    for directory in find_cases(root, args.recursive):
        groups.setdefault(directory.parent.parent, []).append(directory)
    if not groups:
        parser.error("No case directories found")
    counts = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for run, directories in groups.items():
            sealed = (run / "benchmark_freeze.json").is_file()
            matrix = (run / "matrix_plan.json").is_file()
            if sealed:
                verify_freeze(run)
            if matrix:
                verify_matrix_plan(run)

            def process(directory):
                destination = args.export / directory.relative_to(root) if args.export else None
                return convert(directory, apply=args.apply, fragments=args.fragments, sealed=sealed, export=destination)

            subtotal = Counter()
            for item in pool.map(process, directories):
                subtotal.update(item)
            if args.apply and sealed:
                verify_freeze(run)
            if args.apply and matrix:
                verify_matrix_plan(run)
            counts.update(subtotal)
            print(json.dumps({"run": str(run), **subtotal}), flush=True)
    print(json.dumps({"action": "apply" if args.apply else "export" if args.export else "check",
                      "runs": len(groups), **counts}), flush=True)


if __name__ == "__main__":
    main()
