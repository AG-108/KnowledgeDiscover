"""One readable, self-checking JSON record per case.

First terminal rows remain independent of shared preparation and ODE scores.
The legacy projection exists to check old byte-level seals, not to run workers.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


RECORD = "record.json"
SCHEMA = "benchmark-case-v1"
SCORING = "scoring/ode_rollout"
STATUSES = {"ok", "error", "timeout", "skipped"}
_ATTEMPT = re.compile(
    r"(preparation|targets/[^/]+/attempts|scoring/ode_rollout/attempts)/([0-9]+)/"
    r"(worker|phase|supervision|target|targets|target_candidate|candidate|result|container_interruption)\.json"
    r"|(?:preparation|targets/[^/]+/attempts|scoring/ode_rollout/attempts)/[0-9]+/run\.log"
)
_ROOT = {"case.json", "execution.json", "case_runtime.json", "execution_runtime.json",
         "targets.json", "partial.json", "result.json", SCORING + "/result.json"}


def _bytes(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _checksum(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Invalid target id: {value!r}")
    return value


def _paths(directory):
    # Do not walk into model working trees, user-supplied assets or caches.
    for root, dirs, names in os.walk(directory):
        base = Path(root)
        dirs[:] = [n for n in dirs if n not in ("work", "cache") and not (base / n).is_symlink()]
        for name in names:
            path = base / name
            key = path.relative_to(directory).as_posix()
            if key in _ROOT or re.fullmatch(r"targets/[^/]+/result\.json", key) or _ATTEMPT.fullmatch(key):
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Unsafe case input: {path}")
                yield key, path


def _read_source(directory):
    raw = {key: path.read_bytes() for key, path in _paths(directory)}
    data, formats = {}, {}
    for key, blob in raw.items():
        if key.endswith(".log"):
            data[key] = blob.decode("utf-8")
            continue
        value = data[key] = json.loads(blob)
        encoded = _bytes(value)
        if encoded != blob:
            for style, candidate in (("lf", encoded + b"\n"), ("crlf", encoded.replace(b"\n", b"\r\n")),
                                     ("ascii", json.dumps(value, indent=2).encode()),
                                     ("default", json.dumps(value).encode())):
                if candidate == blob:
                    formats[key] = style
                    break
            else:
                raise ValueError(f"Unsupported JSON serialization, kept original: {directory / key}")
    return raw, data, formats


def _attempts(data, prefix, *, result=None, spec=None, plan=None):
    """Keep process evidence. A promoted result is stored only on its target."""
    entries = {}
    for key in sorted(list(data)):
        if not key.startswith(prefix + "/"):
            continue
        number, filename = key[len(prefix) + 1:].split("/")
        attempt = entries.setdefault(number, {"number": number})
        field = filename.removesuffix(".json")
        value = data.pop(key)
        if field == "result" and result is not None:
            if value != result:
                raise ValueError(f"Conflicting attempt and terminal: {key}")
            attempt["committed"] = True
        elif field == "target" and _bytes(value) == _bytes(spec):
            attempt["uses_spec"] = True
        elif field in ("targets", "target_candidate") and _bytes(value) == _bytes(plan):
            attempt.setdefault("uses_plan", []).append(field)
        elif field == "candidate" and result is not None:
            # Candidates precede supervision. Keep the worker's distinct values
            # and field order, including estimates replaced by measured costs.
            attempt["candidate_fields"] = list(value)
            attempt["candidate_changes"] = {
                k: v for k, v in value.items() if k not in result or json.dumps(result[k]) != json.dumps(v)
            }
        else:
            attempt["log" if field == "run.log" else field] = value
    return list(entries.values())


def build_record(directory, *, finished_rows=None, terminals=None, allow_fragment=False, sealed=False):
    """Read under the case lock. Never infer completion from a lone worker result."""
    directory = Path(directory)
    raw, data, formats = _read_source(directory)
    if not raw:
        raise ValueError(f"No case metadata in {directory}")
    record = {"schema": SCHEMA, "name": directory.name, "state": "complete"}
    if formats:
        record["formats"] = formats
    views = record["views"] = []
    for field in ("case", "execution"):
        if field + ".json" in data:
            record[field] = data.pop(field + ".json")
        live = field + "_runtime"
        if live + ".json" in data:
            value = data.pop(live + ".json")
            if _bytes(value) == _bytes(record.get(field)):
                views.append(live)
            else:
                record[live] = value
    if record.get("case", {}).get("name", directory.name) != directory.name:
        raise ValueError("Case name and directory differ")
    plan = data.pop("targets.json", None)
    if plan is not None:
        views.append("targets")
    record["preparation"] = _attempts(data, "preparation", plan=plan)
    targets = record["targets"] = []
    ids = [_safe_id(s["target_id"]) for s in plan or []]
    observed = {_safe_id(k.split("/")[1]) for k in data if k.startswith("targets/")}
    if len(ids) != len(set(ids)) or (plan is not None and observed - set(ids)):
        raise ValueError("Duplicate or undeclared target")
    for i, tid in enumerate(ids if plan is not None else sorted(observed)):
        prefix = "targets/" + tid
        item = {"spec": plan[i]} if plan is not None else {"target_id": tid}
        result = data.pop(prefix + "/result.json", None)
        if result is None and terminals is not None:
            result = terminals[i]
        if result is not None:
            item["result"] = result
        item["attempts"] = _attempts(data, prefix + "/attempts", result=result, spec=item.get("spec"))
        targets.append(item)
    if any(k.startswith(SCORING + "/") for k in data):
        score = record["ode_rollout"] = {}
        if SCORING + "/result.json" in data:
            score["result"] = data.pop(SCORING + "/result.json")
        score["attempts"] = _attempts(data, SCORING + "/attempts", result=score.get("result"))
    complete = finished_rows is not None or "result.json" in data or sealed
    if not (complete and plan and "case" in record and "execution" in record
            and all("result" in item for item in targets)):
        if not allow_fragment or finished_rows is not None:
            raise ValueError(f"Unfinished case: {directory}")
        record["state"] = "fragment"
    for field, rows in [("partial", [t.get("result") for t in targets]),
                        ("result", case_rows(record) if record["state"] == "complete" else None)]:
        key = field + ".json"
        if key in data:
            value = data.pop(key)
            if _bytes(rows) == _bytes(value):
                views.append(field)
            elif record["state"] == "fragment" or rows == value:
                record[field] = value
            else:
                raise ValueError(f"Case {field} disagrees with first terminals: {directory}")
        elif finished_rows is not None:
            # New runs need no extra writes for these derived legacy views.
            views.append(field)
        if field == "result" and finished_rows is not None and finished_rows != rows:
            raise ValueError(f"Result projection changed: {directory}")
    if data:
        raise ValueError(f"Unconsumed case evidence: {list(data)}")
    record["sha256"] = _checksum(record)
    return record, raw


def ode_score_fields(row, data):
    """Fields added to one terminal row from the cached system score."""
    metric = data["metrics"].get(row["instance"], {}).get(row["target"])
    if metric is None:
        metric = {
            "ode_rollout_protocol_version": data.get("ode_rollout_protocol_version", "ode-rollout-v1"),
            "equation_rollout_status": data.get("failure_status", "abstained_incomplete_system"),
            "equation_rollout_nrmse": None,
        }
    return {
        **metric,
        "system_score_seconds": data["times"].get("score_seconds"),
        "system_score_cpu_seconds": data["times"].get("cpu_seconds"),
        "system_score_gpu_occupied_seconds": data["times"].get("gpu_occupied_seconds"),
    }


def case_rows(record):
    """Derive summary rows without adding shared costs to the first terminal."""
    if record["state"] != "complete":
        raise ValueError("A historical fragment cannot be resumed or scored")
    scores = record.get("ode_rollout", {}).get("result")
    if record["case"]["task"] == "ode" and scores is None:
        raise ValueError("Missing coupled ODE score")
    prep = [p["supervision"] for p in record["preparation"] if "supervision" in p]
    rows, ids = [], set()
    for entry in record["targets"]:
        spec, row = entry["spec"], dict(entry["result"])
        tid = _safe_id(spec["target_id"])
        if (tid in ids or row["name"] != record["name"] or row["status"] not in STATUSES
                or any(row.get(k) != spec[k] for k in ("target_id", "instance", "target"))):
            raise ValueError(f"Invalid terminal identity: {tid}")
        ids.add(tid)
        if prep:
            row.update(preparation_cpu_seconds=prep[-1].get("cpu_seconds"),
                       preparation_gpu_occupied_seconds=prep[-1].get("gpu_occupied_seconds"))
        if scores is not None:
            row.update(ode_score_fields(row, scores))
        rows.append(row)
    if not rows:
        raise ValueError("Empty case record")
    return rows


def read_record(directory):
    path = Path(directory) / RECORD
    if path.is_symlink():
        raise ValueError(f"Unsafe case record: {path}")
    record = json.loads(path.read_bytes())
    if (record.get("schema") != SCHEMA or record.get("name") != path.parent.name
            or _checksum({k: v for k, v in record.items() if k != "sha256"}) != record.get("sha256")):
        raise ValueError(f"Invalid case record or digest: {path}")
    return record


def _attempt_values(entries, prefix, *, result=None, spec=None, plan=None):
    for entry in entries:
        root = prefix + "/" + entry["number"] + "/"
        if entry.get("committed"):
            yield root + "result.json", result
        if entry.get("uses_spec"):
            yield root + "target.json", spec
        for key in entry.get("uses_plan", []):
            yield root + key + ".json", plan
        if "candidate_fields" in entry:
            source = {**result, **entry["candidate_changes"]}
            yield root + "candidate.json", {k: source[k] for k in entry["candidate_fields"]}
        for key in ("worker", "phase", "supervision", "container_interruption", "target_candidate",
                    "targets", "target", "candidate", "result"):
            if key in entry:
                yield root + key + ".json", entry[key]
        if "log" in entry:
            yield root + "run.log", entry["log"]


def legacy_values(record):
    """Project the logical inputs of v1 freeze indexes, including attempt evidence."""
    views = record["views"]
    for field in ("case", "execution", "case_runtime", "execution_runtime", "partial", "result"):
        if field in record:
            yield field + ".json", record[field]
        elif field in views:
            if field == "partial":
                yield "partial.json", [t["result"] for t in record["targets"]]
            elif field == "result":
                yield "result.json", case_rows(record)
            else:
                yield field + ".json", record[field.removesuffix("_runtime")]
    plan = [t["spec"] for t in record["targets"]] if "targets" in views else None
    if plan is not None:
        yield "targets.json", plan
    yield from _attempt_values(record["preparation"], "preparation", plan=plan)
    for target in record["targets"]:
        spec = target.get("spec")
        base = "targets/" + _safe_id((spec or target)["target_id"])
        if "result" in target:
            yield base + "/result.json", target["result"]
        yield from _attempt_values(target["attempts"], base + "/attempts", spec=spec, result=target.get("result"))
    if "ode_rollout" in record:
        score = record["ode_rollout"]
        if "result" in score:
            yield SCORING + "/result.json", score["result"]
        yield from _attempt_values(score["attempts"], SCORING + "/attempts", result=score.get("result"))


def legacy_bytes(record, key, value):
    if key.endswith(".log"):
        return value.encode("utf-8")
    style = record.get("formats", {}).get(key)
    if style in ("ascii", "default"):
        return json.dumps(value, indent=2 if style == "ascii" else None).encode()
    data = _bytes(value)
    if style == "lf":
        return data + b"\n"
    if style == "crlf":
        return data.replace(b"\n", b"\r\n")
    return data


def check_projection(record, raw, *, subset=False):
    values = dict(legacy_values(record))
    if not subset and set(raw) != set(values):
        raise ValueError("Case file membership changed")
    for name, data in raw.items():
        if name not in values or legacy_bytes(record, name, values[name]) != data:
            raise ValueError(f"Case bytes changed: {name}")


def publish_record(directory, record, raw):
    """Under case_lock, atomically publish and read back before pruning known files."""
    directory = Path(directory)
    path = directory / RECORD
    if not path.exists():
        check_projection(record, raw, subset=True)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(_bytes(record))
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        try:
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    saved = read_record(directory)
    if saved != record:
        raise ValueError(f"Refusing to overwrite a different record: {path}")
    check_projection(saved, raw, subset=True)
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    parents = set()
    for key, data in raw.items():
        source = directory / key
        if source.is_symlink() or source.read_bytes() != data:
            raise ValueError(f"Changed during consolidation: {source}")
    for key in raw:
        source = directory / key
        source.unlink()
        parent = source.parent
        while parent != directory:
            parents.add(parent)
            parent = parent.parent
    for parent in sorted(parents, key=lambda p: -len(p.parts)):
        work = parent / "work"
        if parent.name.isdigit() and not work.is_symlink() and work.is_dir():
            for instance in work.glob("instance_[0-9]*"):
                if instance.is_symlink() or not instance.is_dir():
                    continue
                for target in instance.glob("target_[0-9]*"):
                    if not target.is_symlink() and target.is_dir() and not any(target.iterdir()):
                        target.rmdir()
                if not any(instance.iterdir()):
                    instance.rmdir()
            if not any(work.iterdir()):
                work.rmdir()
        if not any(parent.iterdir()):
            parent.rmdir()


def record_plan(record):
    if "targets" not in record["views"]:
        raise ValueError("Missing target plan in snapshot fragment")
    return [t["spec"] for t in record["targets"]]


def terminal_inputs(path):
    """Return the original case and first terminal bytes for a logical result path."""
    path = Path(path)
    directory = path.parents[2]
    if not (directory / RECORD).is_file():
        return (directory / "case.json").read_bytes(), path.read_bytes()
    record = read_record(directory)
    if record["state"] != "complete":
        raise ValueError("A historical fragment cannot be scored")
    key = path.relative_to(directory).as_posix()
    for entry in record["targets"]:
        tid = _safe_id(entry["spec"]["target_id"])
        if key == f"targets/{tid}/result.json":
            return (legacy_bytes(record, "case.json", record["case"]),
                    legacy_bytes(record, key, entry["result"]))
    raise ValueError(f"Undeclared terminal: {path}")


def plan_bytes(directory):
    directory = Path(directory)
    if (directory / RECORD).exists():
        record = read_record(directory)
        return legacy_bytes(record, "targets.json", record_plan(record))
    return (directory / "targets.json").read_bytes()


def verify_inputs(directory, index, *, allow_summary_update=False):
    """Check old logical SHA-256s and new physical files. Open each record once."""
    directory = Path(directory).resolve()
    grouped = {}
    for relative, expected in index["input_sha256"].items():
        if allow_summary_update and relative == "benchmark_summary.json":
            continue
        parts = relative.split("/", 2)
        if len(parts) == 3 and parts[0] == "cases" and parts[2] != RECORD:
            grouped.setdefault(parts[1], {})[parts[2]] = expected
            continue
        _verify_file(directory, relative, expected)
    for name, members in grouped.items():
        base = (directory / "cases" / name).resolve()
        base.relative_to(directory)
        if (base / RECORD).is_file():
            record = read_record(base)
            values = dict(legacy_values(record))
            for key, expected in members.items():
                if key not in values or hashlib.sha256(legacy_bytes(record, key, values[key])).hexdigest() != expected:
                    raise ValueError(f"Sealed run input changed: cases/{name}/{key}")
        else:
            for key, expected in members.items():
                _verify_file(directory, f"cases/{name}/{key}", expected)


def _verify_file(directory, relative, expected):
    path = (directory / relative).resolve()
    path.relative_to(directory)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Sealed run input changed: {relative}")
