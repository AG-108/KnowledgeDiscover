"""Create a fresh, hash-manifested source archive for server-side calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ("kd", "configs", "scripts", "tests", "examples", "requirements",
               "server", ".github", "docs")
ROOT_FILES = ("AGENTS.md", "README.md", "STATUS.md", "LICENSE", "pyproject.toml",
              "pytest.ini", "setup.cfg", "tox.ini", "run_benchmark.py")
EXCLUDED_PARTS = {".git", "__pycache__", ".pytest_cache"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package(output: Path) -> dict:
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite snapshot directory: {output}")
    files = set()
    for directory in DIRECTORIES:
        base = ROOT / directory
        if base.exists():
            files.update(path for path in base.rglob("*") if path.is_file()
                         and not (EXCLUDED_PARTS & set(path.parts)))
    files.update(path for name in ROOT_FILES if (path := ROOT / name).is_file())
    manifest = {
        path.relative_to(ROOT).as_posix(): {
            "sha256": sha256(path), "bytes": path.stat().st_size,
        }
        for path in sorted(files)
    }
    output.mkdir(parents=True)
    archive_path = output / "source.tar.gz"
    with tarfile.open(archive_path, "w:gz", compresslevel=1) as archive:
        for path in sorted(files):
            archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    descriptor = {
        "schema": "calibration-source-manifest-v1",
        "source_root": str(ROOT),
        "files": manifest,
        "archive_sha256": sha256(archive_path),
        "archive_bytes": archive_path.stat().st_size,
    }
    (output / "source_manifest.json").write_text(
        json.dumps(descriptor, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {"files": len(manifest), "archive": str(archive_path),
            "archive_sha256": descriptor["archive_sha256"],
            "archive_bytes": descriptor["archive_bytes"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    print(json.dumps(package(parser.parse_args().output_dir), indent=2))
