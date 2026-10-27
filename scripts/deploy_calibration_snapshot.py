"""Verify and extract a manifested calibration source archive into a new path."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
import tarfile


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def deploy(archive_path: Path, manifest_path: Path, destination: Path, record_path: Path) -> dict:
    archive_path, manifest_path = archive_path.resolve(), manifest_path.resolve()
    destination, record_path = destination.resolve(), record_path.resolve()
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite deployment directory: {destination}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "calibration-source-manifest-v1":
        raise ValueError("Unrecognized source manifest schema")
    archive_hash = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if archive_hash != manifest.get("archive_sha256"):
        raise ValueError("Source archive hash does not match the manifest")
    expected = manifest.get("files", {})
    if not expected:
        raise ValueError("Source manifest contains no files")
    destination.mkdir(parents=True)
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            members = archive.getmembers()
            names = {member.name for member in members}
            if names != set(expected) or any(not member.isfile() for member in members):
                raise ValueError("Archive entries differ from the manifest or are not regular files")
            for member in members:
                relative = PurePosixPath(member.name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Unsafe archive path: {member.name}")
                target = destination.joinpath(*relative.parts).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError(f"Archive path escapes the destination: {member.name}")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Archive member cannot be read: {member.name}")
                content = source.read()
                identity = expected[member.name]
                if len(content) != identity["bytes"] or sha256_bytes(content) != identity["sha256"]:
                    raise ValueError(f"File hash mismatch: {member.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        final = {
            "time": datetime.now(timezone.utc).isoformat(),
            "hostname": platform.node(), "destination": str(destination),
            "files_verified": len(expected), "archive_sha256": archive_hash,
            "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        }
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
        return final
    except Exception:
        # Leave failed evidence in place for diagnosis; never replace or clean it silently.
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--record", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(deploy(args.archive, args.manifest, args.destination, args.record), indent=2))
