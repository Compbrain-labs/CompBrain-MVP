#!/usr/bin/env python3
"""Download and SHA-256 verify the full PrecisionMold synthetic SQLite archive from GitHub Releases."""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

REPO_SLUG = "Compbrain-labs/CompBrain-MVP"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & verify PrecisionMold synthetic SQLite release archive.")
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parent / "sqlite")
    parser.add_argument("--repo", type=str, default=REPO_SLUG)
    args = parser.parse_args()

    manifest = json.loads((Path(__file__).resolve().parent / "sqlite_release_manifest.json").read_text(encoding="utf-8"))
    tag = manifest["release_tag"]
    archive_name = manifest["archive_name"]
    expected_sha = manifest["archive_sha256"]
    url = f"https://github.com/{args.repo}/releases/download/{tag}/{archive_name}"

    args.dest.mkdir(parents=True, exist_ok=True)
    archive_path = args.dest / archive_name
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, archive_path)

    actual_sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        archive_path.unlink(missing_ok=True)
        raise SystemExit(f"SHA-256 mismatch! expected={expected_sha}, got={actual_sha}")

    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(path=args.dest, filter="data")
    print(f"Verified SHA-256 ({actual_sha[:12]}...) and extracted operational SQLite DBs to {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
