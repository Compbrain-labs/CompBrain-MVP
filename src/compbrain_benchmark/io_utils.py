"""Lightweight I/O helpers supporting plain and gzipped JSON/JSONL benchmark files."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    """Resolve repository root relative to this installed/editable package."""
    return Path(__file__).resolve().parents[2]


def load_json(path: Path) -> Any:
    """Load UTF-8 JSON from plain ``.json`` or ``.json.gz``."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load UTF-8 JSON Lines from plain ``.jsonl`` or ``.jsonl.gz``."""
    if not path.is_file() and path.suffix != ".gz":
        gz = path.with_suffix(path.suffix + ".gz")
        if gz.is_file():
            path = gz
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
