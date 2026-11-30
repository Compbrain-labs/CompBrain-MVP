"""Verify strict walk-forward temporal isolation, zero hint leakage, and zero worker PII."""
from __future__ import annotations

import re

from compbrain_benchmark.io_utils import load_jsonl, repo_root


def test_strict_walk_forward_split_zero_overlap() -> None:
    root = repo_root()
    kpi_rows = load_jsonl(root / "benchmark/kpi_ledger.jsonl")
    train_ids = {r["werkzeug_id"] for r in kpi_rows if r["split"] == "train"}
    eval_ids = {r["werkzeug_id"] for r in kpi_rows if r["split"] == "eval"}
    assert len(train_ids) == 859
    assert len(eval_ids) == 513
    assert train_ids.isdisjoint(eval_ids), "Mold overlap between train and eval splits!"
    assert all(int(r["auftrag_jahr"]) <= 2019 for r in kpi_rows if r["split"] == "train")
    assert all(int(r["auftrag_jahr"]) >= 2020 for r in kpi_rows if r["split"] == "eval")


def test_physics_commissioning_temporal_isolation_and_zero_worker_pii() -> None:
    root = repo_root()
    rows = load_jsonl(root / "benchmark/physics_commissioning_molds.jsonl.gz")
    tr = [r for r in rows if r["split"] == "train"]
    ev = [r for r in rows if r["split"] == "eval"]
    assert len(tr) == 283
    assert len(ev) == 159
    assert {r["werkzeug_id"] for r in tr}.isdisjoint({r["werkzeug_id"] for r in ev})
    assert all(int(r["auftrag_jahr"]) <= 2019 for r in tr)
    assert all(int(r["auftrag_jahr"]) >= 2020 for r in ev)
    # Zero operator names or personal_nr anywhere in physics dataset
    for r in rows:
        vo = r.get("verification_oracle", {})
        assert "g6_personal_nr" not in vo
        assert "g6_operator_name" not in vo


def test_eval_sanitized_zero_error_code_leakage() -> None:
    root = repo_root()
    eval_500 = load_jsonl(root / "benchmark/eval_sanitized.jsonl")
    assert len(eval_500) == 500
    assert all(int(r["auftrag_jahr"]) >= 2020 for r in eval_500)
    code_re = re.compile(r"\bS-\d{2}\b")
    for ex in eval_500:
        user_prompt = str(ex["messages"][1]["content"])
        assert not code_re.search(user_prompt), f"Error code hint leaked into prompt {ex['id']}"
