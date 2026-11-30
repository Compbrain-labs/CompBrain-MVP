"""Unit tests for pure-NumPy statistical functions and official JSON scorer."""
from __future__ import annotations

import json

import numpy as np

from compbrain_benchmark.scoring import evaluate_prediction_rows, score_prediction
from compbrain_benchmark.stats import (
    bootstrap_ci,
    compute_fpr_at_95_tpr,
    compute_ood_auroc,
    mcnemar_exact,
    wilcoxon_signed_rank,
)


def test_mcnemar_exact_known_value() -> None:
    res = mcnemar_exact(56, 0, n_total=120)
    assert res["net_gain_count"] == 56
    assert res["p_value"] < 1e-14


def test_wilcoxon_and_bootstrap_deterministic() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    y = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    w = wilcoxon_signed_rank(x, y)
    assert w["p_value"] < 0.05
    ci1 = bootstrap_ci(x, n_boot=1000, seed=42)
    ci2 = bootstrap_ci(x, n_boot=1000, seed=42)
    assert ci1 == ci2


def test_ood_auroc_and_fpr95_perfect_separation() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert compute_ood_auroc(scores, labels) == 1.0
    assert compute_fpr_at_95_tpr(scores, labels) == 0.0


def test_score_prediction_open_world_abstention() -> None:
    ex = {
        "id": "demo-ood",
        "task_type": "open_world_abstention",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": json.dumps({"error_class_id": "UNKNOWN_ERROR_MODE", "action_class": "escalate_unknown"})},
        ],
    }
    good = json.dumps({"error_class_id": "UNKNOWN_ERROR_MODE", "action_class": "escalate_unknown"})
    bad = json.dumps({"error_class_id": "S-15", "action_class": "mechanical_rework_tuschieren"})
    assert score_prediction(ex, good)["task_correct"] is True
    assert score_prediction(ex, bad)["task_correct"] is False
    rep = evaluate_prediction_rows([ex, ex], [good, bad], [0.9, 0.1], n_boot=200)
    assert rep["overall_accuracy"] == 0.5
