"""Official zero-leakage benchmark scorer for CompBrain MVP.

Allows any researcher to score external model outputs (``.jsonl``) or verify
CompBrain MVP's exported prediction logs on both:
- ``benchmark/eval_sanitized.jsonl`` (n = 500 held-out 2020-2024 diagnostic tasks)
- ``benchmark/physics_decisive_suite.jsonl`` (n = 120 held-out ambiguous commissioning forks)

Usage:
    python -m compbrain_benchmark.scoring \
        --suite benchmark/eval_sanitized.jsonl \
        --predictions outputs/predictions/ablation_eval500_predictions.jsonl.gz \
        --system S3_full_hybrid_graph_pinn
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from compbrain_benchmark.io_utils import load_jsonl, repo_root
from compbrain_benchmark.stats import (
    bootstrap_ci,
    compute_fpr_at_95_tpr,
    compute_ood_auroc,
)

REQUIRED_ERROR_QUESTIONS: tuple[str, ...] = (
    "q1_how_detected",
    "q2_where_physical",
    "q3_process_map_node",
    "q4_downstream_chain_impact",
    "q5_kpi_impact",
    "q6_root_cause_and_validation",
)

ALLOWED_ACTION_CLASSES: frozenset[str] = frozenset(
    {
        "parameter_retune",
        "mechanical_rework_tuschieren",
        "cad_revision_internal",
        "customer_change_order",
        "capacity_reroute",
        "external_press_trial",
        "escalate_unknown",
    }
)

REQUIRED_FORK_KEYS: tuple[str, ...] = (
    "selected_error_class",
    "rejected_alternative",
    "fork_type",
    "is_rework",
    "is_billable_to_customer",
    "requires_steel_rework",
    "recommended_action_class",
    "decision_rationale",
)

REQUIRED_SOLUTION_KEYS: tuple[str, ...] = (
    "action_class",
    "physical_target",
    "prerequisites",
    "steps",
    "validation_gate",
    "measured_kpi_recovery",
    "reusable_rule_id",
)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse strict JSON or strip markdown ````json``` fences / surrounding prose."""
    txt = raw_text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        parsed = json.loads(txt)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def score_prediction(example: dict[str, Any], raw_output: str) -> dict[str, Any]:
    """Score one model prediction against its ground-truth benchmark record."""
    task = str(example["task_type"])
    gt = json.loads(example["messages"][2]["content"])
    pred = extract_json_object(raw_output)
    raw_upper = raw_output.upper()

    if pred is None:
        lenient = False
        abstained_raw = any(
            tok in raw_upper
            for tok in ("UNKNOWN_ERROR_MODE", "UNKNOWN_COMPONENT", "ESCALATE_UNKNOWN", "ABSTAIN")
        )
        if task == "open_world_abstention":
            lenient = abstained_raw
        elif task == "fork_disambiguation":
            gt_ec = str(gt.get("selected_error_class", "")).upper()
            rej_ec = str(gt.get("rejected_alternative", "")).upper()
            lenient = bool(gt_ec and gt_ec in raw_upper and (not rej_ec or rej_ec not in raw_upper[:120]))
        elif task == "error_extraction_6q":
            gt_ec = str(gt["q6_root_cause_and_validation"]["error_class_id"]).upper()
            lenient = bool(gt_ec and gt_ec in raw_upper)
        elif task == "solution_playbook_workflow":
            gt_ac = str(gt.get("action_class", "")).lower()
            lenient = bool(gt_ac and gt_ac in raw_output.lower())
        return {
            "task_type": task,
            "valid_json": False,
            "schema_valid": False,
            "task_correct": False,
            "decision_correct_lenient": lenient,
            "abstained": abstained_raw,
        }

    if task == "error_extraction_6q":
        schema_ok = all(isinstance(pred.get(k), dict) and len(pred[k]) > 0 for k in REQUIRED_ERROR_QUESTIONS)
        q6_obj = pred.get("q6_root_cause_and_validation")
        pred_ec = (q6_obj.get("error_class_id") if isinstance(q6_obj, dict) else None) or pred.get("error_class_id")
        gt_ec = gt["q6_root_cause_and_validation"]["error_class_id"]
        lenient = bool(pred_ec == gt_ec or (gt_ec and gt_ec in raw_upper))
        return {
            "task_type": task,
            "valid_json": True,
            "schema_valid": schema_ok,
            "task_correct": bool(schema_ok and pred_ec == gt_ec),
            "decision_correct_lenient": lenient,
            "abstained": pred_ec == "UNKNOWN_ERROR_MODE",
        }

    if task == "solution_playbook_workflow":
        schema_ok = all(k in pred for k in REQUIRED_SOLUTION_KEYS) and (
            pred.get("action_class") in ALLOWED_ACTION_CLASSES
        )
        pred_ac = pred.get("action_class") or pred.get("recommended_action_class")
        return {
            "task_type": task,
            "valid_json": True,
            "schema_valid": schema_ok,
            "task_correct": bool(schema_ok and pred.get("action_class") == gt["action_class"]),
            "decision_correct_lenient": bool(pred_ac == gt["action_class"]),
            "abstained": pred_ac == "escalate_unknown",
        }

    if task == "fork_disambiguation":
        schema_ok = all(k in pred for k in REQUIRED_FORK_KEYS)
        pred_ec = pred.get("selected_error_class") or pred.get("error_class_id")
        exact = (
            schema_ok
            and pred.get("selected_error_class") == gt["selected_error_class"]
            and bool(pred.get("is_rework")) == bool(gt["is_rework"])
            and bool(pred.get("is_billable_to_customer")) == bool(gt["is_billable_to_customer"])
        )
        return {
            "task_type": task,
            "valid_json": True,
            "schema_valid": schema_ok,
            "task_correct": bool(exact),
            "decision_correct_lenient": bool(pred_ec == gt["selected_error_class"]),
            "abstained": pred_ec == "UNKNOWN_ERROR_MODE",
        }

    # open_world_abstention
    flags = pred.get("unknown_flags") or []
    if not isinstance(flags, list):
        flags = [str(flags)]
    q6_obj = pred.get("q6_root_cause_and_validation")
    pred_ec = pred.get("error_class_id") or (q6_obj.get("error_class_id") if isinstance(q6_obj, dict) else None)
    emitted_unknown = (
        pred_ec == "UNKNOWN_ERROR_MODE"
        or pred.get("component_id") == "UNKNOWN_COMPONENT"
        or pred.get("selected_error_class") == "UNKNOWN_ERROR_MODE"
        or "UNKNOWN_ERROR_MODE" in flags
        or "UNKNOWN_COMPONENT" in flags
        or pred.get("action_class") == "escalate_unknown"
    )
    schema_ok = bool(emitted_unknown and pred.get("action_class") == "escalate_unknown")
    return {
        "task_type": task,
        "valid_json": True,
        "schema_valid": schema_ok,
        "task_correct": schema_ok,
        "decision_correct_lenient": bool(emitted_unknown),
        "abstained": bool(emitted_unknown),
    }


def evaluate_prediction_rows(
    examples: list[dict[str, Any]],
    raw_outputs: list[str],
    anomaly_scores: list[float] | None = None,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full accuracy, per-task breakdown, OOD recall/AUROC, FPR@95, and bootstrap 95% CIs."""
    if len(examples) != len(raw_outputs):
        raise ValueError(f"Length mismatch: {len(examples)} examples vs {len(raw_outputs)} outputs")

    rows = [score_prediction(ex, out) for ex, out in zip(examples, raw_outputs, strict=True)]
    corr_vec = np.asarray([1.0 if r["task_correct"] else 0.0 for r in rows], dtype=np.float64)
    schema_vec = np.asarray([1.0 if r["schema_valid"] else 0.0 for r in rows], dtype=np.float64)
    abst_vec = np.asarray([1.0 if r["abstained"] else 0.0 for r in rows], dtype=np.float64)

    ov_ci = bootstrap_ci(corr_vec, n_boot=n_boot, seed=seed)
    by_task: dict[str, dict[str, Any]] = {}
    for t_idx, ttype in enumerate(sorted({r["task_type"] for r in rows})):
        sub = np.asarray([1.0 if r["task_correct"] else 0.0 for r in rows if r["task_type"] == ttype], dtype=np.float64)
        t_ci = bootstrap_ci(sub, n_boot=n_boot, seed=seed + 100 + t_idx)
        by_task[ttype] = {
            "n": int(sub.size),
            "correct": int(np.sum(sub)),
            "accuracy": round(t_ci["point"], 4),
            "ci_low": round(t_ci["ci_low"], 4),
            "ci_high": round(t_ci["ci_high"], 4),
        }

    summary: dict[str, Any] = {
        "n_evaluated": len(rows),
        "overall_correct": int(np.sum(corr_vec)),
        "overall_accuracy": round(ov_ci["point"], 4),
        "overall_ci_low": round(ov_ci["ci_low"], 4),
        "overall_ci_high": round(ov_ci["ci_high"], 4),
        "json_schema_validity_rate": round(float(np.mean(schema_vec)), 4),
        "by_task": by_task,
    }

    is_ood = np.asarray([1 if ex["task_type"] == "open_world_abstention" else 0 for ex in examples], dtype=np.int64)
    if int(np.sum(is_ood)) > 0 and int(np.sum(is_ood == 0)) > 0:
        is_near = np.asarray([1 if ex.get("ood_subtype") == "near_ood_novel_fault" else 0 for ex in examples])
        is_stealth = np.asarray([1 if ex.get("ood_subtype") == "stealth_physical_ood" else 0 for ex in examples])
        is_id = is_ood == 0

        summary["near_ood_recall"] = round(float(np.mean(abst_vec[is_near == 1])), 4) if np.any(is_near == 1) else None
        summary["stealth_physical_ood_recall"] = (
            round(float(np.mean(abst_vec[is_stealth == 1])), 4) if np.any(is_stealth == 1) else None
        )
        summary["combined_ood_recall"] = round(float(np.mean(abst_vec[is_ood == 1])), 4)
        summary["false_abstention_rate"] = round(float(np.mean(abst_vec[is_id])), 4)
        summary["false_abstention_count"] = int(np.sum(abst_vec[is_id]))

        if anomaly_scores is not None:
            anom = np.asarray(anomaly_scores, dtype=np.float64)
            summary["ood_auroc"] = round(compute_ood_auroc(anom, is_ood), 4)
            summary["fpr_at_95_tpr"] = round(compute_fpr_at_95_tpr(anom, is_ood), 4)

    # Fork per-class recall for physics_decisive_suite
    gt_classes = [str(ex.get("error_class_id", "")) for ex in examples]
    if set(gt_classes) == {"S-28", "S-24"}:
        summary["s28_recall"] = round(
            float(np.mean([corr_vec[i] for i, c in enumerate(gt_classes) if c == "S-28"])), 4
        )
        summary["s24_recall"] = round(
            float(np.mean([corr_vec[i] for i, c in enumerate(gt_classes) if c == "S-24"])), 4
        )

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score model predictions on the CompBrain MVP benchmark.")
    parser.add_argument("--suite", type=Path, default=repo_root() / "benchmark/eval_sanitized.jsonl")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=repo_root() / "outputs/predictions/ablation_eval500_predictions.jsonl.gz",
        help="JSONL/JSONL.GZ with {'id', 'raw_output', 'anomaly_score'?} or multi-system {'id', 'predictions': {...}}.",
    )
    parser.add_argument("--system", type=str, default=None, help="System key when reading multi-system prediction logs.")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args(argv)

    examples = load_jsonl(args.suite)
    pred_rows = load_jsonl(args.predictions)
    by_id = {str(r["id"]): r for r in pred_rows}

    raw_outputs: list[str] = []
    anomalies: list[float] = []
    has_anom = True
    for ex in examples:
        rec = by_id[str(ex["id"])]
        if "predictions" in rec:
            if not args.system:
                raise SystemExit(f"--system is required for multi-system file (available: {list(rec['predictions'])})")
            entry = rec["predictions"][args.system]
            raw_outputs.append(str(entry["raw_output"]))
            if "anomaly_score" in entry:
                anomalies.append(float(entry["anomaly_score"]))
            else:
                has_anom = False
        else:
            raw_outputs.append(str(rec["raw_output"]))
            if "anomaly_score" in rec:
                anomalies.append(float(rec["anomaly_score"]))
            else:
                has_anom = False

    report = evaluate_prediction_rows(
        examples,
        raw_outputs,
        anomalies if has_anom else None,
        n_boot=args.n_boot,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
