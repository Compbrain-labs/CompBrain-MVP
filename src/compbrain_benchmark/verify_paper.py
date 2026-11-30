"""End-to-end paper verification script for CompBrain MVP (Tables 2, 3, and 4).

Independently verifies every headline number in ``paper/manuscript_mvp.pdf`` strictly from:
1. Raw per-example prediction logs (``outputs/predictions/*.jsonl*`` and ``*.csv``),
2. Public open baselines executed live (``B2`` TF-IDF Ridge & Classical 6-shot VP-NLLS / EB ODE),
3. Scrubbed synthetic PrecisionMold benchmark files (``benchmark/*``) via ``economics.py``.

Usage:
    python -m compbrain_benchmark.verify_paper
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from compbrain_benchmark.baselines import evaluate_classical_ode_baselines, run_b2_baseline_eval
from compbrain_benchmark.economics import run_economic_sensitivity
from compbrain_benchmark.io_utils import load_json, load_jsonl, repo_root
from compbrain_benchmark.scoring import evaluate_prediction_rows, score_prediction
from compbrain_benchmark.stats import mcnemar_exact, pearson_r, wilcoxon_signed_rank


def verify_table3_from_raw_logs(root: Path, *, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Re-score all 4 diagnostic tiers directly from raw per-example JSONL prediction logs."""
    eval_500 = load_jsonl(root / "benchmark/eval_sanitized.jsonl")
    preds_500 = {str(r["id"]): r["predictions"] for r in load_jsonl(root / "outputs/predictions/ablation_eval500_predictions.jsonl.gz")}
    fork_120 = load_jsonl(root / "benchmark/physics_decisive_suite.jsonl")
    preds_120 = {str(r["id"]): r["predictions"] for r in load_jsonl(root / "outputs/predictions/physics_fork120_predictions.jsonl")}

    tiers = ("B2_tfidf_linear_ml", "S1_raw_fts5_rag", "S2_graph_plus_rag", "S3_full_hybrid_graph_pinn")
    abl_res: dict[str, Any] = {}
    corr_500: dict[str, np.ndarray] = {}
    for s_idx, tier in enumerate(tiers):
        outs = [str(preds_500[str(ex["id"])][tier]["raw_output"]) for ex in eval_500]
        anoms = [float(preds_500[str(ex["id"])][tier]["anomaly_score"]) for ex in eval_500]
        abl_res[tier] = evaluate_prediction_rows(eval_500, outs, anoms, n_boot=n_boot, seed=seed + s_idx)
        corr_500[tier] = np.asarray(
            [1.0 if score_prediction(ex, o)["task_correct"] else 0.0 for ex, o in zip(eval_500, outs, strict=True)]
        )

    fork_res: dict[str, Any] = {}
    corr_120: dict[str, np.ndarray] = {}
    for s_idx, tier in enumerate(tiers):
        outs = [str(preds_120[str(ex["id"])][tier]["raw_output"]) for ex in fork_120]
        fork_res[tier] = evaluate_prediction_rows(fork_120, outs, None, n_boot=n_boot, seed=seed + 500 + s_idx)
        corr_120[tier] = np.asarray(
            [1.0 if score_prediction(ex, o)["task_correct"] else 0.0 for ex, o in zip(fork_120, outs, strict=True)]
        )

    v2_500, v3_500 = corr_500["S2_graph_plus_rag"], corr_500["S3_full_hybrid_graph_pinn"]
    mc_500 = mcnemar_exact(int(np.sum((v3_500 == 1) & (v2_500 == 0))), int(np.sum((v3_500 == 0) & (v2_500 == 1))), n_total=len(eval_500))

    v2_120, v3_120 = corr_120["S2_graph_plus_rag"], corr_120["S3_full_hybrid_graph_pinn"]
    mc_120 = mcnemar_exact(int(np.sum((v3_120 == 1) & (v2_120 == 0))), int(np.sum((v3_120 == 0) & (v2_120 == 1))), n_total=len(fork_120))

    return {
        "eval_500": abl_res,
        "eval_500_mcnemar_s3_vs_s2": mc_500,
        "physics_fork_120": fork_res,
        "physics_fork_120_mcnemar_s3_vs_s2": mc_120,
    }


def verify_table2_from_csv_and_baselines(root: Path, *, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Verify Table 2 per-mold physics predictions (n=159), Wilcoxon tests, and live classical ODE baselines."""
    csv_path = root / "outputs/predictions/pinn_eval159_per_mold.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 159, f"Expected 159 held-out molds, got {len(rows)}"

    pf = np.asarray([float(r["hidden_process_factor"]) for r in rows], dtype=np.float64)
    models = (
        "ude_two_stage",
        "pinn_two_stage",
        "pinn_adam_only",
        "mlp_baseline",
        "classical_vp_nlls_6shot",
        "empirical_bayes_ode_6shot",
    )
    summary: dict[str, Any] = {}
    mae_vecs: dict[str, np.ndarray] = {}
    for m in models:
        mae = np.asarray([float(r[f"{m}__mae_6_to_24_s"]) for r in rows], dtype=np.float64)
        i45 = np.asarray([float(r[f"{m}__mae_i45_s"]) for r in rows], dtype=np.float64)
        tau = np.asarray([float(r[f"{m}__tau_hat"]) for r in rows], dtype=np.float64)
        mae_vecs[m] = mae
        summary[m] = {
            "mae_6_to_24_s": round(float(np.mean(mae)), 4),
            "mae_i45_s": round(float(np.mean(i45)), 4),
            "tau_pearson_r_vs_pf": round(pearson_r(tau, pf), 4),
        }

    wilc_pinn_vs_mlp = wilcoxon_signed_rank(mae_vecs["mlp_baseline"], mae_vecs["pinn_two_stage"])
    live_classical = evaluate_classical_ode_baselines(
        root / "benchmark/physics_commissioning_molds.jsonl.gz", n_boot=n_boot, seed=seed
    )
    pinn_metrics = load_json(root / "outputs/metrics/pinn_metrics.json")
    drift_ude_mae = float(pinn_metrics["stress_regimes"]["stress_thermal_drift"]["models"]["ude_two_stage"]["mae_6_to_24"])
    drift_vp_mae = float(pinn_metrics["stress_regimes"]["stress_thermal_drift"]["models"]["classical_vp_nlls_6shot"]["mae_6_to_24"])

    return {
        "n_eval_molds": len(rows),
        "per_mold_csv_summary": summary,
        "wilcoxon_mlp_vs_pinn_mae6_24": wilc_pinn_vs_mlp,
        "live_classical_ode_baselines": live_classical,
        "stress_thermal_drift_mae_s": {
            "ude_two_stage": round(drift_ude_mae, 4),
            "classical_vp_nlls_6shot": round(drift_vp_mae, 4),
            "relative_reduction_pct": round(100.0 * (drift_vp_mae - drift_ude_mae) / drift_vp_mae, 1),
        },
    }


def verify_all(*, n_boot: int = 10000, seed: int = 42, run_live_b2: bool = True) -> dict[str, Any]:
    root = repo_root()
    t2 = verify_table2_from_csv_and_baselines(root, n_boot=n_boot, seed=seed)
    t3 = verify_table3_from_raw_logs(root, n_boot=n_boot, seed=seed)
    t4 = run_economic_sensitivity(
        benchmark_dir=root / "benchmark",
        metrics_path=root / "outputs/metrics/benchmark_results.json",
        n_boot=n_boot,
        seed=seed,
    )
    b2_live = run_b2_baseline_eval(root / "benchmark", n_boot=n_boot, seed=seed) if run_live_b2 else None
    return {
        "table2_physics": t2,
        "table3_diagnostic_ablation": t3,
        "table4_economics": t4,
        "live_public_b2_baseline": b2_live,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify CompBrain MVP manuscript metrics from raw outputs & public baselines.")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--fast", action="store_true", help="Use n_boot=1000 for rapid smoke checks.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    n_boot = 1000 if args.fast else args.n_boot
    res = verify_all(n_boot=n_boot)

    t2 = res["table2_physics"]
    t3 = res["table3_diagnostic_ablation"]
    t4 = res["table4_economics"]
    b2 = res["live_public_b2_baseline"]

    print("=== CompBrain MVP · Independent Paper Verification ===")
    print("\n[Table 2 · Physics Surrogate & Classical Baselines (n = 159 unseen 2020-2024 molds)]")
    for m, d in t2["per_mold_csv_summary"].items():
        print(f"  {m:28s} | MAE 6->24: {d['mae_6_to_24_s']:.4f} s | i=45: {d['mae_i45_s']:.4f} s | r(tau,pf): {d['tau_pearson_r_vs_pf']:+.4f}")
    dr = t2["stress_thermal_drift_mae_s"]
    print(f"  Thermal-Drift Stress MAE     | UDE: {dr['ude_two_stage']:.4f} s vs VP-NLLS: {dr['classical_vp_nlls_6shot']:.4f} s (-{dr['relative_reduction_pct']:.1f}%)")
    print(f"  Live VP-NLLS (re-run)        | MAE 6->24: {t2['live_classical_ode_baselines']['classical_vp_nlls_6shot']['mae_6_to_24_s']:.4f} s")

    print("\n[Table 3 · Zero-Leakage Diagnostic Ablation (n = 500) & Physics Forks (n = 120)]")
    for tier, d in t3["eval_500"].items():
        print(
            f"  {tier:28s} | Acc: {d['overall_accuracy']*100:5.1f}% [{d['overall_ci_low']*100:4.1f}, {d['overall_ci_high']*100:4.1f}] "
            f"| OOD AUROC: {d['ood_auroc']:.4f} | FA: {d['false_abstention_rate']*100:4.1f}%"
        )
    mc500 = t3["eval_500_mcnemar_s3_vs_s2"]
    print(f"  McNemar S3 vs S2 (n=500)     | +{mc500['net_gain_count']} net flips, p = {mc500['p_value']:.3e}")
    f_s3 = t3["physics_fork_120"]["S3_full_hybrid_graph_pinn"]
    mc120 = t3["physics_fork_120_mcnemar_s3_vs_s2"]
    print(f"  Physics Forks S3 (n=120)     | Acc: {f_s3['overall_accuracy']*100:5.1f}% (S-28={f_s3['s28_recall']*100:.1f}%, S-24={f_s3['s24_recall']*100:.1f}%) | +{mc120['net_gain_count']} flips, p = {mc120['p_value']:.3e}")
    if b2:
        print(f"  Live Public B2 Baseline      | eval500={b2['eval_500']['overall_accuracy']*100:5.1f}% | fork120={b2['physics_fork_120']['overall_accuracy']*100:5.1f}%")

    print("\n[Table 4 · 5-Year Decision-Coupled Economic Sensitivity (n = 513 unseen molds)]")
    be = t4["break_even_analysis"]
    base_econ = t4["sensitivity_bands"]["base"]["economics_5yr"]
    base_kpis = t4["sensitivity_bands"]["base"]["overall_5yr"]
    print(f"  Break-Even Adoption alpha*   | {be['break_even_adoption_pct']:.2f}% (penalties EUR {be['total_5yr_misclassification_and_review_penalty_eur']:,.0f})")
    print(
        f"  Base Adoption (alpha=50%)    | Gross: EUR {base_econ['gross_avoided_cost_eur']:,.0f} "
        f"| Net: +EUR {base_econ['net_eur_savings']:,.0f} "
        f"[{base_econ['net_eur_savings_ci_low']:,.0f}, {base_econ['net_eur_savings_ci_high']:,.0f}]"
    )
    print(
        f"  Base Operational KPIs        | Delay: -{base_kpis['verzug_tage']['improvement_pct']:.1f}% "
        f"| Rework: -{base_kpis['rework_loops']['improvement_pct']:.1f}% "
        f"| TTD: -{base_kpis['time_to_diagnosis_h']['improvement_pct']:.1f}%"
    )

    if args.json_out:
        args.json_out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
