"""Reproducible 5-Year Decision-Coupled Economic Sensitivity & Break-Even Model (Table 4).

Recomputes Table 4 directly from the anonymized synthetic PrecisionMold benchmark
(``benchmark/kpi_ledger.jsonl``, ``benchmark/error_memory.jsonl.gz``,
``benchmark/solution_memory.jsonl.gz``) and measured diagnostic rates
(``outputs/metrics/benchmark_results.json``) across ``n = 513`` unseen 2020-2024 molds.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from compbrain_benchmark.io_utils import load_json, load_jsonl, repo_root
from compbrain_benchmark.stats import bootstrap_ci, bootstrap_paired_diff_ci

ALPHA_SWEEP: tuple[tuple[str, float], ...] = (
    ("pilot_low", 0.10),
    ("conservative", 0.25),
    ("base", 0.50),
    ("optimistic", 0.75),
)

EVAL_YEARS: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024)

ECONOMIC_COST_EUR: dict[str, float] = {
    "fn_s28_thermal_or_commissioning_eur": 4200.0,
    "fn_s25_bottleneck_or_scrap_eur": 6800.0,
    "fn_critical_rework_other_eur": 4200.0,
    "fn_minor_fault_eur": 1500.0,
    "fp_false_alarm_hold_eur": 450.0,
    "abstention_supervisor_review_eur": 180.0,
}

CRITICAL_OTHER_CLASSES: frozenset[str] = frozenset({"S-15", "S-16", "S-24", "S-14", "S-07"})

KPI_SPECS: tuple[tuple[str, str, str], ...] = (
    ("verzug_tage", "Delivery Delay (days)", "lower"),
    ("rework_loops", "Rework Loops (count)", "lower"),
    ("cmm_nio_rate", "CMM n.i.O. Rate", "lower"),
    ("deckungsbeitrag_eur", "Contribution Margin (EUR)", "higher"),
    ("db_quote", "Contribution Margin Ratio", "higher"),
    ("excess_settling_cycles", "Excess Settling Cycles", "lower"),
    ("human_interventions", "Human Interventions (count)", "lower"),
    ("time_to_diagnosis_h", "Time to Diagnosis (h)", "lower"),
)


def _fn_cost(error_class_id: str) -> float:
    ec = str(error_class_id)
    if ec == "S-28":
        return ECONOMIC_COST_EUR["fn_s28_thermal_or_commissioning_eur"]
    if ec == "S-25":
        return ECONOMIC_COST_EUR["fn_s25_bottleneck_or_scrap_eur"]
    if ec in CRITICAL_OTHER_CLASSES:
        return ECONOMIC_COST_EUR["fn_critical_rework_other_eur"]
    return ECONOMIC_COST_EUR["fn_minor_fault_eur"]


def _load_decision_metrics(benchmark_path: Path) -> dict[str, float]:
    bench = load_json(benchmark_path)
    s3 = (bench.get("ablation_4way") or bench.get("four_way_ablation"))["systems"]["S3_full_hybrid_graph_pinn"]
    pinn_proof = bench["pinn_per_mold_proof"]
    vs_mlp = pinn_proof["paired_comparisons"]["pinn_two_stage_vs_mlp_baseline"]
    mae_block = vs_mlp.get("mae_6_to_24") or vs_mlp["extrap_6_to_24_cycle_time_mae_s"]
    pinn_extrap_red = float(mae_block.get("rel_reduction_pct", mae_block.get("reduction_pct"))) / 100.0
    pinn_inv_r = float(pinn_proof["models"]["pinn_two_stage"]["inverse_discovery_c28"]["pearson_r_vs_hidden_ausschussfaktor"])
    pinn_fidelity = min(1.0, max(0.5, 0.5 * pinn_extrap_red + 0.5 * pinn_inv_r))
    return {
        "accuracy": round(float(s3["overall_accuracy"]), 4),
        "fp_rate": round(float(s3["fp_rate"]), 4),
        "fn_rate": round(float(s3["fn_rate"]), 4),
        "abstention_rate": round(float(s3["abstention_rate"]), 4),
        "pinn_fidelity": round(pinn_fidelity, 4),
    }


def _empirical_rolling_coverage(error_records: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Strictly causal rolling-year signature coverage validated in years <= year - 1."""
    val_statuses = {"qs_validated", "management_validated"}

    def _fine_sig(e: dict[str, Any]) -> tuple[str, str, str, str]:
        return (
            str(e["q6_root_cause_and_validation"]["error_class_id"]),
            str(e["q3_process_map_node"]["step_id"]),
            str(e["q1_how_detected"]["modality"]),
            str(e["q2_where_physical"]["physical_feature"]),
        )

    train_val = [
        e for e in error_records
        if int(e["auftrag_jahr"]) <= 2019 and e["q6_root_cause_and_validation"]["validation_status"] in val_statuses
    ]
    cum_validated = len(train_val)
    fine_counts: Counter[tuple[str, str, str, str]] = Counter(_fine_sig(e) for e in train_val)
    by_year: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for e in error_records:
        yr = int(e["auftrag_jahr"])
        if yr in EVAL_YEARS:
            by_year[yr].append(e)

    curve: dict[int, dict[str, Any]] = {}
    for yr in EVAL_YEARS:
        yr_errs = by_year[yr]
        cov = sum(1 for e in yr_errs if fine_counts[_fine_sig(e)] > 0) / max(1, len(yr_errs))
        curve[yr] = {
            "year": yr,
            "start_of_year_validated_errors": cum_validated,
            "empirical_signature_coverage": round(cov, 4),
        }
        for e in yr_errs:
            if e["q6_root_cause_and_validation"]["validation_status"] in val_statuses:
                cum_validated += 1
                fine_counts[_fine_sig(e)] += 1
    return curve


def _evaluate_band(
    eval_molds: list[dict[str, Any]],
    sol_by_wz: dict[str, list[dict[str, Any]]],
    err_by_wz: dict[str, list[dict[str, Any]]],
    graph_curve: dict[int, dict[str, Any]],
    *,
    alpha: float,
    accuracy: float,
    fp_rate: float,
    fn_rate: float,
    abstention_rate: float,
    pinn_fidelity: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    n = len(eval_molds)
    base_arrs = {k: np.zeros(n, dtype=np.float64) for k, _, _ in KPI_SPECS}
    cf_arrs = {k: np.zeros(n, dtype=np.float64) for k, _, _ in KPI_SPECS}
    gross_arr = np.zeros(n, dtype=np.float64)
    fn_arr = np.zeros(n, dtype=np.float64)
    fp_arr = np.zeros(n, dtype=np.float64)
    abst_arr = np.zeros(n, dtype=np.float64)
    net_arr = np.zeros(n, dtype=np.float64)
    tp_rate = max(0.0, min(1.0, accuracy * (1.0 - abstention_rate)))

    for i, m in enumerate(eval_molds):
        wid, yr = str(m["werkzeug_id"]), int(m["auftrag_jahr"])
        emp_cov = float(graph_curve[yr]["empirical_signature_coverage"])
        w_eff = min(0.95, alpha * tp_rate * emp_cov)
        w_pinn = min(0.95, alpha * pinn_fidelity * emp_cov)
        m_sols, m_errs = sol_by_wz.get(wid, []), err_by_wz.get(wid, [])
        n_ev = len(m_errs)

        rec_delay = sum(float(s["measured_kpi_recovery"]["delay_days_saved_est"]) for s in m_sols)
        rec_margin = sum(float(s["measured_kpi_recovery"]["margin_eur_recovered_est"]) for s in m_sols)
        rec_cmm = sum(float(s["measured_kpi_recovery"]["cmm_nio_reduction"]) for s in m_sols)
        rec_settle = sum(float(s["measured_kpi_recovery"]["settling_cycles_saved"]) for s in m_sols)
        rec_diag = sum(float(s["measured_kpi_recovery"]["diagnosis_time_reduction_h"]) for s in m_sols)

        b_delay, b_rework = float(m["verzug_tage"]), float(m["rework_loops"])
        b_cmm, cmm_total = float(m["cmm_nio_rate"]), max(1, int(m["cmm_total"]))
        b_db, b_quote = float(m["deckungsbeitrag_eur"]), float(m["db_quote"])
        order_val = max(1.0, float(m["auftragswert_eur"]))
        b_settle, b_hi, b_ttd = float(m["excess_settling_cycles"]), float(m["human_interventions"]), float(m["time_to_diagnosis_h"])

        delay_hr = min(b_delay, max(rec_delay, 0.50 * b_delay if m_errs else 0.0))
        margin_hr = min(max(0.0, float(m["herstellkosten_eur"]) * 0.25), max(rec_margin, 450.0 * delay_hr))
        gross_m = w_eff * margin_hr
        fn_m = sum(fn_rate * _fn_cost(e["q6_root_cause_and_validation"]["error_class_id"]) for e in m_errs)
        fp_m = max(1, n_ev) * fp_rate * ECONOMIC_COST_EUR["fp_false_alarm_hold_eur"]
        abst_m = max(1, n_ev) * abstention_rate * ECONOMIC_COST_EUR["abstention_supervisor_review_eur"]
        net_m = gross_m - (fn_m + fp_m + abst_m)

        gross_arr[i], fn_arr[i], fp_arr[i], abst_arr[i], net_arr[i] = gross_m, fn_m, fp_m, abst_m, net_m
        cf_delay = max(0.0, b_delay - w_eff * delay_hr + fp_rate * 0.25 * max(1, n_ev))
        cf_rework = max(0.0, b_rework - w_eff * (b_rework * (0.65 if m_errs else 0.25)))
        cf_cmm = max(0.0, b_cmm - w_eff * min(b_cmm, max(rec_cmm / cmm_total, 0.55 * b_cmm)))
        cf_db = b_db + net_m
        raw_q = b_quote + (net_m / order_val)
        cf_quote = min(1.0, raw_q) if net_m >= 0.0 else max(0.0, raw_q)
        cf_settle = max(0.0, b_settle - w_pinn * min(b_settle, max(rec_settle, 0.70 * b_settle)))
        hi_fl = 1.0 if b_hi > 0.0 else 0.0
        abst_hi = abstention_rate * max(1, n_ev)
        cf_hi = max(hi_fl, b_hi - w_eff * max(0.0, b_hi - hi_fl) * 0.75 + abst_hi)
        ttd_fl = 0.25 if b_ttd > 0.0 else 0.0
        cf_ttd = max(ttd_fl, b_ttd - w_eff * min(max(0.0, b_ttd - ttd_fl), max(rec_diag, 0.70 * b_ttd)) + 0.5 * abst_hi)

        for (k, _, _), vb, vc in zip(
            KPI_SPECS,
            (b_delay, b_rework, b_cmm, b_db, b_quote, b_settle, b_hi, b_ttd),
            (cf_delay, cf_rework, cf_cmm, cf_db, cf_quote, cf_settle, cf_hi, cf_ttd),
            strict=True,
        ):
            base_arrs[k][i] = vb
            cf_arrs[k][i] = vc

    overall_kpis: dict[str, Any] = {}
    for idx, (k, label, direction) in enumerate(KPI_SPECS):
        bv, cv = base_arrs[k], cf_arrs[k]
        bm, cm = float(np.mean(bv)), float(np.mean(cv))
        pct = 100.0 * ((bm - cm) if direction == "lower" else (cm - bm)) / abs(bm) if abs(bm) > 1e-12 else 0.0
        diff_ci = bootstrap_paired_diff_ci(bv, cv, n_boot=n_boot, seed=seed + idx) if direction == "lower" else None
        overall_kpis[k] = {
            "label": label,
            "baseline_mean": round(bm, 4),
            "counterfactual_mean": round(cm, 4),
            "improvement_pct": round(pct, 2),
            "diff_ci_low": round(diff_ci["ci_low"], 4) if diff_ci else None,
        }

    net_ci = bootstrap_ci(net_arr, n_boot=n_boot, seed=seed + 555)
    gross_tot, fn_tot, fp_tot, abst_tot = float(np.sum(gross_arr)), float(np.sum(fn_arr)), float(np.sum(fp_arr)), float(np.sum(abst_arr))
    pen_tot = fn_tot + fp_tot + abst_tot
    net_tot = float(np.sum(net_arr))
    return {
        "alpha": alpha,
        "economics_5yr": {
            "gross_avoided_cost_eur": round(gross_tot, 2),
            "fn_penalty_eur": round(fn_tot, 2),
            "fp_penalty_eur": round(fp_tot, 2),
            "abstention_review_cost_eur": round(abst_tot, 2),
            "misclassification_and_review_penalty_eur": round(pen_tot, 2),
            "net_eur_savings": round(net_tot, 2),
            "net_eur_savings_ci_low": round(net_ci["ci_low"] * n, 2),
            "net_eur_savings_ci_high": round(net_ci["ci_high"] * n, 2),
            "mean_net_savings_per_mold_eur": round(net_tot / max(1, n), 2),
            "net_to_penalty_ratio": round(net_tot / max(1.0, pen_tot), 3),
            "molds_with_positive_net_savings": int(np.sum(net_arr > 0.0)),
        },
        "overall_5yr": overall_kpis,
    }


def _break_even_alpha(
    eval_molds: list[dict[str, Any]],
    sol_by_wz: dict[str, list[dict[str, Any]]],
    err_by_wz: dict[str, list[dict[str, Any]]],
    graph_curve: dict[int, dict[str, Any]],
    *,
    accuracy: float,
    fp_rate: float,
    fn_rate: float,
    abstention_rate: float,
) -> dict[str, Any]:
    tp_rate = max(0.0, min(1.0, accuracy * (1.0 - abstention_rate)))
    gross_at_1 = 0.0
    penalty = 0.0
    for m in eval_molds:
        wid, yr = str(m["werkzeug_id"]), int(m["auftrag_jahr"])
        emp_cov = float(graph_curve[yr]["empirical_signature_coverage"])
        m_sols, m_errs = sol_by_wz.get(wid, []), err_by_wz.get(wid, [])
        n_ev = len(m_errs)
        b_delay = float(m["verzug_tage"])
        rec_delay = sum(float(s["measured_kpi_recovery"]["delay_days_saved_est"]) for s in m_sols)
        rec_margin = sum(float(s["measured_kpi_recovery"]["margin_eur_recovered_est"]) for s in m_sols)
        delay_hr = min(b_delay, max(rec_delay, 0.50 * b_delay if m_errs else 0.0))
        margin_hr = min(max(0.0, float(m["herstellkosten_eur"]) * 0.25), max(rec_margin, 450.0 * delay_hr))
        gross_at_1 += (tp_rate * emp_cov) * margin_hr
        penalty += (
            sum(fn_rate * _fn_cost(e["q6_root_cause_and_validation"]["error_class_id"]) for e in m_errs)
            + max(1, n_ev) * fp_rate * ECONOMIC_COST_EUR["fp_false_alarm_hold_eur"]
            + max(1, n_ev) * abstention_rate * ECONOMIC_COST_EUR["abstention_supervisor_review_eur"]
        )
    alpha_star = (penalty / gross_at_1) if gross_at_1 > 1e-6 else float("inf")
    return {
        "break_even_alpha": round(alpha_star, 4),
        "break_even_adoption_pct": round(alpha_star * 100.0, 2),
        "gross_avoided_at_full_adoption_eur": round(gross_at_1, 2),
        "total_5yr_misclassification_and_review_penalty_eur": round(penalty, 2),
    }


def run_economic_sensitivity(
    *,
    benchmark_dir: Path | None = None,
    metrics_path: Path | None = None,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Recompute the full 5-year economic sensitivity analysis (Table 4) from scratch."""
    t0 = time.perf_counter()
    root = repo_root()
    bdir = benchmark_dir or (root / "benchmark")
    mpath = metrics_path or (root / "outputs/metrics/benchmark_results.json")

    kpi_rows = load_jsonl(bdir / "kpi_ledger.jsonl")
    err_rows = load_jsonl(bdir / "error_memory.jsonl.gz")
    sol_rows = load_jsonl(bdir / "solution_memory.jsonl.gz")

    eval_molds = [r for r in kpi_rows if r["split"] == "eval"]
    assert len(eval_molds) == 513 and all(int(r["auftrag_jahr"]) >= 2020 for r in eval_molds)

    metrics = _load_decision_metrics(mpath)
    sol_by_wz: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sol_rows:
        if s["split"] == "eval" and s.get("werkzeug_id"):
            sol_by_wz[str(s["werkzeug_id"])].append(s)
    err_by_wz: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in err_rows:
        if e["split"] == "eval" and e.get("werkzeug_id"):
            err_by_wz[str(e["werkzeug_id"])].append(e)

    graph_curve = _empirical_rolling_coverage(err_rows)
    be = _break_even_alpha(
        eval_molds, sol_by_wz, err_by_wz, graph_curve,
        accuracy=metrics["accuracy"], fp_rate=metrics["fp_rate"],
        fn_rate=metrics["fn_rate"], abstention_rate=metrics["abstention_rate"],
    )
    bands: dict[str, Any] = {}
    for idx, (bname, alpha) in enumerate(ALPHA_SWEEP):
        bands[bname] = _evaluate_band(
            eval_molds, sol_by_wz, err_by_wz, graph_curve,
            alpha=alpha, accuracy=metrics["accuracy"], fp_rate=metrics["fp_rate"],
            fn_rate=metrics["fn_rate"], abstention_rate=metrics["abstention_rate"],
            pinn_fidelity=metrics["pinn_fidelity"], n_boot=n_boot, seed=seed + 1000 * (idx + 1),
        )
    regimes = {}
    for rname, ra, rfp, rfn, rab in (
        ("measured_hybrid", metrics["accuracy"], metrics["fp_rate"], metrics["fn_rate"], metrics["abstention_rate"]),
        ("conservative_85pct", 0.85, 0.06, 0.09, 0.10),
        ("noisy_baseline_70pct", 0.70, 0.12, 0.18, 0.12),
    ):
        regimes[rname] = _break_even_alpha(
            eval_molds, sol_by_wz, err_by_wz, graph_curve,
            accuracy=ra, fp_rate=rfp, fn_rate=rfn, abstention_rate=rab,
        )
    return {
        "n_eval_molds": len(eval_molds),
        "measured_inputs": metrics,
        "break_even_analysis": be,
        "regime_break_even_sensitivity": regimes,
        "graph_compounding_by_year": [graph_curve[yr] for yr in EVAL_YEARS],
        "sensitivity_bands": bands,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


if __name__ == "__main__":
    print(json.dumps(run_economic_sensitivity()["break_even_analysis"], indent=2))
