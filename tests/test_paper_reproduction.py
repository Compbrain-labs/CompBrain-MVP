"""End-to-end verification that raw outputs & public baselines reproduce Tables 2, 3, and 4."""
from __future__ import annotations

from compbrain_benchmark.verify_paper import verify_all


def test_reproduce_paper_tables_2_3_4() -> None:
    res = verify_all(n_boot=2000, seed=42, run_live_b2=True)

    # Table 2: Physics surrogate (n = 159 unseen 2020-2024 molds)
    t2 = res["table2_physics"]
    assert t2["n_eval_molds"] == 159
    ude = t2["per_mold_csv_summary"]["ude_two_stage"]
    assert abs(ude["mae_6_to_24_s"] - 0.0870) < 0.0005
    assert abs(ude["tau_pearson_r_vs_pf"] - 0.9566) < 0.001
    assert abs(t2["stress_thermal_drift_mae_s"]["ude_two_stage"] - 0.1037) < 0.0005
    vp_live = t2["live_classical_ode_baselines"]["classical_vp_nlls_6shot"]
    assert abs(vp_live["mae_6_to_24_s"] - 0.0827) < 0.0005

    # Table 3: Zero-leakage 4-tier ablation (n = 500) & ambiguous physics forks (n = 120)
    t3 = res["table3_diagnostic_ablation"]
    s3_500 = t3["eval_500"]["S3_full_hybrid_graph_pinn"]
    assert abs(s3_500["overall_accuracy"] - 0.968) < 0.002
    assert abs(s3_500["ood_auroc"] - 1.000) < 0.001
    assert s3_500["false_abstention_rate"] <= 0.005

    s3_120 = t3["physics_fork_120"]["S3_full_hybrid_graph_pinn"]
    assert abs(s3_120["overall_accuracy"] - 0.9667) < 0.005
    assert t3["physics_fork_120_mcnemar_s3_vs_s2"]["net_gain_count"] == 56
    assert t3["physics_fork_120_mcnemar_s3_vs_s2"]["p_value"] < 1e-14

    # Public B2 baseline live run matches Table 3 closely
    b2_live = res["live_public_b2_baseline"]
    assert abs(b2_live["eval_500"]["overall_accuracy"] - 0.794) < 0.01
    assert abs(b2_live["physics_fork_120"]["overall_accuracy"] - 0.500) < 0.02

    # Table 4: 5-year decision-coupled economic sensitivity (n = 513 unseen molds)
    t4 = res["table4_economics"]
    assert t4["n_eval_molds"] == 513
    assert abs(t4["break_even_analysis"]["break_even_adoption_pct"] - 8.79) < 0.05
    base_net = t4["sensitivity_bands"]["base"]["economics_5yr"]["net_eur_savings"]
    assert abs(base_net - 850161.0) < 10.0
