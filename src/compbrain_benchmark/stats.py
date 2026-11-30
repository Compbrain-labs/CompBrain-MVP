"""Exact deterministic statistical tests & bootstrap CIs in pure NumPy/Python (Seed 42).

Zero SciPy dependency. Implements:
- ``wilcoxon_signed_rank``: tie-corrected paired Wilcoxon signed-rank test + rank-biserial ``r_rb``.
- ``mcnemar_exact``: exact log-space two-sided binomial McNemar test + Haldane odds ratio.
- ``bootstrap_ci`` / ``bootstrap_paired_diff_ci``: 10,000-sample deterministic percentile CIs.
- ``cohens_d_paired``: paired Cohen's ``d_z``.
- ``pearson_r``: exact Pearson correlation.
- ``compute_ood_auroc`` / ``compute_fpr_at_95_tpr``: tie-safe OOD ranking metrics.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _rankdata_average(values: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Assign 1-based average ranks to 1D array and return tie group sizes."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64), []
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    tie_sizes: list[int] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks_sorted[i:j] = avg_rank
        if j - i > 1:
            tie_sizes.append(j - i)
        i = j
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks, tie_sizes


def _exact_wilcoxon_two_sided_p(ranks: np.ndarray, w_obs: float) -> float:
    int_ranks = [round(2.0 * float(r)) for r in ranks]
    total = sum(int_ranks)
    w2 = round(2.0 * float(w_obs))
    dp: dict[int, int] = {0: 1}
    for r in int_ranks:
        nxt: dict[int, int] = {}
        for s, cnt in dp.items():
            nxt[s] = nxt.get(s, 0) + cnt
            nxt[s + r] = nxt.get(s + r, 0) + cnt
        dp = nxt
    tail_target = min(w2, total - w2)
    tail_cnt = sum(cnt for s, cnt in dp.items() if s <= tail_target)
    return float(min(1.0, 2.0 * tail_cnt / (1 << len(int_ranks))))


def wilcoxon_signed_rank(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    *,
    zero_tol: float = 1e-12,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test on ``d = x - y``."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.shape != ya.shape:
        raise ValueError(f"Shape mismatch: {xa.shape} vs {ya.shape}")
    n_pairs = int(xa.shape[0])
    diff = xa - ya
    d_nz = diff[np.abs(diff) > zero_tol]
    n_nz = int(d_nz.shape[0])

    if n_nz == 0:
        return {
            "n_pairs": n_pairs,
            "n_nonzero": 0,
            "w_stat": 0.0,
            "z_stat": 0.0,
            "p_value": 1.0,
            "r_rb": 0.0,
            "mean_diff": float(np.mean(diff)) if n_pairs else 0.0,
            "median_diff": float(np.median(diff)) if n_pairs else 0.0,
            "method": "degenerate_all_zero",
        }

    ranks, tie_sizes = _rankdata_average(np.abs(d_nz))
    w_plus = float(np.sum(ranks[d_nz > 0.0]))
    w_minus = float(np.sum(ranks[d_nz < 0.0]))
    w_stat = min(w_plus, w_minus)
    rank_total = w_plus + w_minus
    r_rb = float((w_plus - w_minus) / rank_total) if rank_total > 0.0 else 0.0

    mu = 0.25 * n_nz * (n_nz + 1.0)
    tie_corr = sum((t**3 - t) for t in tie_sizes) / 48.0
    var = (n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0)) / 24.0 - tie_corr
    sigma = math.sqrt(max(var, 1e-18))
    signed_delta = w_plus - mu
    cc = 0.5 if abs(signed_delta) >= 0.5 else 0.0
    z_stat = math.copysign(max(0.0, abs(signed_delta) - cc), signed_delta) / sigma

    if n_nz <= 20:
        p_val = _exact_wilcoxon_two_sided_p(ranks, w_stat)
        method = "exact_permutation"
    else:
        p_val = float(math.erfc(abs(z_stat) / math.sqrt(2.0)))
        method = "normal_approx_tie_cc"

    return {
        "n_pairs": n_pairs,
        "n_nonzero": n_nz,
        "w_stat": round(w_stat, 4),
        "z_stat": round(float(z_stat), 6),
        "p_value": float(p_val),
        "r_rb": round(r_rb, 6),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "method": method,
    }


def _log_binom_pmf_half(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)


def mcnemar_exact(b: int, c: int, *, n_total: int | None = None) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on discordant pair counts ``(b, c)``."""
    b_int, c_int = int(b), int(c)
    if b_int < 0 or c_int < 0:
        raise ValueError(f"Discordant counts must be non-negative, got b={b_int}, c={c_int}")
    n_disc = b_int + c_int
    if n_disc == 0:
        p_val = 1.0
        chi2_cc = 0.0
    else:
        k_min = min(b_int, c_int)
        log_terms = [_log_binom_pmf_half(n_disc, k) for k in range(k_min + 1)]
        max_lt = max(log_terms)
        tail_prob = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
        p_val = float(min(1.0, 2.0 * tail_prob))
        chi2_cc = float((max(0.0, abs(b_int - c_int) - 1.0) ** 2) / n_disc)

    return {
        "b_candidate_only": b_int,
        "c_baseline_only": c_int,
        "n_discordant": n_disc,
        "n_total": int(n_total) if n_total is not None else None,
        "chi2_cc": round(chi2_cc, 6),
        "p_value": float(p_val),
        "odds_ratio_haldane": round(float((b_int + 0.5) / (c_int + 0.5)), 4),
        "net_gain_count": b_int - c_int,
    }


def bootstrap_ci(
    values: np.ndarray | list[float],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
    stat: str = "mean",
) -> dict[str, Any]:
    """Deterministic percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = int(arr.shape[0])
    if n == 0:
        raise ValueError("Cannot bootstrap empty array")
    if stat not in {"mean", "median"}:
        raise ValueError(f"Unsupported stat={stat!r}")

    point = float(np.mean(arr)) if stat == "mean" else float(np.median(arr))
    if n == 1 or float(np.std(arr)) == 0.0:
        return {"point": point, "ci_low": point, "ci_high": point, "std_err": 0.0, "n": n, "n_boot": int(n_boot)}

    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        sample = arr[rng.integers(0, n, size=(m, n))]
        boot_stats[start : start + m] = np.mean(sample, axis=1) if stat == "mean" else np.median(sample, axis=1)

    return {
        "point": point,
        "ci_low": float(np.quantile(boot_stats, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_stats, 1.0 - alpha / 2.0)),
        "std_err": float(np.std(boot_stats, ddof=1)),
        "n": n,
        "n_boot": int(n_boot),
    }


def bootstrap_paired_diff_ci(
    x: np.ndarray | list[float],
    y: np.ndarray | list[float],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI on ``mean(x - y)`` and relative reduction ``(x - y) / x``."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.shape != ya.shape:
        raise ValueError(f"Shape mismatch: {xa.shape} vs {ya.shape}")
    ci_abs = bootstrap_ci(xa - ya, n_boot=n_boot, alpha=alpha, seed=seed, stat="mean")
    mean_x = float(np.mean(xa))
    rel_pct = float(100.0 * (mean_x - float(np.mean(ya))) / abs(mean_x)) if abs(mean_x) > 1e-12 else 0.0

    n = xa.shape[0]
    rng = np.random.default_rng(seed + 17)
    rel_boots = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 1000):
        m = min(1000, n_boot - start)
        idx = rng.integers(0, n, size=(m, n))
        mx = np.mean(xa[idx], axis=1)
        my = np.mean(ya[idx], axis=1)
        denom = np.where(np.abs(mx) > 1e-12, np.abs(mx), 1.0)
        rel_boots[start : start + m] = 100.0 * (mx - my) / denom

    return {
        **ci_abs,
        "rel_change_pct": round(rel_pct, 4),
        "rel_ci_low_pct": round(float(np.quantile(rel_boots, alpha / 2.0)), 4),
        "rel_ci_high_pct": round(float(np.quantile(rel_boots, 1.0 - alpha / 2.0)), 4),
    }


def cohens_d_paired(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> float:
    diff = np.asarray(x, dtype=np.float64).ravel() - np.asarray(y, dtype=np.float64).ravel()
    sd = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    return float(np.mean(diff) / sd) if sd > 1e-15 else 0.0


def pearson_r(x: np.ndarray | list[float], y: np.ndarray | list[float]) -> float:
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    xc = xa - np.mean(xa)
    yc = ya - np.mean(ya)
    denom = float(math.sqrt(float(np.sum(xc * xc) * np.sum(yc * yc))))
    return float(np.sum(xc * yc) / denom) if denom > 1e-15 else 0.0


def compute_ood_auroc(anomaly_scores: np.ndarray, is_ood: np.ndarray) -> float:
    """Exact tie-averaged Mann-Whitney AUROC (higher anomaly score = OOD)."""
    scores = np.asarray(anomaly_scores, dtype=np.float64).ravel()
    labels = np.asarray(is_ood, dtype=np.int64).ravel()
    pos_mask = labels == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks, _ = _rankdata_average(scores)
    auc = (float(np.sum(ranks[pos_mask])) - 0.5 * n_pos * (n_pos + 1.0)) / float(n_pos * n_neg)
    return float(max(0.0, min(1.0, auc)))


def compute_fpr_at_95_tpr(anomaly_scores: np.ndarray, is_ood: np.ndarray) -> float:
    """Conservative FPR at >= 95% TPR across unique score thresholds."""
    scores = np.asarray(anomaly_scores, dtype=np.float64).ravel()
    labels = np.asarray(is_ood, dtype=np.int64).ravel()
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return 1.0
    best_fpr = 1.0
    for thr in np.unique(scores)[::-1]:
        if float(np.mean(pos >= thr)) >= 0.95 - 1e-12:
            best_fpr = min(best_fpr, float(np.mean(neg >= thr)))
            break
    return float(best_fpr)
