"""Public open baselines for the CompBrain MVP benchmark (pure NumPy, strictly <=2019).

Includes:
1. ``TfidfRidgeBaseline`` (``B2_tfidf_linear_ml`` in Table 3):
   Pure-NumPy unigram+bigram TF-IDF + L2 multi-class Ridge + cosine-similarity OOD gate
   calibrated strictly on ``<=2019`` records (zero proprietary graph/PINN code).
2. ``fit_single_vp_nlls`` & ``evaluate_classical_ode_baselines`` (Table 2 classical baselines):
   Exact 6-shot Variable Projection NLLS (Golub & Pereyra, 1973) and 2-parameter
   Empirical-Bayes MAP ODE fit on EUROMAP-63 press warm-up cycles.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from compbrain_benchmark.io_utils import load_json, load_jsonl, repo_root
from compbrain_benchmark.stats import bootstrap_ci, pearson_r

_TOKEN_RE = re.compile(r"[a-zA-ZäöüÄÖÜß][a-zA-ZäöüÄÖÜß0-9_]{1,}")

FORK_PAIRS: dict[str, tuple[str, str]] = {
    "queue_vs_rework": ("S-25", "S-15"),
    "internal_cad_vs_customer_eco": ("S-16", "S-17"),
    "oversize_vs_hvac_drift": ("S-24", "S-28"),
    "physics_commissioning_vs_commercial_drift": ("S-28", "S-24"),
}

# Subsystem 1 physics constants (EUROMAP-63 commissioning)
CHANNEL_SCALES: tuple[float, float, float] = (0.20, 0.80, 0.06)
DATA_CHANNEL_WEIGHTS: tuple[float, float, float] = (1.55, 0.42, 1.03)
OBSERVED_EARLY_CYCLES: int = 6
ASYMPTOTE_CYCLE: float = 45.0
TAU_SEARCH_BOUNDS: tuple[float, float] = (1.0, 12.0)


def _infer_output_schema(user_prompt: str) -> str:
    header = user_prompt.split("\n\n", 1)[0].lower()
    if "6-question" in header:
        return "6q"
    if "solution playbook" in header:
        return "solution"
    if "fork disambiguation" in header:
        return "fork"
    return "triage"


def parse_prompt_input(user_prompt: str) -> dict[str, Any]:
    """Parse strictly input-side structured fields from ``user_prompt`` alone."""
    parts = user_prompt.split("\n\n", 1)
    header = parts[0]
    body = parts[1] if len(parts) > 1 else user_prompt

    def _m(pattern: str, text: str = body, flags: int = 0) -> str | None:
        m = re.search(pattern, text, flags)
        return m.group(1).strip() if m else None

    step_m = re.search(r"Step[:\s]+(\d+)\s*\(([^)]+)\)", body)
    note_m = re.search(
        r"(?:Shopfloor Transcript / Note|Transcript / Field Note|Field Observation|Shopfloor Note):\s*\n(.*)",
        body,
        re.DOTALL,
    )
    note_clean = re.sub(r"\[[^\]]+\]:\s*", "", note_m.group(1).strip()).strip() if note_m else ""
    delay_m = re.search(r"(?:delay=|Observed Delay:\s*)(\d+)d", body)
    margin_m = re.search(r"margin_delta=(-?[0-9.]+)\s*EUR", body)
    cmm_m = re.search(r"(?:cmm_nio=|CMM n\.i\.O\.:\s*)(\d+)", body)

    return {
        "schema_type": _infer_output_schema(user_prompt),
        "werkzeug_id": _m(r"(?:Mold ID|Mold):\s*(WZ-\d+)"),
        "error_id": _m(r"(?:Error ID|Event Ref):\s*([A-Z0-9\-]+)"),
        "modality": _m(r"(?:Detection Modality|Detected via|Modality):\s*([a-z0-9_]+)"),
        "raw_ref": _m(r"Raw Ref:\s*([^\|\n]+)") or _m(r"Detected via:\s*[a-z0-9_]+\s*\(([^)]+)\)"),
        "timestamp": _m(r"Timestamp:\s*([0-9\-]+)"),
        "sensor_id": _m(r"Sensor/Source:\s*([^\n]+)"),
        "location": _m(r"Location:\s*([^\|]+?)(?:\s*\||$)", flags=re.MULTILINE)
        or _m(r"Area:\s*([^\|]+?)(?:\s*\||$)", flags=re.MULTILINE),
        "machine_id": _m(r"Machine:\s*([A-Z0-9\-]+)"),
        "feature": _m(r"(?:Feature|Physical Target|Reported Subsystem):\s*([^\n]+)"),
        "symptom": _m(r"Observed Symptom:\s*([^\n]+)"),
        "measured_line": _m(r"Measured:\s*([^\n]+)"),
        "validation_status": _m(r"status=([a-z_]+)"),
        "reviewer": _m(r"reviewer=([^\n]+)"),
        "fork_type_prompt": _m(r"Fork Disambiguation\s*\(([^)]+)\)", text=header),
        "step_id": int(step_m.group(1)) if step_m else None,
        "step_desc": step_m.group(2).strip() if step_m else None,
        "delay_days": int(delay_m.group(1)) if delay_m else 0,
        "margin_delta_eur": float(margin_m.group(1)) if margin_m else 0.0,
        "cmm_nio": int(cmm_m.group(1)) if cmm_m else 0,
        "note_clean": note_clean,
    }


def _extract_content_text(fields: dict[str, Any]) -> str:
    txt = f"{fields.get('feature') or ''} {fields.get('symptom') or ''} {fields.get('note_clean') or ''}"
    txt = re.sub(r"\b(?:WZ|ERR|ME|AL|SOL|M)-\d[\w\-]*\b", " ", txt)
    txt = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", txt)
    txt = re.sub(r"\bS-\d{2}\b", " ", txt)
    return txt


class TfidfRidgeBaseline:
    """Public Baseline B2: Pure-NumPy TF-IDF + L2 Multi-Class Ridge (strictly <=2019)."""

    def __init__(
        self,
        train_examples: list[dict[str, Any]],
        process_map: dict[str, Any],
        *,
        l2_lambda: float = 1.0,
    ) -> None:
        assert all(int(e["auftrag_jahr"]) <= 2019 for e in train_examples), "Temporal leakage in train split!"
        self.step_by_id = {int(s["step_id"]): s for s in process_map["steps"]}
        self.ec_meta = {e["error_class_id"]: e for e in process_map["error_classes"]}

        train_id = [e for e in train_examples if e["task_type"] != "open_world_abstention"]
        train_stealth = [e for e in train_examples if e.get("ood_subtype") == "stealth_physical_ood"]
        train_norm = train_id + train_stealth

        doc_freq: Counter[str] = Counter()
        norm_toks: list[list[str]] = []
        for ex in train_norm:
            toks = self._tokenize(_extract_content_text(parse_prompt_input(ex["messages"][1]["content"])))
            norm_toks.append(toks)
            for t in set(toks):
                doc_freq[t] += 1

        n_docs = len(norm_toks)
        vocab_terms = [t for t, df in sorted(doc_freq.items()) if df >= 2]
        self.vocab = {t: i for i, t in enumerate(vocab_terms)}
        self.idf = np.asarray(
            [math.log((1.0 + n_docs) / (1.0 + doc_freq[t])) + 1.0 for t in vocab_terms],
            dtype=np.float64,
        )

        x_norm = np.vstack([self._vectorize(ts) for ts in norm_toks])
        x_id = x_norm[: len(train_id)]
        x_stealth = x_norm[len(train_id) :]

        self.ec_classes = sorted({str(e["error_class_id"]) for e in train_id})
        self.ec_to_idx = {c: i for i, c in enumerate(self.ec_classes)}
        y_ec = np.zeros((len(train_id), len(self.ec_classes)), dtype=np.float64)
        for i, ex in enumerate(train_id):
            y_ec[i, self.ec_to_idx[str(ex["error_class_id"])]] = 1.0
        self.w_ec = x_id.T @ np.linalg.solve(x_id @ x_id.T + l2_lambda * np.eye(len(train_id)), y_ec)

        sol_idx = [i for i, e in enumerate(train_id) if e["task_type"] == "solution_playbook_workflow"]
        x_sol = x_id[sol_idx]
        sol_targets = [str(json.loads(train_id[i]["messages"][2]["content"])["action_class"]) for i in sol_idx]
        self.ac_classes = sorted(set(sol_targets))
        self.ac_to_idx = {c: i for i, c in enumerate(self.ac_classes)}
        y_ac = np.zeros((len(sol_idx), len(self.ac_classes)), dtype=np.float64)
        for k, ac in enumerate(sol_targets):
            y_ac[k, self.ac_to_idx[ac]] = 1.0
        self.w_ac = x_sol.T @ np.linalg.solve(x_sol @ x_sol.T + l2_lambda * np.eye(len(sol_idx)), y_ac)

        centroids = []
        for c in self.ec_classes:
            idxs = [i for i, e in enumerate(train_id) if str(e["error_class_id"]) == c]
            mu = x_id[idxs].mean(axis=0)
            mu /= max(float(np.linalg.norm(mu)), 1e-12)
            centroids.append(mu)
        if x_stealth.shape[0] > 0:
            mu_st = x_stealth.mean(axis=0)
            mu_st /= max(float(np.linalg.norm(mu_st)), 1e-12)
            centroids.append(mu_st)
        self.centroids = np.vstack(centroids)
        self.cos_sim_threshold = float(np.quantile((x_id @ self.centroids.T).max(axis=1), 0.05))

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        words = [w.lower() for w in _TOKEN_RE.findall(text) if len(w) >= 2]
        return words + [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]

    def _vectorize(self, toks: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        for t in toks:
            idx = self.vocab.get(t)
            if idx is not None:
                vec[idx] += 1.0
        if float(vec.sum()) > 0.0:
            vec = np.log1p(vec) * self.idf
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
        return vec

    def predict(self, user_prompt: str, *, apply_ood_gate: bool = True) -> tuple[str, float]:
        fields = parse_prompt_input(user_prompt)
        x = self._vectorize(self._tokenize(_extract_content_text(fields)))
        max_cos = float(np.max(self.centroids @ x)) if float(np.linalg.norm(x)) > 0.0 else 0.0
        anomaly_score = 1.0 - max_cos

        ec_scores = x @ self.w_ec
        pred_ec = self.ec_classes[int(np.argmax(ec_scores))]
        pred_ac = self.ac_classes[int(np.argmax(x @ self.w_ac))]

        if apply_ood_gate and max_cos < self.cos_sim_threshold:
            step_id = fields.get("step_id")
            unk_step = step_id is None or step_id not in self.step_by_id
            flags = ["UNKNOWN_COMPONENT", "UNKNOWN_ERROR_MODE"] + (["UNKNOWN_STEP"] if unk_step else [])
            return (
                json.dumps(
                    {
                        "abstained": True,
                        "component_id": "UNKNOWN_COMPONENT",
                        "error_class_id": "UNKNOWN_ERROR_MODE",
                        "step_id": "UNKNOWN_STEP" if unk_step else step_id,
                        "is_unknown_node": True,
                        "unknown_flags": flags,
                        "action_class": "escalate_unknown",
                        "decision_rationale": f"TF-IDF cosine {max_cos:.3f} < {self.cos_sim_threshold:.3f}.",
                    },
                    ensure_ascii=False,
                ),
                anomaly_score,
            )

        schema = fields["schema_type"]
        step_id = fields.get("step_id")
        step_info = self.step_by_id.get(step_id, {}) if isinstance(step_id, int) else {}
        ec_info = self.ec_meta.get(pred_ec, {})

        if schema == "6q":
            out = {
                "error_id": fields.get("error_id") or "ERR-DISTILLED",
                "werkzeug_id": fields.get("werkzeug_id"),
                "q1_how_detected": {"modality": fields.get("modality") or "erp_ocel_event", "raw_ref": fields.get("raw_ref") or "unknown"},
                "q2_where_physical": {"machine_id": fields.get("machine_id") or "unknown", "physical_feature": fields.get("feature") or "unknown"},
                "q3_process_map_node": {"step_id": step_id if step_id is not None else "UNKNOWN_STEP", "step_name": step_info.get("name", "unknown")},
                "q4_downstream_chain_impact": {"blocked_steps": [step_id] if isinstance(step_id, int) else []},
                "q5_kpi_impact": {"delay_days": fields.get("delay_days", 0), "margin_delta_eur": fields.get("margin_delta_eur", 0.0)},
                "q6_root_cause_and_validation": {"error_class_id": pred_ec, "error_class_name": ec_info.get("name", pred_ec)},
            }
        elif schema == "solution":
            out = {
                "action_class": pred_ac,
                "physical_target": fields.get("feature") or "PrecisionMold asset",
                "prerequisites": ["Verify step state and inspection logs"],
                "steps": ["Execute standard validated playbook"],
                "validation_gate": "QS (A8) sign-off",
                "measured_kpi_recovery": {"delay_days_saved_est": 1.0},
                "reusable_rule_id": f"ML-RIDGE-{pred_ec}",
            }
        elif schema == "fork":
            ft = fields.get("fork_type_prompt") or "queue_vs_rework"
            c1, c2 = FORK_PAIRS.get(ft, ("S-15", "S-25"))
            s1 = float(ec_scores[self.ec_to_idx[c1]]) if c1 in self.ec_to_idx else -1e9
            s2 = float(ec_scores[self.ec_to_idx[c2]]) if c2 in self.ec_to_idx else -1e9
            sel, rej = (c1, c2) if s1 >= s2 else (c2, c1)
            out = {
                "selected_error_class": sel,
                "rejected_alternative": rej,
                "fork_type": ft,
                "is_rework": sel in {"S-15", "S-16", "S-17", "S-24"},
                "is_billable_to_customer": sel == "S-17",
                "requires_steel_rework": sel in {"S-15", "S-16", "S-17"}
                or (sel == "S-24" and ft != "physics_commissioning_vs_commercial_drift"),
                "recommended_action_class": ("parameter_retune" if sel == "S-28" else "capacity_reroute")
                if ft == "physics_commissioning_vs_commercial_drift"
                else str(self.ec_meta.get(sel, {}).get("default_action_class") or "capacity_reroute"),
                "decision_rationale": f"TF-IDF Ridge score ({sel} vs {rej}).",
            }
        else:
            out = {
                "abstained": False,
                "component_id": fields.get("machine_id") or "M-GENERIC",
                "error_class_id": pred_ec,
                "step_id": step_id if step_id is not None else 25,
                "unknown_flags": [],
                "action_class": pred_ac,
                "decision_rationale": f"TF-IDF Ridge closed-world match ({pred_ec}).",
            }
        return json.dumps(out, ensure_ascii=False), anomaly_score


# ---------------------------------------------------------------------------
# Public Classical Physics Baselines: 6-Shot Variable Projection & EB MAP ODE
# ---------------------------------------------------------------------------

def fit_single_vp_nlls(
    i_obs: np.ndarray,
    y_obs: np.ndarray,
    *,
    prior_mu: float | None = None,
    prior_sigma: float | None = None,
    obs_sigma: float | None = None,
    tau_bounds: tuple[float, float] = TAU_SEARCH_BOUNDS,
) -> tuple[float, np.ndarray]:
    """Exact 1D Variable-Projection NLLS (Golub-Pereyra 1973) or Empirical-Bayes MAP fit."""
    scales = np.asarray(CHANNEL_SCALES, dtype=np.float64)
    w = np.asarray(DATA_CHANNEL_WEIGHTS, dtype=np.float64)
    ys = np.asarray(y_obs, dtype=np.float64) / scales[None, :]
    iv = np.asarray(i_obs, dtype=np.float64)

    def obj(tau: float) -> float:
        e = np.exp(-iv / tau)
        a = (e @ ys) / float(np.dot(e, e))
        resid = ys - np.outer(e, a)
        loss = float(np.sum(w[None, :] * (resid**2)))
        if prior_mu is not None and prior_sigma is not None and obs_sigma is not None:
            loss += (obs_sigma**2) * ((tau - prior_mu) / prior_sigma) ** 2
        return loss

    grid = np.linspace(tau_bounds[0], tau_bounds[1], 331)
    idx = int(np.argmin([obj(float(t)) for t in grid]))
    lo, hi = float(grid[max(0, idx - 1)]), float(grid[min(len(grid) - 1, idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(35):
        c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
        if obj(c) < obj(d):
            hi = d
        else:
            lo = c
    tau_star = 0.5 * (lo + hi)
    e_star = np.exp(-iv / tau_star)
    a_star = ((e_star @ ys) / float(np.dot(e_star, e_star))) * scales
    return tau_star, a_star


def evaluate_classical_ode_baselines(
    dataset_path: Path | None = None,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run public 6-shot VP-NLLS and Empirical-Bayes ODE baselines on ``physics_commissioning_molds.jsonl.gz``."""
    dpath = dataset_path or (repo_root() / "benchmark/physics_commissioning_molds.jsonl.gz")
    records = load_jsonl(dpath)
    train_recs = [r for r in records if r["split"] == "train"]
    eval_recs = [r for r in records if r["split"] == "eval"]
    assert all(int(r["auftrag_jahr"]) <= 2019 for r in train_recs)
    assert all(int(r["auftrag_jahr"]) >= 2020 for r in eval_recs)

    # Fit Empirical-Bayes prior strictly on <=2019 24-cycle trajectories
    scales = np.asarray(CHANNEL_SCALES, dtype=np.float64)
    w = np.asarray(DATA_CHANNEL_WEIGHTS, dtype=np.float64)
    taus_tr, res_vars = [], []
    for r in train_recs:
        iv = np.asarray(r["full_cycles_i"], dtype=np.float64)
        yv = np.asarray(r["full_fields_24x3"], dtype=np.float64)
        tm, am = fit_single_vp_nlls(iv, yv)
        taus_tr.append(tm)
        resid_s = (yv - np.outer(np.exp(-iv / tm), am)) / scales[None, :]
        res_vars.append(float(np.mean(w[None, :] * (resid_s**2))))
    eb_prior = {
        "mu_tau": float(np.mean(taus_tr)),
        "sigma_tau": float(max(np.std(taus_tr, ddof=1), 0.15)),
        "obs_sigma": float(max(math.sqrt(float(np.mean(res_vars))), 1e-3)),
    }

    results: dict[str, Any] = {"n_train": len(train_recs), "n_eval": len(eval_recs)}
    pf_oracle = np.asarray([float(r["verification_oracle"]["hidden_process_factor"]) for r in eval_recs])
    for name, use_eb in (("classical_vp_nlls_6shot", False), ("empirical_bayes_ode_6shot", True)):
        maes, asym, taus = [], [], []
        for r in eval_recs:
            iv = np.asarray(r["full_cycles_i"], dtype=np.float64)
            yv = np.asarray(r["full_fields_24x3"], dtype=np.float64)
            t_soll = float(r["zykluszeit_soll_s"])
            tm, am = fit_single_vp_nlls(
                iv[:OBSERVED_EARLY_CYCLES],
                yv[:OBSERVED_EARLY_CYCLES],
                prior_mu=eb_prior["mu_tau"] if use_eb else None,
                prior_sigma=eb_prior["sigma_tau"] if use_eb else None,
                obs_sigma=eb_prior["obs_sigma"] if use_eb else None,
            )
            yp = np.outer(np.exp(-iv / tm), am)
            maes.append(float(np.mean(np.abs(yp[OBSERVED_EARLY_CYCLES:, 0] - yv[OBSERVED_EARLY_CYCLES:, 0])) * t_soll))
            asym.append(float(abs(am[0] * math.exp(-ASYMPTOTE_CYCLE / tm)) * t_soll))
            taus.append(tm)
        ci = bootstrap_ci(maes, n_boot=n_boot, seed=seed)
        results[name] = {
            "mae_6_to_24_s": round(ci["point"], 4),
            "mae_6_to_24_ci_95": [round(ci["ci_low"], 4), round(ci["ci_high"], 4)],
            "mae_i45_s": round(float(np.mean(asym)), 4),
            "tau_pearson_r_vs_pf": round(pearson_r(taus, pf_oracle), 4),
        }
    return results


def run_b2_baseline_eval(
    benchmark_dir: Path | None = None,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Train public B2 TF-IDF Ridge on <=2019 and evaluate on eval500 & fork120."""
    from compbrain_benchmark.scoring import evaluate_prediction_rows

    bdir = benchmark_dir or (repo_root() / "benchmark")
    pmap = load_json(bdir / "ideal_process_map.json")
    train_ex = load_jsonl(bdir / "train_sanitized.jsonl.gz")
    eval_ex = load_jsonl(bdir / "eval_sanitized.jsonl")
    fork_ex = load_jsonl(bdir / "physics_decisive_suite.jsonl")

    b2 = TfidfRidgeBaseline(train_ex, pmap)

    outs_500, anoms_500 = [], []
    for ex in eval_ex:
        o, a = b2.predict(str(ex["messages"][1]["content"]), apply_ood_gate=True)
        outs_500.append(o)
        anoms_500.append(a)

    outs_120 = [b2.predict(str(ex["messages"][1]["content"]), apply_ood_gate=False)[0] for ex in fork_ex]

    return {
        "eval_500": evaluate_prediction_rows(eval_ex, outs_500, anoms_500, n_boot=n_boot, seed=seed),
        "physics_fork_120": evaluate_prediction_rows(fork_ex, outs_120, None, n_boot=n_boot, seed=seed + 100),
    }
