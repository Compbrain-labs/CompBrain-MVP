# CompBrain MVP · PrecisionMold Synthetic Benchmark & Evaluation Harness

[![Verify Paper & Tests](https://github.com/Compbrain-labs/CompBrain-MVP/actions/workflows/ci.yml/badge.svg)](https://github.com/Compbrain-labs/CompBrain-MVP/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Data: CC-BY-4.0](https://img.shields.io/badge/Benchmark%20Data-CC--BY--4.0-green.svg)](DATA_LICENSE)
[![Paper](https://img.shields.io/badge/Paper-manuscript__mvp.pdf-red.svg)](paper/manuscript_mvp.pdf)

Official public benchmark, evaluation harness, open baselines, raw experimental outputs, and reproducible paper artifacts for:

> **CompBrain MVP: Causal Process Mining and Physics-Informed Operational Memory for Industrial Manufacturing**
> Paul Spenlen, Christopher Mertens · Düsseldorf, 2026 · [`paper/manuscript_mvp.pdf`](paper/manuscript_mvp.pdf)

![CompBrain MVP operational memory pipeline: read-only factory sources, six-question alignment, four-bucket local search index, and typed causal property graph under a strict 2012-2019 vs. 2020-2024 temporal split.](paper/figures/mvp_fig2_data_memory_pipeline.png)

---

## What Is Public vs. Private

To guarantee full scientific verifiability while keeping commercial implementation IP private, this repository exposes the complete evaluation surface:

| Layer | Visibility | Included Here |
| --- | --- | --- |
| **Evaluation Harness & Public Baselines** | **Public** | Pure-NumPy scoring (`scoring.py`), exact statistics (`stats.py`), public baselines (`B2` TF-IDF+Ridge, 6-shot Variable Projection & Empirical-Bayes ODE), and the 5-year economic sensitivity model (`economics.py`). |
| **Raw Outputs & Paper Artifacts** | **Public** | Per-example raw prediction logs (`outputs/predictions/`), per-mold `n=159` physics CSV, verified metrics (`outputs/metrics/`), `paper/manuscript_mvp.pdf`, figures, and LaTeX tables. |
| **Synthetic Benchmark** | **Public** | 12-year PrecisionMold AG / PMB-Plant-A splits (`benchmark/`, strict `2012–2019` build vs. `2020–2024` unseen test) + full scrubbed operational SQLite archive on GitHub Release `v0.1.0`. |
| **Core Engine** | **Private** | Proprietary 6-Q alignment heuristics, causal graph construction, PINN/UDE training & weights, privacy censor / envelope encryption runtime, and production ERP/MES adapters. |

---

## Headline Verified Results (`2020–2024` Unseen Split)

All metrics below are independently verified directly from raw output logs and benchmark files by running `python -m compbrain_benchmark.verify_paper`:

- **Diagnostic Ablation (`n = 500`, zero error-code hints, uniform OOD gate):**
  - `B2` TF-IDF + Ridge (public baseline): **79.4%** (OOD AUROC `0.672`)
  - `S1` Raw FTS5 RAG: **72.4%** (OOD AUROC `0.802`)
  - `S2` Causal Graph + RAG: **86.0%** (OOD AUROC `0.641`)
  - `S3` **Full Hybrid (Graph + Live PINN):** **96.8%** `[95.2, 98.2]`, OOD AUROC **1.000**, False Stops **0.2%** (`+54` flips vs. `S2`, exact McNemar $p < 10^{-15}$)
- **Ambiguous Physics-Decisive Commissioning Forks (`n = 120`, identical shift text):**
  - `B2` / `S1` / `S2`: **50.0%** (coin-flip ceiling)
  - `S3` **Full Hybrid + Live PINN:** **96.7%** `[93.3, 99.2]` (`+56` flips vs. `S2`, $p = 3.18 \times 10^{-15}$)
- **Early-Cycle Press Thermal Settling (`n = 159` unseen molds, first 6 shots only):**
  - **Gray-Box UDE (Ours):** `0.0870 s` MAE (`6→24`), inverse settling correlation $r(\hat{\tau}, \text{pf}) = +0.9566$, non-exponential thermal-drift MAE `0.1037 s` (`-63.6%` vs. classical 6-shot VP-NLLS `0.2851 s`)
  - **Classical 6-Shot VP-NLLS (public baseline):** `0.0827 s` MAE clean, `r = +0.8734`
- **5-Year Decision-Coupled Economic Sensitivity (`n = 513` unseen molds):**
  - Explicit asymmetric FN/FP/review penalties deducted upfront (`€181,426` over 5 years)
  - Break-even organizational adoption: **$\alpha^* = 8.79\%$**
  - Base adoption ($\alpha = 50\%$): **+€850,161** net 5-year savings `[€773,489, €928,238]` (`-16.6%` delay, `-20.3%` rework loops, `-22.5%` time to diagnosis)

![Headline evaluation results on the unseen 2020-2024 split: diagnostic ablation (n=500) and physics forks (n=120), 5-year net economic savings across operational adoption rates, and annual causal memory growth.](paper/figures/mvp_fig5_evaluation_economics.png)

---

## Quickstart (Pure NumPy · CPU-Only · ~15 Seconds)

```bash
git clone https://github.com/Compbrain-labs/CompBrain-MVP.git
cd CompBrain-MVP
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run test suite (temporal isolation, zero hint leakage, exact table reproduction)
pytest -q

# 2. Independently verify Tables 2, 3, and 4 from raw outputs & public baselines
python -m compbrain_benchmark.verify_paper
```

### Evaluate Your Own Model on Our Benchmark
Save your model's predictions as a JSONL file with `{"id": "...", "raw_output": "...", "anomaly_score": 0.12}` per row and score it directly with the official harness:

```bash
python -m compbrain_benchmark.scoring \
  --suite benchmark/eval_sanitized.jsonl \
  --predictions path/to/your_predictions.jsonl
```

### Optional: Download the Full Operational SQLite Release (`v0.1.0`)
Everything needed for `pytest` and `verify_paper` is already included in `benchmark/`. To download and SHA-256 verify the full 4-database operational SQLite archive (`welt.sqlite`, `modell.sqlite`, `katalog.sqlite`, `betrieb.sqlite`) attached to Release `v0.1.0`:

```bash
python benchmark/download_sqlite_release.py
```

---

## Synthetic Benchmark Provenance

The **PrecisionMold AG / PMB-Plant-A** benchmark is a **100% synthetic, anonymized composite model** derived strictly from public engineering references and open industrial standards (IEC 62264, OCEL 2.0, EUROMAP 63), containing **zero real company names, zero proprietary client records, zero confidential internal documents, and zero personal employee identifiers** (`BetrVG §87` / GDPR compliant). See [`benchmark/DATA_PROVENANCE.md`](benchmark/DATA_PROVENANCE.md) for full details.

---

## Citation

Use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff)) or:

```bibtex
@misc{spenlen2026compbrain,
  title  = {CompBrain MVP: Causal Process Mining and Physics-Informed Operational Memory for Industrial Manufacturing},
  author = {Spenlen, Paul and Mertens, Christopher},
  year   = {2026},
  url    = {https://github.com/Compbrain-labs/CompBrain-MVP}
}
```

## License
- **Evaluation harness, baselines, and scripts (`src/`, `tests/`, `reproduce/`):** [Apache-2.0](LICENSE)
- **Synthetic benchmark datasets, raw outputs, and paper artifacts (`benchmark/`, `outputs/`, `paper/`):** [CC-BY-4.0](DATA_LICENSE)
- Note on edge LLM benchmarks: Standalone edge evaluations in `outputs/metrics/live_eval_report.json` benchmarked `Qwen2.5-3B-Instruct` under its non-commercial research license; no model weights are distributed in this repository.
