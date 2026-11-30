# Synthetic Benchmark Provenance & Anonymization Statement

## 100% Synthetic Composite Enterprise Model
The **PrecisionMold AG / PMB-Plant-A** benchmark models twelve years (`2012–2024`) of precision multi-cavity injection-mold manufacturing operations (1,372 custom molds, 35 OCEL-aligned production steps, 28 recurring error classes, 19,792 EUROMAP-63 press start-up cycles, 34,834 CMM micrometer inspections, and 1,421 zero-leakage shift transcripts).

- **Zero real company names, client records, or internal documents:** Every entity, customer, supplier, machine OEM alias (`PressOEM-A`, `HSC-CNC`, `CMM-OEM-A`, `SteelOEM-A`, etc.), plant site (`Plant-South`, `Plant-Asia`, `Plant-Alpine`), and `.example` email domain is fully synthetic and anonymized.
- **Zero worker PII (`BetrVG §87` / GDPR):** No real employee names, personal emails, or worker-level performance scoring identifiers appear in the benchmark or model inputs.
- **Strict walk-forward temporal isolation:**
  - **Build / Train split (`2012–2019`):** 859 molds (`283` EUROMAP-63 commissioning physics trajectories).
  - **Held-out Evaluation split (`2020–2024`):** 513 strictly unseen molds (`159` EUROMAP-63 commissioning trajectories), with **zero `werkzeug_id` overlap**.

## Repository vs. GitHub Release Assets
- **Directly in Git (`benchmark/`):** All curated JSON/JSONL/JSONL.GZ datasets needed to run `pytest`, execute the public baselines (`B2` TF-IDF Ridge, Classical 6-shot VP-NLLS & Empirical-Bayes ODE), and verify Tables 2, 3, and 4 offline (`< 10 MB` total).
- **GitHub Release Asset (`v0.1.0`):** The full scrubbed, `VACUUM`-compacted operational SQLite archive (`precisionmold-sqlite-v0.1.0.tar.gz` containing `welt.sqlite`, `modell.sqlite`, `katalog.sqlite`, and `betrieb.sqlite`, plus `SHA256SUMS.txt`) can be downloaded and verified via `python benchmark/download_sqlite_release.py`.
