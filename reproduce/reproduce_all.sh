#!/usr/bin/env bash
set -euo pipefail

echo "==> Running CompBrain MVP Benchmark Test Suite"
pytest -q

echo "==> Verifying Paper Tables 2, 3, and 4 from Raw Outputs & Public Baselines"
python -m compbrain_benchmark.verify_paper
