#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"
if [ ! -f "$ROOT_DIR/artifacts/raw_grid/seed_41/customers.csv" ]; then
  python scripts/prepare_oulad_anonymised_data.py \
    --project-root "$ROOT_DIR" \
    --zip-path "$ROOT_DIR/data/external/anonymisedData.zip" \
    --seeds 41,42,43
fi
python main.py --data-source existing --mode prepare-grid --project-root "$ROOT_DIR" --seeds 41,42,43
python main.py --data-source existing --mode train-variants --project-root "$ROOT_DIR" --seeds 41,42,43
python main.py \
  --data-source existing \
  --mode run-conformal \
  --project-root "$ROOT_DIR" \
  --seeds 41,42,43 \
  --scenario-families complaint-heavy,promotion-heavy,dormancy-heavy,seasonal-shift \
  --latencies 7 \
  --budgets 660000,1760000,3300000 \
  --burn-in-weeks 12 \
  --training-landmarks 12 \
  --decision-week-limit 16 \
  --bootstrap-iterations 300 \
  --partial-reopt-score-delta 0.10 \
  --partial-reopt-high-risk-threshold 0.80 \
  --partial-reopt-top-share 0.15 \
  --refresh-call-cap 0.15 \
  --alpha-grid 0.10,0.20 \
  --ensemble-size 5 \
  --conformal-min-cal-size 200 \
  --force
