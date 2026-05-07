# OULAD anonymisedData package notes

This directory keeps the original experiment-bed structure and adds an OULAD adapter.

## Data source

The bundled source archive is:

```bash
data/external/anonymisedData.zip
```

It is converted into the existing `artifacts/raw_grid/seed_xx/` schema by:

```bash
python scripts/prepare_oulad_anonymised_data.py \
  --project-root . \
  --zip-path data/external/anonymisedData.zip \
  --seeds 41,42,43
```

For a quick smoke conversion without processing the large `studentVle.csv`, add `--no-vle`.

## Important logic fixes included

1. `--data-source existing` was added so `prepare-grid`, `train-variants`, `run-paper`, and `run-conformal` reuse imported OULAD raw files instead of silently regenerating simulator data.
2. Partial re-optimization now uses absolute score movement plus decision-impact priority. The previous signed `fresh - stale` rule could miss large downward corrections and hurt target-overlap/value preservation.
3. `--partial-reopt-top-share 0.15` and `--refresh-call-cap 0.15` are upper caps, not exact quotas. The code no longer pads refresh calls to exactly 15%.
4. CRC-only and hierarchical refreshes are also capped by `--refresh-call-cap`; their call ratios can differ across alpha values and rules while remaining <= 15%.
5. The conformal experiment now writes hierarchical columns such as `hierarchical_optimization_call_ratio`, `hierarchical_full_refresh_value_ratio`, `hierarchical_to_recovery`, and `hierarchical_mar_recovery`.

## Recommended runs

```bash
bash scripts/run_oulad_full_paper.sh
bash scripts/run_conformal.sh
```
