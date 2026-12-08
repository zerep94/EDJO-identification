# Benchmarks and review experiments

These scripts compare the package with the original code in `../legacy/` and produce the numbers quoted in
`../docs/METHODOLOGY_REVIEW.md`. They need `scikit-image`, `shapely`, `geopy` and `scipy` (the legacy code's
dependencies); `iris_shim/` is a stub that lets the legacy `functions.py` import without Iris (the algorithm itself
never calls Iris).

```bash
# equivalence + timing: grid step (deg), number of days, optional thresholds, optional seed
python compare_with_legacy.py 2 1500
python compare_with_legacy.py 0.25 60 "{'ucrit':6,'min_length':1200,'min_zonal':10}"

# every experiment cited in the methodology review (a few minutes)
python review_experiments.py
```
