# Changelog

## Unreleased

### Changed (results)
- **New defaults: the method as described in the paper, with distances on the sphere.** An object is kept if
  L ≥ L* and Lλ ≥ L*λ (`inclusive_thresholds=True`; the published code used `>` for both), L is measured along the
  moment-based major axis through the wind-weighted centre of mass (`length_method="geodesic"`), and the moments scale
  east-west distances by cos(latitude) (`physical_metric=True`), so tilt, axis lengths and the direction L is measured
  in are true ones. On ERA5 DJF 1979/80-2019/20 the object count changes on 108 of 3701 days, the mean tilt goes from
  8.0 to 13.9 degrees and the mean major axis from 5073 to 3564 km; latitude, strength and mass change by under 0.2%.
- `EDJOParams.published()` (CLI `--published`) reproduces the published code exactly; it matches the published ERA5
  files on all 22586 days.

### Added
- `inclusive_thresholds` replaces `zonal_inclusive` (still accepted, with a `DeprecationWarning`) and also covers the
  length test. CLI: `--strict-thresholds`, `--no-physical-metric`.
- `edjo.object_geometry(u, lat, lon)`: outline, axes and length end points of every candidate object, for plotting.
- MIT licence (`LICENSE`), declared in the package metadata, `CITATION.cff` and the conda recipe.

### Fixed
- Grid-cell areas are computed after the grid is sorted, so no area file is needed for any input. Previously, a
  0..360 file (e.g. ERA5 from the CDS) cut to a domain such as 60W-0 gave the two edge columns widths of 300 and 151
  degrees, inflating `umass` (3.6x in the regression test) and shifting `lambdabar`/`umean` for objects that reach
  the domain edge.
- An area file (`area=` / `--area`) is matched to the wind grid by coordinate value, so its dimension names
  (`lat`/`lon` vs `latitude`/`longitude`), latitude order and longitude convention no longer have to match.
- `open_wind` treated CDO's `time_bnds(time, bnds)` as a second data variable, so every CDO-processed file needed
  `var=`; only variables on the latitude/longitude grid are now considered.
- `open_wind(lon_bounds=(west, east))` with west > east raised no error and selected the rest of the globe.
- A single-day xarray/Iris field lost its time stamp (`time` became `[0]`).
- CSV output from the CLI omitted days without objects; they now appear with `object = -1`
  (`EDJOResults.to_dataframe("all", include_empty=True)`).
- The CLI checked the output file extension only after the whole run.
- `n_jobs` follows the joblib convention (`-2` = all cores but one); `0` is an error. Previously any value below -1
  started a pool with one worker.
- Rotated-pole and projected grids (`rlat`/`rlon`, `x`/`y`) were accepted as geographic latitude/longitude, giving
  wrong areas and lengths; they are now rejected with a message to regrid.
- One-row or one-column domains failed with an `IndexError`; they now raise a clear `ValueError`.
- `examples/era5_north_atlantic.py` failed on macOS and Windows with `n_jobs=-1` (no `__main__` guard).

### Changed
- 1.3-3.5x faster per day (most at high resolution), with bit-identical results: prepared polygon in the legacy length
  check, and no full-field sort to order the objects. Data already in canonical order is no longer copied, and Iris
  float32 input stays float32.
- `open_wind` returns longitudes sorted in ascending -180..180 order.
- CI runs `ruff check` on `src/` and `tests/`, and the PyPI publish workflow runs the tests first.
- Tests no longer ignore every `RuntimeWarning`; only the legacy-code warnings are silenced, in the legacy test.

## 2.0.0

First release as an installable package (`pip install edjo`). Version 1.0 is the code archived on Zenodo with the paper.

### Added
- `edjo.find_edjos` for NumPy arrays, xarray DataArrays and Iris cubes; `edjo.open_wind` for netCDF/GRIB files.
- `EDJOResults` with `.all`, `.largest`, `.to_xarray()`, `.to_netcdf()` and `.to_legacy_npz()` (original file format).
- `edjo` command-line tool.
- Options from the methodology review: `length_method="geodesic"`, `zonal_inclusive`, `physical_metric`,
  `min_length_km="auto"`, and the `touches_boundary` diagnostic.
- Parallel processing over days (`n_jobs`).
- Test suite, including exact equivalence with the published code, and CI on Linux, macOS and Windows.

### Changed
- 20–60× faster on one core, with identical results under the default settings.
- Days without an object are NaN in all new outputs (zeros only in `to_legacy_npz`, for compatibility).
- Inputs are re-ordered internally, so latitude order and longitude convention no longer matter.
- Iris is optional.

### Fixed
- `ucrit="daily_mean"` used the first day's mean for every day.
- Zonal extent was wrong for domains crossing 0° longitude.
- The tilt of an exactly isotropic object was returned in radians.
- The minor axis length could be returned as a complex number.

### Repository
- The original scripts, including the driver that had been overwritten on `main`, are kept in `legacy/`.
