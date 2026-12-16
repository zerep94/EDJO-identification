# Changelog

## Unreleased (3.0.0)

### Removed (breaking)
- **One way of measuring an object.** `length_method` and `physical_metric` (and `EDJOParams.published()`, CLI
  `--published`, `--length-method`, `--physical-metric`) are gone. Tilt and axes always come from the wind- and
  area-weighted moments on the latitude/longitude map, and the length is always the great-circle distance along
  that same axis through the wind-weighted centre of mass, so the tilt and the line the length is measured along
  are the same axis. The thresholds (`ucrit`, `min_length_km`, `min_zonal_extent_deg`, `inclusive_thresholds`) are
  unchanged. Passing a removed option raises an error that says why.
  - The legacy (published code) length measured along a separate, unweighted pixel-space axis. On ERA5 DJF
    1979/80-2019/20, 60W-0, it differs from the reported tilt by a median of 0.6 degrees and changes the jet on
    0.5% of days, so it added a second definition without changing results.
  - The physical metric scales east-west distances by cos(latitude). It steepens almost every tilt (jet mean
    8 -> 14 degrees, s.d. 11 -> 19 degrees; > 10 degrees change on 30% of days) and mixes latitude into tilt. For
    broad or compact high-latitude objects the north-south spread then exceeds the east-west spread and the axis
    turns meridional although the flow is zonal: |tilt| > 60 degrees for 2.3% of objects (median 59 N) against
    0.1% on the map; 38% of objects with major/minor < 2 change by > 20 degrees.
  - Reproducing the published numbers exactly: `legacy/` in the repository, or edjo 2.x.
- `object_geometry` objects hold `length_km`, `geometry` (centroid, outline, length end points `ends`) and
  `accepted` directly, instead of one entry per length method (`o["legacy"]`, `o["geodesic"]`).

### Added
- `EDJOResults.primary(jump_penalty=0.05)` / `primary_index()`: one object per day chosen for continuity, so the
  selection does not flip between the branches of a split jet. For each run of consecutive days, the sequence that
  maximises the sum of log(Umass / largest Umass of the day) minus `jump_penalty` x the latitude changes is found
  by dynamic programming (`edjo.selection.best_path`). `jump_penalty=0` gives `largest`, which is unchanged. On ERA5
  DJF 1979/80-2019/20 (flood segmentation, 186 days with 2+ objects) it differs from `largest` on 30 days,
  day-to-day latitude jumps > 20 degrees fall from 27 to 13 and lag-1 autocorrelation rises from 0.90 to 0.93; the
  latitude distribution is unchanged (mean 46.38 -> 46.50 N, s.d. 6.87 -> 6.88). Most remaining jumps occur when a
  branch appears or disappears.
- Object tracking: `EDJOResults.tracks()`, `tracked()` (every object with `track_id`, `track_day`) and
  `track_summary()` (one row per track: start, end, lifetime, mean latitude/tilt/strength, mass, and the track it
  split from or merged into). Objects on consecutive days are linked by footprint overlap (shared cells / cells of
  the smaller object >= `min_overlap`, default 0.3) with a one-to-one matching (`edjo.tracking`); each object now
  carries a bit-packed `footprint` (not written to any output). ERA5 DJF: 128 tracks, median lifetime 14.5 days,
  about a quarter split from or merge into another track.
- `EDJOResults.track_primary()`: the object on the track with the greatest lifetime mass each day. On ERA5 it gives
  more jumps than `primary()` (24 vs 13 > 20 degrees), because when a large object breaks up the track follows the
  piece that overlaps most, which may be the weaker one; `primary()` is the recommended continuity choice.
- `examples/era5_jet_selection.py`: statistics and daily time series of the three selections.

## 2.1.0 (2026-12-08)

**Results change with the default settings.** To get the 2.0.0 (published-code) results, pass
`params=edjo.EDJOParams.published()` to `find_edjos`, or `--published` on the command line.

### Changed (results)
- **New defaults: the method as described in the paper.** An object is kept if L ≥ L* and Lλ ≥ L*λ
  (`inclusive_thresholds=True`; the published code used `>` for both), and L is the great-circle distance along the
  moment-based major axis through the wind-weighted centre of mass (`length_method="geodesic"`). Tilt and axes are
  still taken on the latitude/longitude map (`physical_metric=False`): true-distance moments turn the major axis of
  broad high-latitude objects meridional. On ERA5 DJF 1979/80-2019/20 the object count changes on 79 of 3701 days
  (no-EDJO days 1.68% -> 1.57%, two or more 4.86% -> 5.03%); mean latitude 46.53 -> 46.38 N, tilt 7.96 -> 8.03 degrees.
- `EDJOParams.published()` (CLI `--published`) reproduces the published code exactly; it matches the published ERA5
  files on all 22586 days.

### Added
- `inclusive_thresholds` replaces `zonal_inclusive` (still accepted, with a `DeprecationWarning`) and also covers the
  length test. CLI: `--strict-thresholds`, `--physical-metric`.
- `edjo.object_geometry(u, lat, lon)`: outline, axes and length end points of every candidate object, for plotting.
- User guide, `docs/GUIDE.md`: installation, preparing the data, Python and command-line use, settings, outputs and
  troubleshooting.
- Example scripts: `examples/era5_paper_figures.py` (DJF distributions, scatter plots and time series from a results
  file) and `examples/plot_edjo_objects.py` (maps of objects with their axes and length end points, published code
  vs default); `benchmarks/plot_old_vs_new.py` compares the package with the original code on synthetic data and ERA5.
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
- The README no longer states that the package is on PyPI or conda-forge; it explains installing from GitHub.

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
