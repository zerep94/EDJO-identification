# Changelog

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
- Grid-cell areas are computed after the grid is sorted, so no area file is needed for any input. Previously, a
  0..360 file cut to a domain such as 60W-0 gave the two edge columns widths of 300 and 151 degrees, inflating
  `umass` and shifting `lambdabar`/`umean` for objects that reach the domain edge.
- `ucrit="daily_mean"` used the first day's mean for every day.
- Zonal extent was wrong for domains crossing 0° longitude.
- The tilt of an exactly isotropic object was returned in radians.
- The minor axis length could be returned as a complex number.

### Repository
- The original scripts, including the driver that had been overwritten on `main`, are kept in `legacy/`.
