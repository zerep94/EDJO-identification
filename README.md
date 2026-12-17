# EDJO: Eddy-Driven Jet Object identification

Identifies the eddy-driven jet as two-dimensional objects in daily 850 hPa zonal wind and characterises each one by
its latitude, longitude, tilt, strength and size using two-dimensional moment analysis.

![One EDJO on 25 January 2020: the object outline over the filtered wind, its centre of mass and its major and minor axes](docs/images/example_day.png)

*An example day (ERA5, 25 January 2020, 10-day low-pass 850 hPa zonal wind): one EDJO at 53.6°N with a tilt of 8°, its centre of mass and its major and minor axes.
Made with `examples/plot_edjo_objects.py`. Contains modified Copernicus Climate Change Service information (2020).*

This is the method of

> Perez, J., Maycock, A. C., Griffiths, S. D., Hardiman, S. C. and McKenna, C. M. (2024). A new characterisation of
> the North Atlantic eddy-driven jet using two-dimensional moment analysis. *Weather and Climate Dynamics*, 5,
> 1061–1078. https://doi.org/10.5194/wcd-5-1061-2024

## Installation

Install it from PyPI:

```bash
pip install edjo
```

or the development version from GitHub: `pip install "git+https://github.com/zerep94/EDJO-identification.git"`, or from a
local copy: `pip install -e ".[test]"`, or `conda env create -f environment.yml` for a full environment.
**[docs/GUIDE.md](docs/GUIDE.md)** walks through installation, preparing the data, running it from Python and the
command line, the settings, the outputs and common errors.

## Quick start

```python
import edjo

# Daily zonal wind, any lat/lon ordering, -180..180 or 0..360 longitudes
u = edjo.open_wind("era5_u_daily.nc", level=850, lat_bounds=(15, 75), lon_bounds=(-60, 0))

res = edjo.find_edjos(u, lowpass_filter=True)   # 61-day Lanczos, 10-day cut-off, as in the paper

res.largest        # pandas DataFrame, one row per day: the largest-mass object (NaN on days with none)
res.all            # one row per object
res.n_objects      # objects per day
res.to_netcdf("edjo_era5.nc")
```

`find_edjos` also accepts plain NumPy arrays (`find_edjos(u, lat, lon, time=...)`) and Iris cubes. Apply the
filter to a continuous daily series and select seasons afterwards; 30 days are lost at each end.

From the command line:

```bash
edjo era5_u_daily.nc --level 850 --filter -o edjo_era5.nc
edjo model_ua.nc --level 85000 --filter -j -1 -o model.csv      # all cores, one row per object (object=-1 on empty days)
edjo era5_u_daily.nc --filter -o ERA5_Ucrit8.npz                # original *_full.npz / *_lm.npz format
edjo --help
```

## Output

| Variable | Units | Meaning |
|---|---|---|
| `phibar`, `lambdabar` | degrees | Wind-weighted centre of mass (jet latitude φ and longitude λ) |
| `alpha` | degrees | Tilt of the major axis relative to a latitude circle; positive is SW–NE |
| `umean` | m s⁻¹ | Mean strength, Umass / area |
| `umass` | m³ s⁻¹ | Area-integrated zonal wind |
| `area` | m² | Object area |
| `major_axis_length`, `minor_axis_length` | km | 3 × RMS spread along each principal axis |
| `length_km` | km | Length: great-circle distance along the major axis, through the centre of mass, between the two points where it leaves the object's outline; objects are kept only if it is at least L* |
| `zonal_extent_deg` | degrees | Longitudinal extent of the object, between its westernmost and easternmost grid points; objects are kept only if it is at least L*λ |
| `width_km` | km | Great-circle distance across the object along the minor axis, through the centre of mass; measured like `length_km` |
| `umax`, `seed_lat`, `seed_lon` | m s⁻¹, degrees | Seed point (wind maximum) of the object |
| `touches_boundary` | 0/1 | Object reaches the domain edge, so its diagnostics may be truncated |

## Parameters

There is one way of measuring an object. It follows the paper; only the outline is a choice of this package. The tilt and axes come from the
wind- and area-weighted moments on the latitude/longitude map, and the length L is the great-circle distance (km)
along that same major axis, through the wind-weighted centre of mass, to where it leaves the object's outline. The
outline is the U* isoline of the wind, interpolated between grid points (`outline="cell"` uses the cell edges
instead). The paper describes the outline only as a contour enveloping the object's grid points, and the published
code drew it about one grid cell further out, so neither option reproduces it exactly. An object is kept if L ≥ L* **and** Lλ ≥ L*λ. Only the thresholds and the outline can be changed:

| Argument | Default | Meaning |
|---|---|---|
| `ucrit` | `8.0` | Wind threshold U* (m/s), or `"daily_mean"` |
| `min_length_km` | `1661` | Minimum length L*; `"auto"` computes it from the domain, as the paper motivates it: the length of a zonal jet along the most poleward row of grid points (1769 km if that is 74°N, 1661 km at 75°N) |
| `min_zonal_extent_deg` | `20` | Minimum longitudinal extent L*λ |
| `inclusive_thresholds` | `True` | L ≥ L* and Lλ ≥ L*λ (paper). `False`: `>` for both, as the published code |
| `lowpass_filter` | `False` | 61-day Lanczos filter with a 10-day cut-off |
| `n_jobs` | `1` | Worker processes; `-1` uses every core, `-2` all but one |

With `n_jobs` other than 1, put the call under `if __name__ == "__main__":` in scripts: on macOS and Windows the
worker processes re-import the script (see `examples/era5_north_atlantic.py`).

Grid-cell areas are computed exactly from the latitude/longitude grid, so no area file is needed. `area=` (CLI
`--area`) accepts one, matched to the wind grid by coordinate, only to reproduce results made with e.g. `cdo gridarea`.
Rotated-pole and projected grids are rejected: regrid to a regular latitude/longitude grid first.

`docs/METHODOLOGY_REVIEW.md` compares this with the published code.

## What changed from the original scripts

The published scripts are kept unchanged in `legacy/`, and the test suite checks that the package reproduces their
object diagnostics (latitude, longitude, tilt, strength, mass, area, axes) to a relative difference of 1e-9 on 1,000
synthetic days. That test switches the length check off: the length is measured differently from the published code
(see `docs/METHODOLOGY_REVIEW.md`).

**Speed.** The detection runs one connected-component pass per day instead of flooding from every maximum, the
moments are vectorised instead of looping over grid points in Python, and the length check intersects the axis line
with the outline in one call rather than building 1,000 point objects. Single core:

| Grid | Original | Package | Speed-up | 1959–2020 daily (22,600 days) |
|---|---|---|---|---|
| 2° (paper) | 8.6 ms/day | 0.43 ms/day | ×20 | 3.2 min → 10 s |
| 1° | 17 ms/day | 0.86 ms/day | ×19 | 6.3 min → 20 s |
| 0.25° (ERA5 native) | 137 ms/day | 2.3 ms/day | ×60 | 52 min → 52 s |

Days are independent, so `n_jobs` scales close to linearly on top of this.

**Fixes** that matter outside the published configuration: `ucrit="daily_mean"` was stuck at the first day's value;
the zonal extent was wrong for domains crossing 0° longitude; the length check depended on whether latitudes were
stored ascending or descending; and days without a jet were stored as zeros. Full details and measured impacts are in
the methodology review.

**Packaging.** Iris is no longer required (xarray, NumPy and Iris inputs all work); results come back as pandas or
xarray objects with units and metadata; there is a command-line tool, a test suite and CI.

## Reproducing the paper

The package measures the length as the paper describes it, along the moment major axis; the published code measured
it along a separate, unweighted pixel-space axis and used `>` for both tests. To reproduce the published numbers
exactly, run the scripts in `legacy/`. The difference is small (ERA5, DJF 1979/80–2019/20, 3701 days):

| | Published code | Package |
|---|---|---|
| Days with no EDJO / one / two or more | 1.68% / 93.46% / 4.86% | 1.57% / 93.41% / 5.03% |
| Days whose object count differs | — | 79 |
| Mean latitude (largest object) | 46.53°N | 46.38°N |
| Mean tilt (sd) | 7.96° (10.80°) | 8.03° (11.03°) |
| Mean length | 4252 km | 4210 km |
| r(latitude, tilt) | 0.21 | 0.21 |

Strength, mass and axis lengths change by under 0.2%.

Pass the grid-area field you used originally (`area=...`, or `--area gridarea.nc`) to match to the last digit;
otherwise cell areas are computed analytically, which differs by a fraction of a percent at most.

## Citation

Please cite the paper above and the software archive, https://doi.org/10.5281/zenodo.12749978 (see `CITATION.cff`).

## Licence

MIT, see [LICENSE](LICENSE). If you use EDJO in published work, please cite the paper and the software archive
(see [Citation](#citation)).

## Contact

Jacob Perez, jacobperez544@gmail.com. Issues and pull requests are welcome.
