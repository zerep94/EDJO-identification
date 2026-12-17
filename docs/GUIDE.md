# EDJO user guide

How to install the `edjo` package, prepare your wind data, run the identification from Python or the command line,
and read the results. For the method itself see Perez et al. (2024), *Weather Clim. Dynam.* 5, 1061–1078,
https://doi.org/10.5194/wcd-5-1061-2024, and for the differences from the published code
[METHODOLOGY_REVIEW.md](METHODOLOGY_REVIEW.md).

## 1. Install

You need Python 3.10 or newer. Install the released version from PyPI, the development version from GitHub, or a
local copy.

### Option A: pip, from PyPI

```bash
python -m venv edjo-env               # or use an existing conda/virtual environment
source edjo-env/bin/activate          # Windows: edjo-env\Scripts\activate
pip install edjo
```

For the latest development version instead: `pip install "git+https://github.com/zerep94/EDJO-identification.git"`.

### Option B: a local copy (to read or change the code)

```bash
git clone https://github.com/zerep94/EDJO-identification.git
cd EDJO-identification
pip install -e ".[test]"              # -e: edits to the code take effect without reinstalling
```

### Option C: a conda environment with everything

```bash
git clone https://github.com/zerep94/EDJO-identification.git
cd EDJO-identification
conda env create -f environment.yml   # NumPy, SciPy, xarray, netCDF4, Iris, pytest, and edjo itself (editable)
conda activate edjo
```

### Optional extras

| Extra | Install with | Needed for |
|---|---|---|
| `iris` | `pip install -e ".[iris]"` | passing Iris cubes directly to `find_edjos` |
| `test` | `pip install -e ".[test]"` | running the test suite (includes `geopy`, used by the original code) |
| `dev` | `pip install -e ".[dev]"` | tests, linting (`ruff`) and building releases |

Plotting scripts in `examples/` also use `matplotlib`, and the maps use `cartopy` if it is installed
(`conda install -c conda-forge matplotlib cartopy`).

### Check the installation

```bash
edjo --version              # prints e.g. 3.0.1
python -c "import edjo; print(edjo.__version__)"
pytest                      # from a local copy: runs the test suite (about 30 s)
```

## 2. Prepare the wind data

`edjo` needs **daily-mean zonal wind at 850 hPa** on a regular latitude/longitude grid:

* **Daily means**, as a continuous run of days if you want the low-pass filter (the paper's choice).
* **Any latitude order** (north-to-south or south-to-north) and **either longitude convention** (-180..180 or
  0..360). The package sorts the grid itself.
* **Grid spacing**: the paper used 2° × 2°. Finer grids work (and are slower); the length threshold and the 20°
  zonal-extent test then apply to the finer outline, so results can differ slightly. To match the paper, regrid
  first, e.g. `cdo remapbil,r180x91 in.nc out_2deg.nc`.
* **Missing values** (NaN, or masked points) count as no wind: they are never part of an object, and an object's
  outline closes at the last grid point with data. A jet cut by missing data is measured as cut.
* **Domains across 180°** are not supported. A grid covering the whole latitude circle runs with a warning: a jet
  crossing 180° is cut in two there.
* **Rotated-pole and projected grids** (`rlat`/`rlon`, `x`/`y`) are rejected: regrid them to latitude/longitude.
* **Cell areas** are computed from the grid; no area file is needed. If you want to reproduce results made with
  `cdo gridarea`, pass that file with `area=` / `--area`.

ERA5 from the Copernicus Climate Data Store (`u_component_of_wind`, pressure level 850, daily means) and CMIP-style
`ua` files work as they are.

## 3. Use it from Python

```python
import edjo


def main():
    # Read the wind and cut out the North Atlantic domain of the paper (15-75N, 60W-0)
    u = edjo.open_wind("era5_u_daily.nc", level=850, lat_bounds=(15, 75), lon_bounds=(-60, 0))

    # Identify the objects. lowpass_filter=True applies the paper's 61-day Lanczos filter (10-day cut-off);
    # 30 days are dropped at each end of the series.
    res = edjo.find_edjos(u, lowpass_filter=True, n_jobs=-1)   # n_jobs=-1: use every core

    print(res.largest.head())       # one row per day: the largest-mass object (NaN when there is none)
    print(res.all.head())           # one row per object
    print(res.n_objects[:10])       # number of objects on each day

    # Winter (DJF) statistics, as in the paper
    lm = res.largest.set_index("time")
    djf = lm[lm.index.month.isin([12, 1, 2])]
    print(djf[["phibar", "alpha", "umean"]].describe())

    res.to_netcdf("edjo_era5.nc")   # everything, with units and the settings used


if __name__ == "__main__":         # needed on macOS and Windows when n_jobs is not 1
    main()
```

`open_wind` accepts netCDF (and GRIB, if `cfgrib` is installed). `find_edjos` also accepts:

* an `xarray.DataArray` you have prepared yourself, with `time`, latitude and longitude dimensions;
* NumPy arrays: `edjo.find_edjos(u, lat, lon, time=times)` with `u` shaped `(time, lat, lon)`;
* an Iris cube (with the `iris` extra).

**Filter first, select seasons afterwards.** The filter needs a continuous daily series, so run `find_edjos` on
the whole record and pick DJF from the result, as above. Pass `lowpass_filter=False` if your data are already
filtered.

**Parallel runs.** Days are independent, so `n_jobs` speeds things up almost linearly. On macOS and Windows, a
script that uses `n_jobs` other than 1 must have its code under `if __name__ == "__main__":`, as above.

## 4. Use it from the command line

```bash
# netCDF output with every diagnostic
edjo era5_u_daily.nc --level 850 --filter -o edjo_era5.nc

# CSV, one row per object (days without one get object = -1), using all cores
edjo model_ua.nc --level 85000 --filter -j -1 -o model.csv

# The original *_full.npz / *_lm.npz format
edjo era5_u_daily.nc --level 850 --filter -o ERA5_Ucrit8.npz

# Another domain, or other thresholds
edjo u.nc --level 850 --lat 20 80 --lon -80 20 --ucrit 10 --filter -o out.nc

edjo --help                       # every option
```

`--level` is in the file's units: 850 for hPa, 85000 for Pa.

## 5. Settings

There is one way of measuring an object. It follows the paper; only the outline is a choice of this package:

* **tilt** (α) and the axes come from the wind- and area-weighted moments on the latitude/longitude map, so α is the
  angle of the jet as drawn on a lat/lon map;
* **L** is the great-circle distance along that same major axis, through the wind-weighted centre of mass, between
  the points where it leaves the object's outline, so the tilt and the length are measured on the same axis. The
  outline is the U* isoline of the wind, interpolated between grid points and closed at the last grid point at the
  domain edge; `outline="cell"` uses the cell edges instead. The paper describes it only as a contour enveloping
  the object's grid points;
* an object is kept if **L ≥ L*** (1661 km) and its **zonal extent ≥ L*λ** (20°).

Only the thresholds and the outline can be changed. To reproduce the **published numbers exactly**, run the scripts in `legacy/`; on
ERA5 DJF 1979/80–2019/20 the two differ on 89 of 3701 days in the number of
objects (79 with `outline="cell"`), and mean latitude, tilt and strength change by less than 0.2°, 0.1° and 0.1 m/s.

Individual settings can be passed as keywords, e.g. `find_edjos(u, ucrit=10, min_length_km="auto")`:

| Setting | Default | Meaning |
|---|---|---|
| `ucrit` | `8.0` | Wind threshold U* (m/s), or `"daily_mean"` |
| `min_length_km` | `1661` | Minimum length L*; `"auto"` computes it from the most poleward row of grid points (1769 km if that is 74°N, 1661 km at 75°N) |
| `min_zonal_extent_deg` | `20` | Minimum zonal extent L*λ (degrees) |
| `inclusive_thresholds` | `True` | `≥` for both tests (paper); `False` uses `>` (published code) |
| `lowpass_filter` | `False` | Apply the 61-day Lanczos filter with a 10-day cut-off |
| `n_jobs` | `1` | Worker processes; `-1` all cores, `-2` all but one |

## 6. The results

`find_edjos` returns an `EDJOResults` object:

| Attribute / method | What it gives |
|---|---|
| `res.largest` | pandas DataFrame, one row per day: the object with the largest mass (`umass`); NaN on days without one |
| `res.all` | pandas DataFrame, one row per object |
| `res.n_objects` | NumPy array: objects per day |
| `res.primary(jump_penalty=0.05)` | as `res.largest`, but chosen for continuity: does not flip between the branches of a split jet from day to day (`is_largest` column marks days where it is also the largest) |
| `res.tracked()` / `res.track_summary()` | objects linked from day to day by footprint overlap: `track_id` per object, and per track its lifetime, mean properties and the track it split from or merged into |
| `res.objects` | list (one per day) of lists of dicts, one dict per object |
| `res.to_dataframe("all", include_empty=True)` | as `res.all`, with a row (object = -1) for days without an object |
| `res.to_xarray()` / `res.to_netcdf(path)` | Dataset with `(time, object)` fields and `largest_*` per-day fields |
| `res.to_legacy_npz(prefix)` | the original `*_full.npz` / `*_lm.npz` files (empty days stored as 0, as before) |

Fields of each object:

| Field | Units | Meaning |
|---|---|---|
| `phibar`, `lambdabar` | °N, °E | Wind-weighted centre of mass (latitude, longitude) |
| `alpha` | degrees | Tilt of the major axis; positive = SW–NE |
| `umean` | m s⁻¹ | Mean wind speed of the object (strength) |
| `umass` | m³ s⁻¹ | Wind integrated over the object's area (mass) |
| `area` | m² | Area of the object |
| `major_axis_length`, `minor_axis_length` | km | Axis lengths from the moments (3 × RMS spread) |
| `length_km`, `zonal_extent_deg` | km, degrees | The two quantities tested against L* and L*λ |
| `width_km` | km | Width: as `length_km`, but along the minor axis. A diagnostic only, not used to accept objects |
| `umax`, `seed_lat`, `seed_lon` | m s⁻¹, degrees | Strongest wind in the object and where it is |
| `touches_boundary` | 0/1 | The object reaches the domain edge, so it may be cut short |

**Largest or primary?** `largest` reproduces the paper. On split-jet days the two branches can swap the largest
mass from one day to the next, making the jet latitude jump by 20° or more; `primary()` follows one branch unless
the other stays bigger, which matters for day-to-day statistics (persistence, transitions) but hardly changes
seasonal distributions.

**Days without an object are NaN** in every new output. Exclude them (or count them separately) before averaging:
including them as zeros pulls the mean DJF latitude about 0.7–0.8° south.

## 7. Plot individual objects

`edjo.object_geometry` returns the outline, axes and length end points of every candidate object on one day,
accepted or not:

```python
g = edjo.object_geometry(u_filtered_day, lat, lon)          # one 2-D (lat, lon) field
for o in g["objects"]:
    print(o["phibar"], o["alpha"], o["length_km"], o["accepted"])   # o["geometry"]["ends"]: length end points
```

Ready-made scripts in `examples/`:

| Script | Produces |
|---|---|
| `era5_north_atlantic.py` | the paper's ERA5 analysis, end to end |
| `era5_paper_figures.py results.nc outdir/` | DJF distributions, scatter plots and time series from a results file |
| `plot_edjo_objects.py outdir/ --era5 U.nc` | maps of chosen days: outlines, axes and the line the length is measured along |

## 8. Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `Several data variables in ...; pass var=...` | The file holds more than one wind-like variable: pass `var="u"` / `--var u`. |
| `... has N levels ...; pass level=850` | The file has several pressure levels: pass `level=850` / `--level 850` (or 85000 for Pa). |
| `rotated-pole` error | The grid is rotated or projected: regrid to latitude/longitude. |
| `west must be less than east` | `lon_bounds` are `(west, east)` in -180..180, e.g. `(-60, 0)`; domains crossing 180° are not supported. |
| `The grid covers the whole latitude circle` warning | Objects are not joined across 180°. Harmless if your jets do not reach it; otherwise select a domain. |
| `The low-pass filter assumes a continuous daily series` warning | The time axis has gaps (e.g. only DJF) or is not daily: filter the whole daily record and select seasons afterwards. |
| Scripts restart or hang with `n_jobs` on macOS/Windows | Put the code under `if __name__ == "__main__":`. |
| Fewer days than in the input | The low-pass filter drops 30 days at each end. |
| Results differ slightly from the paper | The paper's code measured length along a different axis (see §5): use `legacy/`, a 2° grid and, to match to the last digit, the original `cdo gridarea` file (`area=`). |

## 9. Cite

Please cite Perez et al. (2024) and the software archive, https://doi.org/10.5281/zenodo.12749978 (see
`CITATION.cff`). The package is released under the MIT licence.
