# Methodology review of the EDJO implementation

This reviews the published code (`legacy/`, as released for Perez et al. 2024, *Weather Clim. Dynam.* 5, 1061–1078)
against the method described in the paper. Each issue below was tested numerically rather than inferred from reading
the code. Unless stated otherwise the tests use synthetic daily U850 fields on the paper's domain (15–75°N, 60°W–0°):
randomly placed, tilted, sometimes split Gaussian jets plus smooth noise. Every number can be regenerated with
`benchmarks/review_experiments.py`, and the key cases are encoded in `tests/`.

**Bottom line.** The method is implemented as the paper describes in all the respects that drive the published results:
seed points, 8-connected flooding, mass/centre-of-mass/tilt moments, largest-mass selection. Three code bugs matter only
outside the published configuration (the `daily mean` threshold, domains that cross 0° longitude, and the zero-filled
output). The geodesic-length check is implemented differently from the text, but the effect on the 2° results is
small (about 1% of length-check decisions). The largest *methodological* caveat is that tilt and axis lengths are measured
in map (angular) coordinates, which shrinks the apparent tilt of high-latitude jets. That is a defensible definition
but it should be stated, because it creates a latitude dependence in α that is geometric rather than physical.

The package applies the corrections C3 and C5 (the method as the paper describes it).

**Update for 3.0: one way of measuring an object.** Versions 2.x kept C3 and M1 as switches (`length_method`,
`physical_metric`, `EDJOParams.published()`). Version 3.0 removed them, so the tilt and the length are always
measured on the same axis: the wind-weighted moment major axis on the latitude/longitude map. The evidence, from
every candidate object on ERA5 DJF 1979/80–2019/20, 60°W–0° (`analysis/length_tilt_comparison.py`, run with 2.1):

* *Legacy length axis (C3).* The published code's unweighted pixel-space axis differs from the reported tilt by a
  median of 0.6° (> 10° for 0.1% of objects, all near-round), the two lengths correlate at r = 1.00, and the jet
  catalogue changes on 0.5% of days. A second axis definition, without a change in results.
* *cos φ metric (M1).* It steepens 98% of tilts (jet mean 8° → 14°, s.d. 11° → 19°; > 10° change on 30% of days) and
  raises r(φ, α) from 0.21 to 0.27, so it adds latitude dependence rather than removing it. For broad or compact
  high-latitude objects the east-west spread, multiplied by cos²φ, drops below the north-south spread and the axis
  turns meridional although the flow is zonal: |α| > 60° for 2.3% of objects (median 59°N) against 0.1% on the map,
  and 38% of objects with major/minor < 2 change by > 20°. For a jet, the useful axis is the along-flow direction,
  which the map moments keep at every latitude.

The sections below are the 2.x review, kept as written. The published code stays reproducible through `legacy/`.

## Summary

| ID | Issue | Severity for the paper's results | Severity for other uses | Package |
|----|-------|---------------------|-------------------------|---------|
| R1 | Main script on `main` replaced by an unrelated placeholder | — | **High** (repo unusable) | Real driver restored in `legacy/` |
| R2 | Driver bugs: level collapse discarded, `NameError` with no constraints | None | Medium | Replaced by `find_edjos` |
| R3 | No-object days stored as `0`, not missing | Depends on analysis | **High** if averaged | NaN in new outputs |
| C1 | `ucrit="daily mean"` frozen at the first day's value | None (not used) | **High** | Fixed |
| C2 | Zonal extent wrong for domains crossing 0° longitude | None | **High** | Fixed |
| C3 | Length check differs from the paper's description | Low (≈1% of decisions at 2°) | Low–medium | Fixed: the paper's length is the only one (3.0) |
| C4 | Length check depends on latitude ordering of the input | None (ERA5) | Low–medium (CMIP) | Fixed (input re-ordered) |
| C5 | Length and zonal-extent tests are strict (`>`), paper says `≥` | Low (+3% objects at 2°) | Low | `inclusive_thresholds=True` (default) |
| C6 | Degenerate-tilt branch returns radians | Negligible | Negligible | Fixed (NaN) |
| M1 | Tilt and axis lengths measured in map coordinates | Medium (interpretation) | Medium | Kept and documented; the cos φ option was removed in 3.0 (see the update above) |
| M2 | Objects truncated at the domain edge | Medium | Medium | `touches_boundary` flag |
| M3 | Thresholds tied to domain and grid | Low | Medium | `min_length_km="auto"`; regrid advice |
| M4 | Filter details | Negligible | Low | Documented |

## A. Repository and driver

**R1 — main script overwritten.** The latest commit on `main` replaced `edjo_diagnostic_finding_script.py` with a
generic pandas example that generates random numbers; it does not import the EDJO code. Anyone cloning `main` today
cannot reproduce the paper. The real script is in commit `f137013` and is restored as
`legacy/edjo_diagnostic_finding_script.py`. The Zenodo v1.0 archive holds its own copy of the code and is unaffected.

**R2 — driver bugs.** `var_cube.collapsed('air_pressure', ...)` is called but its result is never assigned, so multiple
levels would never be averaged. If `cube_constraints = None` (allowed by the comment in `inputs.py`), the later
`np.diff(pressure_constraint)` raises `NameError`. The README describes `find_blobs.py` and `jet_env.yml`, which do not exist.
`tqdm` is imported but unused, and Iris (conda-only) is required only to load and slice data.

**R3 — zeros for missing objects.** In `*_lm.npz` every diagnostic is `0` on days without an EDJO (and the per-day
lists in `*_full.npz` hold `[0]`). A zero latitude, tilt or mass is a valid-looking number. With the paper's 1.7% of
empty days, averaging φ without masking gives 44.9° instead of 45.7° (a 0.8° bias) and inflates the standard deviation
from ~0 to 5.9° in a constant-φ test. It also distorts autocorrelations and composites. The tilt is particularly
dangerous because 0° is a common, plausible value. Separately, `np.linalg.eigvals` can return a complex number with a ~1e-12
imaginary part for one-cell-wide objects, which then makes the saved arrays complex. New outputs use NaN; the legacy
`.npz` writer keeps zeros for compatibility, and its docstring says so.

## B. Code compared with the paper

**C1 — `daily mean` threshold.** In `blob_finder`, `if Ucrit == 'daily mean': Ucrit = np.mean(...)` overwrites the
variable. From the second day on `Ucrit` is a number, so the condition is never true again and every day uses the
first day's mean. In a 40-day test the original applied 11.10 m/s to every day while the true daily means ranged
0.1–13.3 m/s. The paper uses a fixed 8 m/s, so published results are unaffected. Fixed: the threshold is computed per day.

**C2 — zonal extent across 0° longitude.** `zonal_length` returns `abs(abs(lon_min) - abs(lon_max))`. That is the extent
only if both ends have the same sign. On a domain spanning 30°W–30°E, an object from 20°W to 10°E gets 10° instead of
30°. The same synthetic weather shifted to 30°W–30°E gave **79 objects instead of 561**. The paper's domain ends exactly
at 0°, so it is unaffected; the European or Pacific sectors would be. Fixed: extent is `lon_max - lon_min` in a
continuous longitude coordinate.

**C3 — the length check is not the one described.** The paper says the line is drawn through the *centre of mass*
along the *major axis* from Sect. 2.3 (the wind-weighted moments). The code instead:

1. takes the centroid and orientation from `skimage.regionprops`, i.e. the *unweighted* pixel centroid and pixel-space
   orientation, so a different centre and direction from the reported φ and α;
2. traces the outline with `find_contours(..., level=0)` on a boolean mask, which places it through the centres of the
   neighbouring *empty* cells, one full grid cell outside the object (`level=0.5` would put it on the cell edge);
3. converts pixels to coordinates with `dlat = span / n` instead of `span / (n - 1)` (3% compression on the 31-point
   grid), applies the "+1 padding" shift to both endpoints (moving them one cell south and east), and assumes latitudes
   descend from `max(|lat|)` (see C4).

On a 40°-wide zonal bar at 45°N on the 2° grid the code returns 3327 km against 3121 km between the end-cell centres
(+6.6%; +11% at 65°N). Compared directly with a length that follows the paper's description (weighted centre and axis,
outline on cell edges, true coordinates), on 450 realistic objects:

| Grid | legacy / corrected, median | 5–95% | Pass/fail decisions that change at L* = 1661 km |
|------|---|---|---|
| 2°   | 1.026 | 1.00–1.16 | 1.3% |
| 1°   | 1.013 | 1.00–1.08 | 0.2% |
| 0.5° | 1.005 | 0.99–1.05 | 0% |
| 0.25°| 1.002 | 0.99–1.02 | 0% |

So the published statistics are barely affected, but the code's L is a slightly inflated, grid-dependent length.
The package implements the paper's description (in 2.x as `length_method="geodesic"`; since 3.0 the only length).

**C4 — dependence on latitude ordering.** Because of point 3 above, the legacy length assumes ERA5's layout (latitude
descending from the pole-most row). Feeding the same data with ascending latitude, which is common in CMIP model
output, changed the number of objects on 13 of 800 days (561 → 566). The same happens for Southern Hemisphere domains.
Moments are unaffected. The package re-orders every input to a canonical layout, so results no longer depend on file
ordering; with the paper's length, Northern and mirrored Southern Hemisphere data also give identical results.

**C5 — strict zonal threshold.** `if zonal_length() <= 20: reject` keeps only objects wider than 20°, whereas the
paper states `L_λ ≥ L*_λ`. Because extents on a 2° grid are multiples of 2°, objects spanning exactly 11 columns are
lost: 3.3% more objects and 3% more days with an object when the test is inclusive. (The length test `L > L*` versus
`≥` makes no practical difference because L is continuous.) `inclusive_thresholds=True` (the default) follows the paper.

**C6 — isotropic objects.** `alpha()` returns `±π/4` (radians) when the two second moments are equal, while the
normal path returns degrees. This needs an exactly isotropic object, so it is practically harmless; the package returns NaN.

**Checked and correct:** seed points use `peak_local_max(threshold_abs=U*)`, which is strictly `>U*`, and the flooding is
`≥U*`. Flooding from each maximum with tolerance `Umax−U*` and removing the result yields exactly the 8-connected components
of `U ≥ U*` that contain a value above `U*` (zero mismatches in 1728 random cases). The moments use the supplied grid-cell
area as the paper's area element. The α sign convention gives positive values for SW–NE tilts. The Lanczos weights match
the Iris example used by the paper.

## C. Methodological considerations

**M1 — tilt and axis lengths in map coordinates.** The second moments are built from `R·Δλ` and `R·Δφ`, so east–west
distances are not multiplied by cos φ. This is the paper's Eq. (4) as written, but it measures tilt on an
equirectangular map rather than on the sphere. The relationship is tan α_map = cos φ · tan α_true:

| Jet centre | True tilt 10° → reported α | True tilt 20° → reported α |
|---|---|---|
| 35°N | 8.0° | 16.2° |
| 45°N | 6.9° | 13.9° |
| 55°N | 5.5° | 11.2° |
| 65°N | 4.0° | 8.2° |

Implications: the climatological α = 7.9° corresponds to about 11° of physical tilt at 46°N; the same physical tilt is
reported as more zonal the further poleward the jet is, which feeds into any φ–α relationship (e.g. the paper's Fig. 11
or responses in Anderson et al. 2025); and `major_axis_length`/`minor_axis_length`, reported in km, overstate east–west
extent by 1/cos φ (×1.37 at 45°N, ×2.2 at 65°N). The area weighting and centre of mass are unaffected. This is a
definitional choice rather than a bug, but the paper should say α is a map angle, and anyone interpreting axis lengths
as distances should convert east-west extent with cos φ. (2.x offered `physical_metric=True` for this; on ERA5 it
turned broad high-latitude objects meridional, so 3.0 removed it: see the update at the top.)

Related: the factor 3 in the axis lengths (3 × RMS spread) is not defined in the paper; for a uniform ellipse the full
axis is 4 × RMS. Worth documenting if those quantities are used.

**M2 — edge truncation.** The domain stops at 0°E, and the winter jet often extends into Europe. A truncated object
has its centre of mass dragged away from the edge and loses mass: for a synthetic jet crossing 0°E, cutting the domain
moved φ by 2.1°, λ by 8°, and reduced Umass by 34% (tilt barely changed). The package flags such objects
(`touches_boundary`). A sensitivity test with a wider domain (e.g. 80°W–20°E) would show how much this affects the
statistics.

**M3 — thresholds tied to domain and grid.** L* = 1661 km is defined as the geodesic length of a zonal jet spanning the
whole domain at its poleward edge, so it must change with the domain; `min_length_km="auto"` computes it (1660.6 km for
the paper's domain). L*_λ is quantised by the grid spacing, and the legacy length bias depends on resolution (C3).
On identical weather sampled on 2° and 0.25° grids, object counts differed on 6 of 150 days with the legacy length and 5 of 150
with the corrected one; most of that is intrinsic resolution sensitivity. Regridding all datasets to a common grid
before comparison, as the paper did with 2°, remains good practice.

**M4 — filtering.** The Lanczos weights sum to 0.99928, which damps the time-mean wind by 0.07% (negligible; `normalise_filter=True`
removes it). The filter must be applied to a *continuous* daily series and seasons selected afterwards; applying it to
concatenated DJF data would mix winters. 30 days are lost at each end of the series.

Two points the paper already raises: the largest-mass object can switch between branches on split-jet days, which
inflates day-to-day jumps in φ; and below-ground data over Greenland matter for any 850 hPa metric. Missing values
(NaN) are treated as below the threshold in the package, so they split objects rather than corrupting the moments.

## Paper notation (minor)

Eq. (1) writes the area element as r² sin φ dλ dφ. With φ as latitude, as used everywhere else, this should be
cos φ; sin φ is the colatitude form. The code uses the grid-cell area, so it is not affected. Eqs. (4) and (5) use
M̃₂₀ for the longitude moment, whereas the code names that quantity `mu02`; the results agree.
