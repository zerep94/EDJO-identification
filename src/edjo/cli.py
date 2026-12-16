"""Command line interface: ``edjo input.nc -o output.nc``."""
from __future__ import annotations

import argparse
import sys
import time


def _number_or(value, word):
    return value if value == word else float(value)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="edjo",
        description="Identify eddy-driven jet objects (Perez et al. 2024, WCD) in daily 850 hPa zonal wind.",
    )
    p.add_argument("input", help="netCDF/GRIB file with daily zonal wind")
    p.add_argument("-o", "--output", required=True,
                   help="output file: .nc (netCDF), .csv (one row per object; days without one get object=-1) or a prefix ending in .npz "
                        "(writes <prefix>_full.npz and <prefix>_lm.npz in the original format)")
    p.add_argument("--var", help="variable name (default: the only data variable)")
    p.add_argument("--level", type=float, help="pressure level to select, in the file's units (e.g. 850 or 85000)")
    p.add_argument("--lat", nargs=2, type=float, default=(15, 75), metavar=("S", "N"), help="latitude bounds (default 15 75)")
    p.add_argument("--lon", nargs=2, type=float, default=(-60, 0), metavar=("W", "E"), help="longitude bounds in -180..180 (default -60 0)")
    p.add_argument("--area", help="netCDF file with grid-cell areas (e.g. from 'cdo gridarea'); default: computed")
    p.add_argument("--ucrit", default=8.0, type=lambda v: _number_or(v, "daily_mean"), help="wind threshold in m/s or 'daily_mean' (default 8)")
    p.add_argument("--min-length", default=1661.0, type=lambda v: _number_or(v, "auto"), help="minimum length in km or 'auto' (default 1661)")
    p.add_argument("--min-zonal", default=20.0, type=float, help="minimum zonal extent in degrees (default 20)")
    p.add_argument("--filter", action="store_true", help="apply the 61-day / 10-day-cut-off Lanczos low-pass filter")
    p.add_argument("--filter-window", type=int, default=61)
    p.add_argument("--filter-cutoff", type=float, default=10.0)
    p.add_argument("--strict-thresholds", action="store_true",
                   help="require L > L* and zonal extent > L*_lambda, as the published code did (default: >=, as in the paper)")
    p.add_argument("--zonal-inclusive", action="store_true", help=argparse.SUPPRESS)  # deprecated: now the default
    for flag in ("--published", "--length-method", "--physical-metric"):  # removed in 3.0: clear error below
        p.add_argument(flag, nargs="?", const=True, default=None, help=argparse.SUPPRESS)
    p.add_argument("-j", "--jobs", type=int, default=1, help="worker processes (-1 = all cores, -2 = all but one)")
    p.add_argument("-V", "--version", action="store_true", help="print the version and exit")
    return p


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if "-V" in argv or "--version" in argv:
        from . import __version__

        print(__version__)
        return 0
    parser = build_parser()
    args = parser.parse_args(argv)
    out = args.output
    for flag in ("published", "length_method", "physical_metric"):
        if getattr(args, flag) is not None:
            parser.error(f"--{flag.replace('_', '-')} was removed in edjo 3.0: there is one way of measuring tilt and "
                         "length (moments on the lat/lon map, length along that axis). For the published code's exact "
                         "numbers use legacy/ in the repository or edjo 2.x.")
    if not out.endswith((".nc", ".csv", ".npz")):
        parser.error("--output must end in .nc, .csv or .npz")  # checked before the (possibly long) run

    from . import find_edjos, open_wind

    t0 = time.time()
    u = open_wind(args.input, var=args.var, level=args.level, lat_bounds=args.lat, lon_bounds=args.lon)
    area = None
    if args.area:
        area = open_wind(args.area, lat_bounds=args.lat, lon_bounds=args.lon)
    res = find_edjos(
        u, area=area, lowpass_filter=args.filter, filter_window=args.filter_window,
        filter_cutoff_days=args.filter_cutoff, n_jobs=args.jobs, ucrit=args.ucrit, min_length_km=args.min_length,
        min_zonal_extent_deg=args.min_zonal, inclusive_thresholds=not args.strict_thresholds,
    )
    if out.endswith(".nc"):
        res.to_netcdf(out)
    elif out.endswith(".csv"):
        res.to_dataframe("all", include_empty=True).to_csv(out, index=False)
    else:
        res.to_legacy_npz(out[: -len(".npz")])
    n = res.n_objects
    print(f"{len(n)} days, {n.sum()} objects ({(n == 0).mean():.1%} days with none, {(n >= 2).mean():.1%} with 2+) "
          f"in {time.time() - t0:.1f} s -> {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
