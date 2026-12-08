"""Reproduce the paper's ERA5 analysis.

Expects daily-mean ERA5 zonal wind at 850 hPa covering at least the North Atlantic domain, ideally regridded to 2 x 2
degrees as in the paper (e.g. `cdo remapbil,r180x91 in.nc out.nc`), for a continuous run of days.

The work is inside ``main()`` under ``if __name__ == "__main__"``: ``n_jobs=-1`` starts worker processes, which on
macOS and Windows re-import this script, and without the guard each worker would try to start the analysis again.
"""
import edjo


def main():
    u = edjo.open_wind("era5_u850_daily_2deg.nc", level=850, lat_bounds=(15, 75), lon_bounds=(-60, 0))

    res = edjo.find_edjos(u, lowpass_filter=True, n_jobs=-1)

    lm = res.largest.set_index("time")
    djf = lm[lm.index.month.isin([12, 1, 2])]

    print(f"{len(djf)} DJF days")
    print(f"no EDJO: {(djf.n_objects == 0).mean():.1%}, one: {(djf.n_objects == 1).mean():.1%}, "
          f"two+: {(djf.n_objects >= 2).mean():.1%}")
    print(f"mean latitude {djf.phibar.mean():.1f} N, mean tilt {djf.alpha.mean():.1f} deg, "
          f"mean Umean {djf.umean.mean():.1f} m/s")

    res.to_netcdf("edjo_era5.nc")

    # Sensitivity to the corrections discussed in docs/METHODOLOGY_REVIEW.md
    alt = edjo.find_edjos(u, lowpass_filter=True, n_jobs=-1, length_method="geodesic", zonal_inclusive=True)
    print("objects, published vs corrected:", res.n_objects.sum(), alt.n_objects.sum())


if __name__ == "__main__":
    main()
