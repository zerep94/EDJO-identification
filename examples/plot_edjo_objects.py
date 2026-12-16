"""Maps of individual EDJOs.

For each day: filtered U850 on the paper's conic projection, the U* contour, each EDJO's outline, its wind-weighted
centre of mass and its major and minor axes from the moments (the angle of the major axis is the tilt). Rejected
candidate objects, if any, are drawn dashed.

Usage::

    python plot_edjo_objects.py OUTDIR --era5 U.nc [--area gridarea.nc]   # picks DJF 1979/80-2019/20 days
    python plot_edjo_objects.py OUTDIR --synthetic                        # synthetic test winds
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.path as mpath  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import edjo  # noqa: E402

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
except ImportError:  # maps without coastlines
    ccrs = None

BLUE, AQUA = "#257de0", "#00b894"
INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "text.color": INK, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "figure.facecolor": SURFACE})


def new_axes(fig, spec, coast=True):
    if ccrs is None:
        ax = fig.add_subplot(spec)
        ax.set_aspect("equal")
        return ax, {}
    # conic projection as in Perez et al. (2024), cut to the domain in draw_panel
    ax = fig.add_subplot(spec, projection=ccrs.LambertConformal(central_longitude=-30))
    if coast:  # not for synthetic fields, which have no real geography
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor=INK2)
    ax.gridlines(linewidth=0.3, color="#cccccc", xlocs=range(-180, 181, 20), ylocs=range(-90, 91, 10))
    return ax, {"transform": ccrs.PlateCarree()}


def dense(la, lo, n=60):
    """a straight line on the lat/lon map, sampled finely so that it is drawn smoothly in any projection"""
    t = np.linspace(0, 1, n)
    return la[0] + t * (la[-1] - la[0]), lo[0] + t * (lo[-1] - lo[0])


def draw_panel(ax, tr, u, geo, params, ucrit=8.0):
    """Wind, U* contour, object outlines (solid accepted, dashed rejected), centres of mass and moment axes.
    Returns the filled contours, whether any rejected object was drawn, and the accepted objects."""
    lat, lon = geo["lat"], geo["lon"]
    vmax = 2 * np.ceil(max(20.0, float(np.nanmax(np.abs(u)))) / 2)  # symmetric about zero: easterlies too
    cf = ax.contourf(lon, lat, u, levels=np.arange(-vmax, vmax + 2, 2), cmap="RdBu_r", extend="both", **tr)
    ax.contour(lon, lat, u, levels=[ucrit], colors=INK2, linewidths=0.8, **tr)
    if ccrs:  # the map is exactly the data domain, so its edges follow meridians and parallels
        w, e, s_, n = lon.min(), lon.max(), lat.min(), lat.max()
        xs, ys = np.linspace(w, e, 100), np.linspace(s_, n, 100)
        edge = np.vstack([np.column_stack([xs, np.full(100, s_)]), np.column_stack([np.full(100, e), ys]),
                          np.column_stack([xs[::-1], np.full(100, n)]), np.column_stack([np.full(100, w), ys[::-1]])])
        ax.set_extent([w, e, s_, n], crs=ccrs.PlateCarree())
        ax.set_boundary(mpath.Path(edge), transform=ccrs.PlateCarree())
        lab = dict(transform=ccrs.PlateCarree(), fontsize=8, color=INK2)  # latitudes left, longitudes along the bottom
        for y in range(int(np.ceil(s_ / 10) * 10), int(n) + 1, 10):
            ax.text(w - 1, y, f"{y}°N", ha="right", va="center", **lab)
        for x in range(int(np.ceil(w / 20) * 20), int(e) + 1, 20):
            if w + 5 < x < e - 5:
                ax.text(x, s_ - 1, f"{abs(x)}°{'W' if x < 0 else 'E' if x > 0 else ''}", ha="center", va="top", **lab)
    rejected, kept = False, []
    for o in geo["objects"]:
        acc = o["accepted"]
        rejected |= not acc
        ax.contour(lon, lat, o["mask"].astype(float), levels=[0.5], colors=INK, linewidths=1.8 if acc else 1.0,
                   linestyles=["-" if acc else (0, (3, 2))], **tr)
        if not acc:
            continue
        kept.append(o)
        for name, col in (("major", BLUE), ("minor", AQUA)):  # moment axes through the wind-weighted centre of mass
            la, lo = dense(*o["axes"][name])
            ax.plot(lo, la, color=col, lw=3.5, solid_capstyle="round", zorder=4, **tr)
        ax.plot(o["lambdabar"], o["phibar"], "o", ms=6, color=INK, mec=SURFACE, mew=1.2, zorder=6, **tr)
    return cf, rejected, kept


def plot_day(u, lat, lon, area, title, out, note="", coast=True, params=None):
    params = params or edjo.EDJOParams()
    geo = edjo.object_geometry(u, lat, lon, area=area, params=params)
    lat_c, lon_c = geo["lat"], geo["lon"]
    order_lat, order_lon = np.argsort(-np.asarray(lat)), np.argsort(((np.asarray(lon) + 180) % 360) - 180)
    u_can = np.asarray(u)[order_lat][:, order_lon]
    fig = plt.figure(figsize=(9.5, 7.6))
    ax, tr = new_axes(fig, 111, coast)
    fig.subplots_adjust(left=0.04, right=0.68, top=0.9, bottom=0.04)
    cf, rejected, kept = draw_panel(ax, tr, u_can, dict(geo, lat=lat_c, lon=lon_c), params)
    fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.8, pad=0.05, aspect=40,
                 label="filtered U850 (m s$^{-1}$)")
    legend = [plt.Line2D([], [], color=INK, lw=1.8, label="EDJO")]
    if rejected:
        legend.append(plt.Line2D([], [], color=INK, lw=1, ls=(0, (3, 2)), label="rejected object"))
    legend += [plt.Line2D([], [], color=INK2, lw=0.8, label=f"U* = {params.ucrit:g} m/s"),
               plt.Line2D([], [], marker="o", color=INK, lw=0, label="centre of mass ($\\bar\\lambda, \\bar\\phi$)"),
               plt.Line2D([], [], color=BLUE, lw=3.5, label="major axis length"),
               plt.Line2D([], [], color=AQUA, lw=3.5, label="minor axis length")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.69, 0.78), frameon=False, fontsize=9.5,
               labelspacing=1.0)
    res = []
    for i, o in enumerate(sorted(kept, key=lambda o: -o["umass"])):
        m, ex = f"{o['umass']:.2e}".split("e")
        res.append((f"EDJO {i + 1}\n" if len(kept) > 1 else "")
                   + f"$\\bar\\phi$ = {o['phibar']:.1f}°N\n"
                   + f"$\\bar\\lambda$ = {abs(o['lambdabar']):.1f}°{'W' if o['lambdabar'] < 0 else 'E'}\n"
                   + f"$\\alpha$ = {o['alpha']:.1f}°\n"
                   + f"$U_{{mean}}$ = {o['umean']:.1f} m s$^{{-1}}$\n"
                   + f"$U_{{mass}}$ = {m} × 10$^{{{int(ex)}}}$ m$^3$ s$^{{-1}}$")
    fig.text(0.705, 0.5, "\n\n".join(res) or "no EDJO", va="top", fontsize=9.5, linespacing=1.6)
    fig.suptitle(title + (f"\n{note}" if note else ""), x=0.04, ha="left", fontsize=11, y=0.985)
    fig.savefig(out)
    plt.close(fig)


def pick_days(u, lat, lon, area, times):
    """Scan every day and pick ones that illustrate the method."""
    rows = []
    for t in range(len(u)):
        acc = [o for o in edjo.object_geometry(u[t], lat, lon, area=area)["objects"] if o["accepted"]]
        big = max(acc, key=lambda o: o["umass"], default=None)
        rows.append(dict(t=t, time=times[t], n=len(acc), alpha=big["alpha"] if big else np.nan,
                         phibar=big["phibar"] if big else np.nan))
    df = pd.DataFrame(rows)
    picks = {}
    one = df[df.n == 1]
    picks["typical day (one EDJO)"] = int(one.iloc[(one.alpha - one.alpha.median()).abs().argsort().iloc[0]].t)
    two = df[df.n >= 2]
    if len(two):
        picks["split jet (two EDJOs)"] = int(two.iloc[len(two) // 2].t)
    picks["strong SW-NE tilt"] = int(df.loc[df.alpha.idxmax()].t)
    picks["negative (NW-SE) tilt"] = int(df.loc[df.alpha.idxmin()].t)
    picks["most poleward jet"] = int(df.loc[df.phibar.idxmax()].t)
    none = df[df.n == 0]
    if len(none):
        picks["no EDJO"] = int(none.iloc[0].t)
    print(f"scanned {len(df)} days: {df.n.sum()} objects, {(df.n == 0).mean():.1%} days with none")
    return picks, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--era5")
    ap.add_argument("--area")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    if a.era5:
        kw = dict(lat_bounds=(15, 75), lon_bounds=(-60, 0))
        da = edjo.open_wind(a.era5, level=850, **kw).load()
        area = edjo.open_wind(a.area, **kw).values if a.area else None
        lat, lon = da[da.dims[1]].values.astype(float), da[da.dims[2]].values.astype(float)
        u = edjo.lowpass(da.values)
        times = pd.DatetimeIndex(da[da.dims[0]].values[edjo.filtering.filter_margin():][: len(u)])
        winter = times.year + (times.month == 12)
        keep = np.flatnonzero(times.month.isin([12, 1, 2]) & (winter >= 1980) & (winter <= 2020))
        u, times = u[keep], times[keep]
        picks, table = pick_days(u, lat, lon, area, times)
        table.to_csv(out / "era5_djf_objects.csv", index=False)
        for i, (what, t) in enumerate(picks.items(), 1):
            plot_day(u[t], lat, lon, area, f"ERA5 {times[t]:%Y-%m-%d}: {what}",
                     out / f"era5_{i}_{times[t]:%Y%m%d}.png")
            print("  ", what, f"{times[t]:%Y-%m-%d}")

    if a.synthetic:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
        from synth import make_grid, make_winds

        lat, lon = make_grid(2.0)
        w = make_winds(300, lat, lon, seed=7)
        picks, _ = pick_days(w, lat, lon, None, pd.RangeIndex(len(w)))
        for i, (what, t) in enumerate(picks.items(), 1):
            plot_day(w[t], lat, lon, None, f"Synthetic test day {t} (benchmarks/synth.py, seed 7): {what}",
                     out / f"synthetic_{i}_day{t}.png", coast=False)
            print("  ", what, t)


if __name__ == "__main__":
    main()
