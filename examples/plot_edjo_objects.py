"""Maps of individual EDJOs: what the algorithm measures.

For each day: filtered U850, the U* contour, every candidate object's outline (solid = accepted, dashed =
rejected), the wind-weighted centre of mass, the major and minor axes from the moments (the major axis is the tilt),
and the line the length is measured along, which is the same axis, between the points where it leaves the object.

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
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import edjo  # noqa: E402

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
except ImportError:  # maps without coastlines
    ccrs = None

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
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
    lat, lon = geo["lat"], geo["lon"]
    vmax = 2 * np.ceil(max(20.0, float(np.nanmax(np.abs(u)))) / 2)  # symmetric about zero: easterlies too
    cf = ax.contourf(lon, lat, u, levels=np.arange(-vmax, vmax + 2, 2), cmap="RdBu_r", extend="both", **tr)
    ax.contour(lon, lat, u, levels=[ucrit], colors=INK2, linewidths=0.8, **tr)
    if ccrs:  # the map is the domain itself, out to the cell edges, so its edges follow meridians and parallels
        hx, hy = abs(lon[1] - lon[0]) / 2, abs(lat[1] - lat[0]) / 2
        w, e, s_, n = lon.min() - hx, lon.max() + hx, lat.min() - hy, lat.max() + hy
        xs, ys = np.linspace(w, e, 100), np.linspace(s_, n, 100)
        edge = np.vstack([np.column_stack([xs, np.full(100, s_)]), np.column_stack([np.full(100, e), ys]),
                          np.column_stack([xs[::-1], np.full(100, n)]), np.column_stack([np.full(100, w), ys[::-1]])])
        ax.set_extent([w, e, s_, n], crs=ccrs.PlateCarree())
        ax.set_boundary(mpath.Path(edge), transform=ccrs.PlateCarree())
        lab = dict(transform=ccrs.PlateCarree(), fontsize=7.5, color=INK2)  # latitudes left, longitudes along the bottom
        for y in range(int(np.ceil(s_ / 10) * 10), int(n) + 1, 10):
            ax.text(w - 1, y, f"{y}°N", ha="right", va="center", **lab)
        for x in range(int(np.ceil(w / 20) * 20), int(e) + 1, 20):
            if w + 5 < x < e - 5:
                ax.text(x, s_ - 1.5, f"{abs(x)}°{'W' if x < 0 else 'E' if x > 0 else ''}", ha="center", va="top", **lab)
    lines, small = [], []
    for k, o in enumerate(geo["objects"]):
        g, acc = o["geometry"], o["accepted"]
        style = dict(color=INK, lw=1.8, ls="-") if acc else dict(color=INK, lw=1.0, ls=(0, (3, 2)))
        # outline: the cells of the object, at cell edges
        ax.contour(lon, lat, o["mask"].astype(float), levels=[0.5], colors=style["color"], linewidths=style["lw"],
                   linestyles=[style["ls"]], **tr)
        if not o["zonal_ok"]:
            small.append(k + 1)
            continue
        # moment axes through the wind-weighted centre of mass
        c = np.array([o["lambdabar"], o["phibar"]])
        for name, col in (("major", BLUE), ("minor", AQUA)):
            la, lo = dense(*o["axes"][name])
            ax.plot(lo, la, color=col, lw=3.5, solid_capstyle="round", zorder=4, **tr)  # over the length line
        ax.plot(*c, "o", ms=6, color=INK, mec=SURFACE, mew=1.2, zorder=6, **tr)
        # length line and end points
        if "ends" in g:
            la, lo = g["ends"]
            ax.plot(dense(la, lo)[1], dense(la, lo)[0], color=ORANGE, lw=1.6, zorder=3, path_effects=[pe.withStroke(linewidth=3.4, foreground=SURFACE)],
                    **tr)
            ax.plot(lo, la, "o", ms=6, color=ORANGE, mec=SURFACE, mew=1.2, zorder=7, **tr)
        L = o["length_km"]
        lines.append(f"{'●' if acc else '○'} #{k + 1} at {o['phibar']:.1f}°N: L = {L:,.0f} km, "
                     f"Lλ = {o['zonal_extent_deg']:.0f}°, α = {o['alpha']:.1f}° → {'accepted' if acc else 'rejected'}")
        ax.text(c[0], c[1] + 1.2, f"#{k + 1}", fontsize=8, ha="center", color=INK, zorder=9,
                bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.7, pad=0.5), **tr)
    if small:
        op = "<" if params.inclusive_thresholds else "≤"
        lines.append(f"○ + {len(small)} small component(s) with Lλ {op} 20°: rejected before the length test")
    return cf, lines


def plot_day(u, lat, lon, area, title, out, note="", coast=True, params=None):
    params = params or edjo.EDJOParams()
    geo = edjo.object_geometry(u, lat, lon, area=area, params=params)
    lat_c, lon_c = geo["lat"], geo["lon"]
    order_lat, order_lon = np.argsort(-np.asarray(lat)), np.argsort(((np.asarray(lon) + 180) % 360) - 180)
    u_can = np.asarray(u)[order_lat][:, order_lon]
    fig = plt.figure(figsize=(9.6, 6.4))
    ax, tr = new_axes(fig, 111, coast)
    fig.subplots_adjust(left=0.07, right=0.6, top=0.86, bottom=0.1)
    cf, lines = draw_panel(ax, tr, u_can, dict(geo, lat=lat_c, lon=lon_c), params)
    fig.colorbar(cf, ax=ax, orientation="horizontal", shrink=0.85, pad=0.07, aspect=40,
                 label="filtered U850 (m s$^{-1}$)")
    legend = [plt.Line2D([], [], color=INK, lw=1.8, label="accepted object"),
              plt.Line2D([], [], color=INK, lw=1, ls=(0, (3, 2)), label="rejected object"),
              plt.Line2D([], [], color=INK2, lw=0.8, label=f"U* = {params.ucrit:g} m/s"),
              plt.Line2D([], [], marker="o", color=INK, lw=0, label="centre of mass ($\\bar\\lambda, \\bar\\phi$)"),
              plt.Line2D([], [], color=BLUE, lw=3.5, label="major axis, ±½ axis length\n(its angle is the tilt α)"),
              plt.Line2D([], [], color=AQUA, lw=3.5, label="minor axis, ±½ axis length"),
              plt.Line2D([], [], color=ORANGE, lw=1.6, marker="o", label="length L: along the major axis,\nto the outline")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.6, 0.8), frameon=False, fontsize=8.5,
               labelspacing=0.9)
    fig.text(0.61, 0.4, "\n".join(lines) or "no candidate objects", va="top", fontsize=8.5, family="DejaVu Sans")
    fig.suptitle(title + (f"\n{note}" if note else ""), x=0.02, ha="left", fontsize=10.5, y=0.99)
    op = "≥" if params.inclusive_thresholds else ">"
    fig.text(0.02, 0.925 if note else 0.945, f"Accepted if L {op} L* = {geo['min_length_km']:.0f} km and "
             f"Lλ {op} Lλ* = {params.min_zonal_extent_deg:g}°.", fontsize=8, color=INK2)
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
