"""Maps of individual EDJOs, comparing the published code with the package's default method.

Left: ``EDJOParams.published()`` - the published code (pixel-based length, moments on the lat/lon map, strict
thresholds). Right: ``EDJOParams()`` - the paper's method with distances on the sphere (length along the moment major
axis through the wind-weighted centre, east-west distances scaled by cos(latitude), L >= L* and Llambda >= Llambda*).

For each day: filtered U850, the 8 m/s contour, every candidate object's outline (solid = accepted, dashed =
rejected), the wind-weighted centre of mass, the major and minor axes from the moments, and the line and end points
the length is measured between.

Usage::

    python plot_edjo_objects.py OUTDIR --era5 U.nc [--area gridarea.nc]   # picks DJF 1979/80-2019/20 days
    python plot_edjo_objects.py OUTDIR --synthetic                        # synthetic test winds
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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
PANELS = [  # (key, parameters, length method whose geometry is drawn, title)
    ("published", edjo.EDJOParams.published(), "legacy", "Published code: EDJOParams.published()"),
    ("new", edjo.EDJOParams(), "geodesic", "New default: EDJOParams() (geodesic length, cos φ metric, ≥ tests)"),
]
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "text.color": INK, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "figure.facecolor": SURFACE})


def new_axes(fig, spec, coast=True):
    if ccrs is None:
        ax = fig.add_subplot(spec)
        ax.set_aspect("equal")
        return ax, {}
    ax = fig.add_subplot(spec, projection=ccrs.PlateCarree())
    if coast:  # not for synthetic fields, which have no real geography
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor=INK2)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#cccccc")
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": 7, "color": INK2}
    return ax, {"transform": ccrs.PlateCarree()}


def draw_panel(ax, tr, u, geo, method, params, ucrit=8.0):
    lat, lon = geo["lat"], geo["lon"]
    vmax = max(30.0, float(np.nanmax(u)))
    cf = ax.contourf(lon, lat, u, levels=np.arange(0, vmax + 2, 2), cmap="Greys", extend="min", **tr)
    ax.contour(lon, lat, u, levels=[ucrit], colors=INK2, linewidths=0.8, **tr)
    ax.set_extent([lon.min() - 2, lon.max() + 2, lat.min() - 2, lat.max() + 2]) if ccrs else None
    lines, small = [], []
    for k, o in enumerate(geo["objects"]):
        g, acc = o[method]["geometry"], o[method]["accepted"]
        style = dict(color=INK, lw=1.8, ls="-") if acc else dict(color=INK, lw=1.0, ls=(0, (3, 2)))
        # outline: the cells of the object, at cell edges (same for both methods; legacy contours run through cells)
        ax.contour(lon, lat, o["mask"].astype(float), levels=[0.5], colors=style["color"], linewidths=style["lw"],
                   linestyles=[style["ls"]], **tr)
        if not o["zonal_ok"]:
            small.append(k + 1)
            continue
        if method == "legacy" and "outline" in g:
            la, lo = g["outline"]
            ax.plot(lo, la, color=INK2, lw=0.6, ls=":", **tr)  # the polygon the published code tests against
        # moment axes through the wind-weighted centre of mass
        c = np.array([o["lambdabar"], o["phibar"]])
        for name, col in (("major", BLUE), ("minor", AQUA)):
            la, lo = o["axes"][name]
            ax.plot(lo, la, color=col, lw=3.5, solid_capstyle="round", **tr)  # wide: the length line runs on top
        ax.plot(*c, "o", ms=6, color=INK, mec=SURFACE, mew=1.2, zorder=6, **tr)
        # length line and end points
        if method == "legacy" and "centroid" in g:
            ax.plot(g["centroid"][1], g["centroid"][0], "x", ms=6, mew=1.6, color=ORANGE, zorder=6, **tr)
        if "ends_true" in g:
            (la, lo), (lau, lou) = g["ends_true"], g["ends_used"]
            ax.plot(lo, la, color=ORANGE, lw=1.3, zorder=5, **tr)
            if method == "legacy":
                if "line" in g:
                    lla, llo = g["line"]
                    r, cc = np.nonzero(o["mask"])
                    keep = ((llo > lon[cc].min() - 6) & (llo < lon[cc].max() + 6)
                            & (lla > lat[r].min() - 6) & (lla < lat[r].max() + 6))
                    ax.plot(llo[keep], lla[keep], color=ORANGE, lw=0.7, ls="--", **tr)
                ax.plot(lo, la, "o", ms=6, mfc=SURFACE, mec=ORANGE, mew=1.5, zorder=7, **tr)
                ax.plot(lou, lau, "s", ms=5, color=ORANGE, mec=SURFACE, mew=0.8, zorder=8, **tr)
                for i in range(2):
                    ax.annotate("", xy=(lou[i], lau[i]), xytext=(lo[i], la[i]), zorder=8,
                                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1))  # PlateCarree: data = lon/lat
            else:
                ax.plot(lo, la, "o", ms=6, color=ORANGE, mec=SURFACE, mew=1.2, zorder=7, **tr)
        L = o[method]["length_km"]
        lines.append(f"{'●' if acc else '○'} #{k + 1} at {o['phibar']:.1f}°N: L = {L:,.0f} km, "
                     f"Lλ = {o['zonal_extent_deg']:.0f}°, α = {o['alpha']:.1f}° → {'accepted' if acc else 'rejected'}")
        ax.text(c[0], c[1] + 1.2, f"#{k + 1}", fontsize=8, ha="center", color=INK, zorder=9,
                bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.7, pad=0.5), **tr)
    if small:
        op = "<" if params.inclusive_thresholds else "≤"
        lines.append(f"○ + {len(small)} small component(s) with Lλ {op} 20°: rejected before the length test")
    return cf, lines


def plot_day(u, lat, lon, area, title, out, note="", coast=True):
    geos = {key: edjo.object_geometry(u, lat, lon, area=area, params=prm) for key, prm, _, _ in PANELS}
    geo = geos["new"]
    lat_c, lon_c = geo["lat"], geo["lon"]
    order_lat, order_lon = np.argsort(-np.asarray(lat)), np.argsort(((np.asarray(lon) + 180) % 360) - 180)
    u_can = np.asarray(u)[order_lat][:, order_lon]
    fig = plt.figure(figsize=(13, 6.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.11], hspace=0.13, wspace=0.08)
    texts = []
    for j, (key, prm, method, name) in enumerate(PANELS):
        ax, tr = new_axes(fig, gs[0, j], coast)
        cf, lines = draw_panel(ax, tr, u_can, dict(geos[key], lat=lat_c, lon=lon_c), method, prm)
        ax.set_title(name, loc="left")
        texts.append(lines)
    for j, lines in enumerate(texts):
        tx = fig.add_subplot(gs[1, j])
        tx.axis("off")
        tx.text(0, 1, "\n".join(lines) or "no candidate objects", va="top", fontsize=8, family="DejaVu Sans")
    cax = fig.add_axes([0.92, 0.32, 0.01, 0.5])
    fig.colorbar(cf, cax=cax, label="filtered U850 (m s$^{-1}$)")
    legend = [plt.Line2D([], [], color=INK, lw=1.8, label="accepted object"),
              plt.Line2D([], [], color=INK, lw=1, ls=(0, (3, 2)), label="rejected object"),
              plt.Line2D([], [], color=INK2, lw=0.8, label="U* = 8 m/s"),
              plt.Line2D([], [], marker="o", color=INK, lw=0, label="centre of mass ($\\bar\\lambda, \\bar\\phi$)"),
              plt.Line2D([], [], color=BLUE, lw=3.5, label="major axis (±½ length)"),
              plt.Line2D([], [], color=AQUA, lw=3.5, label="minor axis (±½ length)"),
              plt.Line2D([], [], color=INK2, lw=0.8, ls=":", label="published: polygon the line is tested against"),
              plt.Line2D([], [], marker="x", color=ORANGE, lw=0, label="published: unweighted pixel centroid"),
              plt.Line2D([], [], marker="o", mfc=SURFACE, mec=ORANGE, lw=0, label="published: where the line leaves the outline"),
              plt.Line2D([], [], marker="s", color=ORANGE, lw=0, label="published: points measured (after pixel conversion)"),
              plt.Line2D([], [], color=ORANGE, lw=1.6, marker="o", label="length line and end points")]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title + (f"\n{note}" if note else ""), x=0.01, ha="left", fontsize=10.5, y=0.99)
    fig.text(0.01, 0.915 if note else 0.94, f"L* = {geo['min_length_km']:.0f} km, Lλ* = 20°, U* = 8 m/s. "
             "Left: L > L*, Lλ > Lλ*. Right: L ≥ L*, Lλ ≥ Lλ*.",
             fontsize=8, color=INK2)
    fig.savefig(out)
    plt.close(fig)


def pick_days(u, lat, lon, area, times):
    """Scan every day and pick ones that illustrate the methods."""
    rows = []
    for t in range(len(u)):
        g = {key: edjo.object_geometry(u[t], lat, lon, area=area, params=prm)["objects"] for key, prm, _, _ in PANELS}
        acc_l = [o for o in g["published"] if o["legacy"]["accepted"]]
        acc_g = [o for o in g["new"] if o["geodesic"]["accepted"]]
        big = max(acc_l, key=lambda o: o["umass"], default=None)
        rows.append(dict(t=t, time=times[t], n_legacy=len(acc_l), n_geodesic=len(acc_g),
                         alpha=big["alpha"] if big else np.nan,
                         dlen=max((abs(a["legacy"]["length_km"] - b["geodesic"]["length_km"])  # same components
                                   for a, b in zip(g["published"], g["new"], strict=True) if a["zonal_ok"]),
                                  default=0.0)))
    df = pd.DataFrame(rows)
    picks = {}
    one = df[(df.n_legacy == 1) & (df.n_geodesic == 1)]
    picks["typical day (one EDJO)"] = int(one.iloc[(one.alpha - one.alpha.median()).abs().argsort().iloc[0]].t)
    two = df[df.n_legacy >= 2]
    if len(two):
        picks["split jet (two EDJOs)"] = int(two.iloc[len(two) // 2].t)
    picks["strong SW-NE tilt"] = int(df.loc[df.alpha.idxmax()].t)
    picks["negative (NW-SE) tilt"] = int(df.loc[df.alpha.idxmin()].t)
    picks["largest length difference, published vs new"] = int(df.loc[df.dlen.idxmax()].t)
    differ = df[df.n_legacy != df.n_geodesic]
    if len(differ):
        picks["published and new disagree on the number of EDJOs"] = int(differ.iloc[0].t)
        if len(differ) > 1:
            picks["published and new disagree (another day)"] = int(differ.iloc[len(differ) // 2].t)
    print(f"scanned {len(df)} days: published and new disagree on {len(differ)} days "
          f"(published {df.n_legacy.sum()} objects, new {df.n_geodesic.sum()})")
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
        table.to_csv(out / "era5_djf_method_comparison.csv", index=False)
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
