"""Figures of the EDJO diagnostics for the subset analysed in Perez et al. (2024): DJF, winters 1979/80-2019/20.

Usage::

    python era5_paper_figures.py edjo_era5.nc outdir/            # edjo_era5.nc from EDJOResults.to_netcdf()

Uses the largest-mass object of each day (the ``largest_*`` variables), as the paper does. Days without an EDJO are
missing (NaN), not zero. Writes four PNGs: distributions, scatter plots, winter-mean time series, daily time series.
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from scipy import stats  # noqa: E402

FIRST, LAST = 1980, 2020  # winters named by their Jan-Feb year: Dec 1979-Feb 1980 ... Dec 2019-Feb 2020 (3701 days)
EXAMPLE_WINTERS = (2010, 2014)  # 2009/10 (strongly negative NAO) and 2013/14 (stormy, positive NAO)

# Reference palette (validated): categorical slots 1-3, text inks, recessive grid.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

VARS = {  # name: (label, units, scale)
    "phibar": ("Latitude $\\bar{\\phi}$", "°N", 1),
    "lambdabar": ("Longitude $\\bar{\\lambda}$", "°E", 1),
    "alpha": ("Tilt $\\alpha$", "°", 1),
    "umean": ("Strength $U_{mean}$", "m s$^{-1}$", 1),
    "umass": ("Mass $U_{mass}$", "10$^{13}$ m$^3$ s$^{-1}$", 1e-13),
    "area": ("Area", "10$^{12}$ m$^2$", 1e-12),
    "major_axis_length": ("Major axis length", "km", 1),
    "minor_axis_length": ("Minor axis length", "km", 1),
}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def load(path):
    ds = xr.open_dataset(path)
    t = pd.DatetimeIndex(ds.time.values)
    winter = t.year + (t.month == 12)
    keep = t.month.isin([12, 1, 2]) & (winter >= FIRST) & (winter <= LAST)
    df = pd.DataFrame({v: ds[f"largest_{v}"].values[keep] * VARS[v][2] for v in VARS}, index=t[keep])
    df["n_objects"] = ds.n_objects.values[keep]
    df["winter"] = winter[keep]
    a = ds.attrs
    published = a.get("param_length_method") == "legacy" and a.get("param_physical_metric") == "False"
    df.attrs["settings"] = ("published code, EDJOParams.published()" if published
                            else f"edjo defaults: length_method={a.get('param_length_method')}, "
                                 f"physical_metric={a.get('param_physical_metric')}, "
                                 f"inclusive_thresholds={a.get('param_inclusive_thresholds')}")
    return df


def subtitle(fig, df, extra=""):
    fig.text(0.01, 0.995, f"ERA5 U850, DJF {FIRST - 1}/{str(FIRST)[2:]}–{LAST - 1}/{str(LAST)[2:]} ({len(df)} days), "
             f"largest-mass EDJO per day; days without an EDJO ({(df.n_objects == 0).sum()}) omitted{extra}\n"
             f"Settings: {df.attrs['settings']}",
             ha="left", va="top", color=INK2, fontsize=8)


def distributions(df, out):
    fig, axes = plt.subplots(3, 3, figsize=(11, 9))
    for ax, (v, (label, units, _)) in zip(axes.flat, VARS.items(), strict=False):
        x = df[v].dropna()
        ax.hist(x.clip(*np.percentile(x, [0.1, 99.9])), bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.8)
        ax.axvline(x.mean(), color=INK, lw=1.2, ls="--")
        ax.set_title(label, loc="left")
        ax.set_xlabel(units)
        lo, hi = np.percentile(x, [0.1, 99.9])  # a handful of extreme days would otherwise stretch the axis
        if (x < lo).any() or (x > hi).any():
            ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        ax.text(0.02, 0.96, f"mean {x.mean():.4g}\nsd {x.std():.3g}\nskew {stats.skew(x):.2f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=8, color=INK2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=1.5))
    ax = axes.flat[-1]
    counts = df.n_objects.value_counts().reindex(range(df.n_objects.max() + 1), fill_value=0)
    pct = 100 * counts / counts.sum()
    ax.bar(pct.index, pct.values, color=BLUE, width=0.6, edgecolor=SURFACE)
    for k, p in pct.items():
        ax.text(k, p + 2, f"{p:.1f}%", ha="center", fontsize=8, color=INK)
    ax.set_title("EDJOs per day", loc="left")
    ax.set_xlabel("number of objects")
    ax.set_ylabel("% of days")
    ax.set_xticks(pct.index)
    ax.set_ylim(0, 105)
    for a in axes[:, 0]:
        a.set_ylabel("days")
    subtitle(fig, df)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def scatters(df, out):
    pairs = [("phibar", "alpha"), ("phibar", "umean"), ("phibar", "umass"),
             ("alpha", "umean"), ("lambdabar", "phibar"), ("umean", "umass")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, (xv, yv) in zip(axes.flat, pairs, strict=True):
        d = df[[xv, yv]].dropna()
        ax.scatter(d[xv], d[yv], s=5, color=BLUE, alpha=0.35, linewidths=0)
        slope, icept, r, p, _ = stats.linregress(d[xv], d[yv])
        xx = np.linspace(d[xv].min(), d[xv].max(), 2)
        ax.plot(xx, icept + slope * xx, color=ORANGE, lw=2)
        ax.set_xlabel(f"{VARS[xv][0]} ({VARS[xv][1]})")
        ax.set_ylabel(f"{VARS[yv][0]} ({VARS[yv][1]})")
        ax.text(0.02, 0.97, f"r = {r:.2f}   (r² = {r * r:.2f})", transform=ax.transAxes, va="top", fontsize=9,
                color=INK, bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.8, pad=1.5))
    subtitle(fig, df, "; orange line: least-squares fit")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def winter_series(df, out):
    g = df.groupby("winter")
    show = ["phibar", "alpha", "umean", "umass"]
    fig, axes = plt.subplots(len(show) + 1, 1, figsize=(10, 11), sharex=True)
    for ax, v in zip(axes, show, strict=False):
        q = g[v].quantile([0.25, 0.75]).unstack()
        m = g[v].mean()
        ax.fill_between(m.index, q[0.25], q[0.75], color=BLUE, alpha=0.18, linewidth=0, label="interquartile range of days")
        ax.plot(m.index, m.values, color=BLUE, lw=2, marker="o", ms=3.5, label="winter mean")
        tr = stats.linregress(m.index, m.values)
        ax.plot(m.index, tr.intercept + tr.slope * m.index, color=INK2, lw=1, ls="--")
        ax.text(0.99, 0.95, f"trend {10 * tr.slope:+.2g} {VARS[v][1]} / decade (p = {tr.pvalue:.2f})", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=INK2)
        ax.set_ylabel(f"{VARS[v][0]}\n({VARS[v][1]})")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    ax = axes[-1]
    n = g.n_objects
    zero = 100 * n.apply(lambda s: (s == 0).mean())
    two = 100 * n.apply(lambda s: (s >= 2).mean())
    w = 0.38
    ax.bar(zero.index - w / 2, zero.values, width=w, color=ORANGE, label="no EDJO", edgecolor=SURFACE, linewidth=0.5)
    ax.bar(two.index + w / 2, two.values, width=w, color=AQUA, label="two or more EDJOs", edgecolor=SURFACE, linewidth=0.5)
    ax.set_ylabel("% of days\nin winter")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    ax.set_xlabel("winter (year of January)")
    subtitle(fig, df, "; dashed: linear trend of the winter means")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out)
    plt.close(fig)


def daily_series(df, out):
    show = ["phibar", "alpha", "umean"]
    fig, axes = plt.subplots(len(show), len(EXAMPLE_WINTERS), figsize=(12, 8), sharey="row", sharex="col")
    for j, wy in enumerate(EXAMPLE_WINTERS):
        d = df[df.winter == wy]
        for i, v in enumerate(show):
            ax = axes[i, j]
            ax.plot(d.index, d[v], color=BLUE, lw=1.5)
            two = d[d.n_objects >= 2]
            ax.scatter(two.index, two[v], s=22, color=AQUA, edgecolor=SURFACE, linewidth=1, zorder=3,
                       label="day with 2+ EDJOs (largest shown)")
            for t0 in d.index[d.n_objects == 0]:
                ax.axvspan(t0 - pd.Timedelta(hours=12), t0 + pd.Timedelta(hours=12), color=ORANGE, alpha=0.25, lw=0)
            ax.axhline(df[v].mean(), color=INK2, lw=1, ls="--")
            if j == 0:
                ax.set_ylabel(f"{VARS[v][0]}\n({VARS[v][1]})")
            if i == 0:
                ax.set_title(f"Winter {wy - 1}/{str(wy)[2:]}", loc="left")
        axes[-1, j].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
    handles = [plt.Line2D([], [], color=BLUE, lw=1.5, label="daily value"),
               plt.Line2D([], [], color=INK2, lw=1, ls="--", label="1979–2020 DJF mean"),
               plt.Line2D([], [], marker="o", color=AQUA, lw=0, label="day with 2+ EDJOs (largest shown)"),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=0.25, label="day without an EDJO")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    subtitle(fig, df)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def main(path, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = load(path)
    distributions(df, outdir / "1_distributions.png")
    scatters(df, outdir / "2_scatter.png")
    winter_series(df, outdir / "3_winter_timeseries.png")
    daily_series(df, outdir / "4_daily_timeseries.png")
    df.to_csv(outdir / "edjo_djf_1979_2020_largest.csv", index_label="time")
    print(f"{len(df)} days -> {outdir}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
