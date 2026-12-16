"""Choosing one EDJO per day, three ways: largest mass (paper), continuity (``EDJOResults.primary``) and object
tracking (``EDJOResults.track_primary``). Writes a statistics table for DJF 1979/80-2019/20, track statistics, daily
time series of the selected jet latitude for the four winters with most > 20-degree jumps, and the number of jumps
per winter.

Usage::

    python era5_jet_selection.py OUTDIR --era5 U.nc [--area gridarea.nc]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import edjo  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": INK2, "savefig.dpi": 200, "savefig.bbox": "tight"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--era5", required=True)
    ap.add_argument("--area")
    a = ap.parse_args()
    OUT = a.outdir
    os.makedirs(OUT, exist_ok=True)
    kw = dict(lat_bounds=(15, 75), lon_bounds=(-60, 0))
    u = edjo.open_wind(a.era5, level=850, **kw).load()
    area = edjo.open_wind(a.area, **kw) if a.area else None
    res = edjo.find_edjos(u, area=area, lowpass_filter=True, n_jobs=-2)
    t = pd.DatetimeIndex(res.time).normalize()
    uf = edjo.lowpass(u.values)
    lat = u[u.dims[1]].values
    jli = lat[np.argmax(uf.mean(axis=2), axis=1)][: len(t)]

    w = t.year + (t.month == 12)
    k = np.flatnonzero(t.month.isin([12, 1, 2]) & (w >= 1980) & (w <= 2020))
    pair = k[:-1][np.diff(k) == 1]

    methods = {"old: largest mass": res.largest.phibar.to_numpy(),
               "continuity (best path)": res.primary(0.05).phibar.to_numpy(),
               "object tracking (dominant track)": res.track_primary().phibar.to_numpy()}
    colors = dict(zip(methods, (BLUE, ORANGE, AQUA), strict=True))
    rows = {}
    for name, phi in methods.items():
        d = np.abs(phi[pair + 1] - phi[pair])
        a, b = phi[pair], phi[pair + 1]
        both = np.isfinite(a) & np.isfinite(b)
        ok = np.isfinite(phi[k])
        rows[name] = {
            "days differing from old": int(np.sum(np.abs(phi[k] - methods["old: largest mass"][k]) > 1e-9)),
            "jumps > 10 deg": int(np.sum(d > 10)), "jumps > 20 deg": int(np.sum(d > 20)),
            "mean |daily change| (deg)": np.nanmean(d),
            "lag-1 autocorrelation": stats.pearsonr(a[both], b[both])[0],
            "lat mean": np.nanmean(phi[k]), "lat sd": np.nanstd(phi[k]),
            "r with JLI": stats.pearsonr(phi[k][ok], jli[k][ok])[0],
            "mean |lat - JLI| (deg)": np.mean(np.abs(phi[k][ok] - jli[k][ok])),
        }
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/djf_old_continuity_tracking.csv")

    # track statistics (DJF tracks)
    s = res.track_summary()
    s = s[pd.DatetimeIndex(s.start).normalize().isin(t[k])]
    tstats = pd.Series({
        "tracks starting in DJF": len(s),
        "median lifetime (days)": s.lifetime_days.median(),
        "mean lifetime (days)": s.lifetime_days.mean(),
        "% tracks lasting >= 10 days": 100 * np.mean(s.lifetime_days >= 10),
        "% tracks that split from another": 100 * np.mean(s.split_from >= 0),
        "% tracks that merge into another": 100 * np.mean(s.merged_into >= 0),
    })
    tstats.to_csv(f"{OUT}/djf_track_statistics.csv", header=["value"])
    s.to_csv(f"{OUT}/djf_tracks.csv")
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 250):
        print(tab.to_string())
        print(tstats.to_string())

    # ------------------------------------------------------------------------------------- time-series plots
    allobj = res.tracked()
    allobj["time"] = pd.DatetimeIndex(allobj.time).normalize()
    phi_old = methods["old: largest mass"]
    d_old = pd.Series(np.abs(np.diff(phi_old)), index=t[1:])
    wy_all = d_old.index.year + (d_old.index.month == 12)
    jumps = d_old[(d_old > 20) & np.isin(d_old.index, t[pair + 1]) & (wy_all >= 1980) & (wy_all <= 2020)]
    winters = (jumps.index.year + (jumps.index.month == 12)).value_counts().index[:4].tolist()
    for wy in winters:
        sel = np.flatnonzero((t >= pd.Timestamp(wy - 1, 12, 1)) & (t <= pd.Timestamp(wy, 2, 28)))
        tt = t[sel]
        objs = allobj[(allobj.time >= tt[0]) & (allobj.time <= tt[-1])]
        fig, axes = plt.subplots(3, 1, figsize=(11, 7.6), sharex=True, sharey=True)
        for ax, (name, phi) in zip(axes, methods.items(), strict=True):
            ax.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.plot(tt, jli[sel], color=INK2, lw=0.8, ls=(0, (3, 2)), label="jet latitude index (zonal-mean max)")
            if name.startswith("object"):  # draw every track as a thin line
                for _, g in objs.groupby("track_id"):
                    ax.plot(g.time, g.phibar, color=INK2, lw=0.7, alpha=0.6)
            ax.scatter(objs.time, objs.phibar, s=14, color="#bdbdbd", edgecolor="white", lw=0.4, zorder=3,
                       label="all EDJOs that day")
            ax.plot(tt, phi[sel], color=colors[name], lw=2, marker="o", ms=3, zorder=4, label="selected jet")
            dd = np.abs(np.diff(phi[sel]))
            n20 = int(np.nansum(dd > 20))
            ax.set_title(f"{name}: {n20} jump{'s' if n20 != 1 else ''} > 20° this winter", loc="left",
                         fontsize=9.5)
            ax.set_ylabel("latitude (°N)")
            ax.set_ylim(15, 75)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(loc="upper left", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0, 1.32))
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
        axes[-1].xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=0))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        fig.suptitle(f"ERA5 DJF {wy - 1}/{str(wy)[2:]}: daily jet latitude, three ways of choosing one EDJO per day "
                     "(flood segmentation, 61-day Lanczos filtered U850)", x=0.01, ha="left", fontsize=10.5, y=1.0)
        fig.text(0.01, 0.955, "Object tracking row: thin grey lines join objects of the same track (footprint "
                 "overlap ≥ 30%); the selected jet is the object on the track with the greatest lifetime mass.",
                 fontsize=8, color=INK2)
        fig.subplots_adjust(hspace=0.28, top=0.88)
        fig.savefig(f"{OUT}/timeseries_DJF{wy - 1}_{wy}.png")
        plt.close(fig)
        print("plotted winter", wy)

    # whole-record overview: number of jumps > 20 deg per winter for each method
    fig, ax = plt.subplots(figsize=(11, 3.2))
    yrs = np.arange(1980, 2021)
    width = 0.27
    for i, (name, phi) in enumerate(methods.items()):
        dd = pd.Series(np.abs(phi[pair + 1] - phi[pair]), index=t[pair + 1])
        cnt = (dd > 20).groupby(dd.index.year + (dd.index.month == 12)).sum().reindex(yrs, fill_value=0)
        ax.bar(yrs + (i - 1) * width, cnt.values, width=width - 0.03, color=colors[name], label=f"{name} "
               f"(total {int(cnt.sum())})")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylabel("jumps > 20° per winter")
    ax.set_xlabel("winter (year of January)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.18))
    fig.savefig(f"{OUT}/jumps_per_winter.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
