"""Figures comparing the original published code (legacy/) with the edjo package.

Requires edjo 2.x (pip install "edjo<3"): it uses EDJOParams.published() and the length/metric options removed in 3.0.

Part A uses synthetic winds (benchmarks/synth.py) and runs both codes. Part B (optional) compares the published ERA5
output files with the package, re-run on the same ERA5 input::

    python plot_old_vs_new.py OUTDIR
    python plot_old_vs_new.py OUTDIR --era5 U.nc --era5-alt U850.nc --area gridarea.nc --published PREFIX

``PREFIX`` is the published output without ``_lm.npz`` / ``_full.npz``. Part B uses EDJOParams.published(), the settings of the paper
(60W-0, 15-75N, 850 hPa, U*=8 m/s, L*=1661 km, L_lambda*=20 deg, 61-day Lanczos filter).
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import edjo  # noqa: E402
from harness_legacy import run_original  # noqa: E402
from synth import grid_area, make_grid, make_winds  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # validated categorical slots 1-3
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "figure.facecolor": SURFACE,
})

# legacy key -> package key, label, units, scale for display
FIELDS = {
    "phibar": ("phibar", "Latitude $\\bar{\\phi}$", "°N", 1),
    "lambdabar": ("lambdabar", "Longitude $\\bar{\\lambda}$", "°E", 1),
    "alpha": ("alpha", "Tilt $\\alpha$", "°", 1),
    "umean": ("umean", "Strength $U_{mean}$", "m s$^{-1}$", 1),
    "umass": ("umass", "Mass $U_{mass}$", "10$^{13}$ m$^3$ s$^{-1}$", 1e-13),
    "area": ("area", "Area", "10$^{12}$ m$^2$", 1e-12),
    "major": ("major_axis_length", "Major axis length", "km", 1),
    "minor": ("minor_axis_length", "Minor axis length", "km", 1),
}
GRIDS = [(2.0, 1000, BLUE), (1.0, 200, ORANGE), (0.5, 40, AQUA)]  # step (deg), days, colour
FLOOR = 1e-17  # |relative difference| shown for identical values on log axes


def note(fig, text):
    fig.text(0.01, 0.995, text, ha="left", va="top", color=INK2, fontsize=8)


def reldiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.maximum(np.abs(b - a) / np.maximum(np.abs(a), 1e-300), FLOOR)


# ------------------------------------------------------------------------------------------- A: synthetic
def run_synthetic():
    rows, counts, timing = [], [], []
    for step, n, _ in GRIDS + [(0.25, 8, None)]:
        lat, lon = make_grid(step)
        area = grid_area(lat, lon)
        w = make_winds(n, lat, lon, seed=11)
        t = time.perf_counter()
        ref, _ = run_original(w, lat, lon, area)
        t_old = (time.perf_counter() - t) / n * 1e3
        t = time.perf_counter()
        new = edjo.find_edjos(w, lat, lon, area=area, params=edjo.EDJOParams.published())
        t_new = (time.perf_counter() - t) / n * 1e3
        timing.append(dict(step=step, old=t_old, new=t_new))
        counts.append(dict(step=step, days=n, same=sum(len(a) == len(b) for a, b in zip(ref, new.objects))))
        for a_day, b_day in zip(ref, new.objects):
            for a, b in zip(a_day, b_day):
                rows.append({"step": step, **{f"old_{k}": abs(a[k]) if k == "minor" else a[k] for k in FIELDS},
                             **{f"new_{k}": b[v[0]] for k, v in FIELDS.items()}})
        print(f"synthetic {step} deg: {n} days, old {t_old:.1f} ms/day, new {t_new:.2f} ms/day")
    return pd.DataFrame(rows), pd.DataFrame(counts), pd.DataFrame(timing)


def fig_a1(df, out):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    for ax, (k, (_, label, units, sc)) in zip(axes.flat, FIELDS.items()):
        for step, _, col in GRIDS:
            d = df[df.step == step]
            ax.scatter(d[f"old_{k}"] * sc, d[f"new_{k}"] * sc, s=10, color=col, alpha=0.6, linewidths=0,
                       label=f"{step:g}° grid")
        lim = [df[[f"old_{k}", f"new_{k}"]].min().min() * sc, df[[f"old_{k}", f"new_{k}"]].max().max() * sc]
        ax.plot(lim, lim, color=INK2, lw=1, ls="--", zorder=0)
        ax.set_title(label, loc="left")
        ax.set_xlabel(f"original code ({units})")
        ax.set_ylabel(f"new code ({units})")
        ax.text(0.97, 0.04, f"max rel. diff\n{reldiff(df[f'old_{k}'], df[f'new_{k}']).max():.0e}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=INK2)
    axes.flat[0].legend(frameon=False, fontsize=8, loc="upper left")
    note(fig, f"Synthetic winds: every object found by both codes ({len(df)} objects); dashed line: 1:1. "
              "Points on the line = identical results.")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def fig_a2(df, counts, timing, out):
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.2, 1, 1.2])
    ax = fig.add_subplot(gs[0])
    keys = list(FIELDS)
    for i, k in enumerate(keys):
        r = reldiff(df[f"old_{k}"], df[f"new_{k}"])
        jitter = np.random.default_rng(i).uniform(-0.25, 0.25, len(r))
        ax.scatter(i + jitter, r, s=4, color=BLUE, alpha=0.35, linewidths=0)
        ax.text(i, 3e-5, f"{(r == FLOOR).mean():.0%}\nidentical", ha="center", fontsize=7.5, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(FLOOR / 3, 1e-3)
    ax.axhline(1e-9, color=ORANGE, lw=1.5, ls="--")
    ax.text(len(keys) - 0.5, 1.3e-9, "test tolerance 1e-9", ha="right", fontsize=8, color=INK)
    ax.set_xticks(range(len(keys)), [FIELDS[k][1] for k in keys], rotation=30, ha="right")
    ax.set_ylabel("|new − old| / |old|   (identical plotted at 1e-17)")
    ax.set_title("Size of the differences, per object", loc="left")

    ax = fig.add_subplot(gs[1])
    pct = 100 * counts.same / counts.days
    ax.bar(range(len(counts)), pct, color=BLUE, width=0.6)
    for i, (p, n) in enumerate(zip(pct, counts.days)):
        ax.text(i, p + 2, f"{p:.0f}%", ha="center", fontsize=8.5)
        ax.text(i, 4, f"{n}\ndays", ha="center", fontsize=7.5, color=SURFACE)
    ax.set_xticks(range(len(counts)), [f"{s:g}°" for s in counts.step])
    ax.set_ylim(0, 118)
    ax.set_ylabel("% of days with the same number of objects")
    ax.set_title("Object counts agree", loc="left")

    ax = fig.add_subplot(gs[2])
    x = np.arange(len(timing))
    ax.bar(x - 0.2, timing.old, width=0.38, color=ORANGE, label="original code")
    ax.bar(x + 0.2, timing.new, width=0.38, color=BLUE, label="new code")
    for i, r in timing.iterrows():
        ax.text(i, max(r.old, r.new) * 1.4, f"{r.old / r.new:.0f}×", ha="center", fontsize=8.5)
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{s:g}°" for s in timing.step])
    ax.set_ylabel("run time per day (ms, log scale)")
    ax.set_ylim(top=timing.old.max() * 6)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Speed (one core)", loc="left")
    note(fig, "Synthetic winds; new code with EDJOParams.published() (the settings of the original code). 0.25° timing from 8 days only.")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ B: ERA5
def published_largest(prefix):
    lm = np.load(prefix + "_lm.npz", allow_pickle=True)
    n = lm["labels"].astype(int)
    out = {"n_objects": n}
    for k in ("phibar", "lambdabar", "alpha", "umean", "umass", "area"):
        if k in lm.files:
            v = np.array([float(x[0]) if isinstance(x, (list, np.ndarray)) and np.ndim(x) else float(x) for x in lm[k]])
            out[k] = np.where(n > 0, v, np.nan)
    return pd.DataFrame(out)


def run_era5(u_path, alt_path, area_path):
    kw = dict(lat_bounds=(15, 75), lon_bounds=(-60, 0))
    area = edjo.open_wind(area_path, **kw) if area_path else None
    u = edjo.open_wind(u_path, level=850, **kw).load()
    pub = edjo.EDJOParams.published()
    runs = {"new": edjo.find_edjos(u, area=area, lowpass_filter=True, params=pub)}
    runs["new, computed area"] = edjo.find_edjos(u, lowpass_filter=True, params=pub)
    runs["geodesic length"] = edjo.find_edjos(u, area=area, lowpass_filter=True, params=pub, length_method="geodesic")
    runs["zonal ≥ (paper text)"] = edjo.find_edjos(u, area=area, lowpass_filter=True, params=pub, inclusive_thresholds=True)
    runs["physical metric"] = edjo.find_edjos(u, area=area, lowpass_filter=True, params=pub, physical_metric=True)
    runs["new default"] = edjo.find_edjos(u, area=area, lowpass_filter=True)
    if alt_path:
        runs["new, U850.nc input"] = edjo.find_edjos(edjo.open_wind(alt_path, **kw).load(), area=area,
                                                     lowpass_filter=True, params=pub)
    return runs


def largest(res):
    df = res.largest.copy()
    df["time"] = pd.DatetimeIndex(df.time)
    return df


def djf_mask(time):
    t = pd.DatetimeIndex(time)
    w = t.year + (t.month == 12)
    return np.asarray(t.month.isin([12, 1, 2]) & (w >= 1980) & (w <= 2020))


def fig_b1(old, runs, out):
    inputs = [("new", "U.nc, level 850 (the input of the published files)", BLUE)]
    if "new, U850.nc input" in runs:
        inputs.append(("new, U850.nc input", "U850.nc (May 1981 differs from U.nc)", ORANGE))
    keys = ["phibar", "alpha", "umean", "umass"]
    fig, axes = plt.subplots(len(keys) + 1, 1, figsize=(12, 10), sharex=True)
    t = pd.DatetimeIndex(largest(runs["new"]).time)
    for (name, label, col) in inputs[::-1]:
        new = largest(runs[name])
        for ax, k in zip(axes, keys):
            ok = (old.n_objects.values > 0) & (new.n_objects.values > 0)
            if k == "alpha":
                d = np.maximum(np.abs(new[k].values - old[k].values), FLOOR)
            else:
                d = reldiff(old[k].values, new[k].values)
            ax.scatter(t[ok], d[ok], s=2, color=col, alpha=0.5, linewidths=0, label=label)
        diff = np.flatnonzero(old.n_objects.values != new.n_objects.values)
        axes[-1].scatter(t[diff], old.n_objects.values[diff] - new.n_objects.values[diff], s=14, color=col, label=label)
    for ax, k in zip(axes, keys):
        ax.set_yscale("log")
        ax.set_ylim(FLOOR / 3, 10)
        ax.set_ylabel(("|Δ| (degrees)" if k == "alpha" else "|Δ| / |old|") + f"\n{FIELDS[k][1]}")
    axes[0].legend(frameon=False, fontsize=8, markerscale=4, loc="upper left", ncol=2)
    axes[-1].axhline(0, color=INK2, lw=1)
    axes[-1].set_ylabel("objects:\nold − new")
    axes[-1].set_ylim(-2.5, 2.5)
    axes[-1].text(0.01, 0.9, f"days with a different count: " + ", ".join(
        f"{(old.n_objects.values != largest(runs[n]).n_objects.values).sum()} ({lab.split(' ')[0].rstrip(',')})"
        for n, lab, _ in inputs),
        transform=axes[-1].transAxes, fontsize=8, color=INK2, va="top")
    note(fig, "ERA5, every filtered day 1959–2020: published output (original code) vs new code, largest-mass EDJO. "
              "Identical values plotted at 1e-17.")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out)
    plt.close(fig)


def fig_b2(old, runs, out):
    new, calc = largest(runs["new"]), largest(runs["new, computed area"])
    m = djf_mask(new.time)
    keys = ["phibar", "alpha", "umean", "umass"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    for ax, k in zip(axes[0], keys):
        _, label, units, sc = FIELDS[k]
        a, b = old[k].values[m] * sc, new[k].values[m] * sc
        bins = np.linspace(np.nanpercentile(a, 0.2), np.nanpercentile(a, 99.8), 40)
        ax.hist(a, bins=bins, color=ORANGE, alpha=0.55, label="published (original code)")
        ax.hist(b, bins=bins, histtype="step", color=BLUE, lw=2, label="new code, EDJOParams.published()")
        ax.set_title(label, loc="left")
        ax.set_xlabel(units)
        ax.text(0.98, 0.96, f"mean old {np.nanmean(a):.4g}\nmean new {np.nanmean(b):.4g}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=INK2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    axes[0, 0].set_ylabel("days")
    for ax, k in zip(axes[1], keys):
        d = (calc[k].values[m] - new[k].values[m]) * FIELDS[k][3]
        d = d[np.isfinite(d)]
        e = int(np.floor(np.log10(np.abs(d).max()))) if np.abs(d).max() > 0 else 0
        ax.hist(d / 10.0**e, bins=40, color=AQUA, edgecolor=SURFACE, linewidth=0.5)
        ax.set_xlabel(f"computed − gridarea.nc (×10$^{{{e}}}$ {FIELDS[k][2]})")
        ax.set_title(f"{FIELDS[k][1]}: built-in area vs file", loc="left", fontsize=9)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    axes[1, 0].set_ylabel("days")
    note(fig, f"ERA5 DJF 1979/80–2019/20 ({m.sum()} days). Top: published files vs new code (identical, so the outlines "
              "sit on the bars). Bottom: new code with its built-in cell areas vs the cdo gridarea file.")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)


def fig_b3(runs, out):
    base = largest(runs["new"])
    m = djf_mask(base.time)
    opts = [("geodesic length", BLUE), ("zonal ≥ (paper text)", ORANGE), ("physical metric", AQUA),
            ("new default", INK)]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, k in zip(axes[:3], ["phibar", "alpha", "major"]):
        key = FIELDS[k][0]
        a = base[key].values[m] * FIELDS[k][3]
        every = np.concatenate([a] + [largest(runs[n])[key].values[m] * FIELDS[k][3] for n, _ in opts])
        bins = np.linspace(np.nanpercentile(every, 0.3), np.nanpercentile(every, 99.7), 35)
        ax.hist(a, bins=bins, color=INK2, alpha=0.3, label="published code")
        for name, col in opts:
            ax.hist(largest(runs[name])[key].values[m] * FIELDS[k][3], bins=bins, histtype="step",
                    lw=2.4 if col == INK else 1.5, ls="--" if col == INK else "-", color=col, label=name)
        ax.set_title(FIELDS[k][1], loc="left")
        ax.set_xlabel(FIELDS[k][2])
    axes[0].set_ylabel("days")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False, fontsize=8.5)
    ax = axes[3]
    names = ["published"] + [n for n, _ in opts]
    cols = [INK2] + [c for _, c in opts]
    width = 0.16
    for j, (name, col) in enumerate(zip(names, cols, strict=True)):
        n = largest(runs["new" if name == "published" else name]).n_objects.values[m]
        pct = [100 * (n == 0).mean(), 100 * (n == 1).mean(), 100 * (n >= 2).mean()]
        ax.bar(np.arange(3) + (j - 2) * width, pct, width=width, color=col, alpha=0.4 if name == "published" else 1,
               label=name)
    ax.set_yscale("log")
    ax.set_xticks(range(3), ["0", "1", "2+"])
    ax.set_xlabel("EDJOs per day")
    ax.set_ylabel("% of days (log)")
    ax.set_title("Objects per day", loc="left")
    note(fig, "ERA5 DJF 1979/80–2019/20: the published code (EDJOParams.published()), each option on its own, and the "
              "new default = geodesic length + ≥ tests (docs/METHODOLOGY_REVIEW.md).")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--era5")
    ap.add_argument("--era5-alt")
    ap.add_argument("--area")
    ap.add_argument("--published")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    df, counts, timing = run_synthetic()
    fig_a1(df, out / "A1_synthetic_old_vs_new.png")
    fig_a2(df, counts, timing, out / "A2_synthetic_differences_and_speed.png")
    timing.to_csv(out / "synthetic_timing.csv", index=False)

    if a.era5 and a.published:
        runs = run_era5(a.era5, a.era5_alt, a.area)
        old = published_largest(a.published)
        fig_b1(old, runs, out / "B1_era5_differences_over_time.png")
        fig_b2(old, runs, out / "B2_era5_djf_distributions.png")
        fig_b3(runs, out / "B3_era5_optional_corrections.png")
    print("figures ->", out)


if __name__ == "__main__":
    main()
