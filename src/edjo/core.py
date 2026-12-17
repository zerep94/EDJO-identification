"""Public entry point: run EDJO identification over a time series of 850 hPa zonal wind."""
from __future__ import annotations

import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Optional, Sequence

import numpy as np

from .detect import GridContext, describe_day, detect_day
from .filtering import filter_margin, lowpass
from .grid import canonicalise, grid_cell_area, is_full_circle
from .params import EDJOParams
from .results import EDJOResults
from .selection import time_steps_days


def _run_chunk(args):
    data, ctx = args
    return [detect_day(day, ctx) for day in data]


def find_edjos(
    u,
    lat: Optional[Sequence[float]] = None,
    lon: Optional[Sequence[float]] = None,
    time=None,
    area=None,
    params: Optional[EDJOParams] = None,
    *,
    lowpass_filter: bool = False,
    filter_window: int = 61,
    filter_cutoff_days: float = 10.0,
    normalise_filter: bool = False,
    n_jobs: int = 1,
    **param_kwargs,
) -> EDJOResults:
    """Identify eddy-driven jet objects in daily 850 hPa zonal wind.

    Parameters
    ----------
    u : array-like, ``xarray.DataArray`` or ``iris.cube.Cube``
        Zonal wind (m/s) with dimensions ``(time, lat, lon)`` (a single 2-D field is also accepted). For
        xarray/iris input ``lat``, ``lon`` and ``time`` are taken from the coordinates; a singleton
        pressure dimension is squeezed out.
    lat, lon : 1-D arrays
        Grid coordinates (degrees). Any ordering and either longitude convention (-180..180 or 0..360) is
        accepted; domains that cross the dateline are not. A grid covering the whole latitude circle is accepted
        with a warning, because objects that cross 180 degrees are cut in two there.
    time : 1-D array, optional
        Time stamps attached to the output: dates (numpy, datetime or cftime, in any calendar) or numbers, which are
        taken as days.
    area : 2-D array ``(lat, lon)``, optional
        Grid-cell area (m^2) in the same ordering as ``u``. Normally leave this out: it is then computed exactly
        for a regular lat/lon grid (:func:`edjo.grid.grid_cell_area`) after the grid has been sorted, so no area
        file is needed. Only pass it to reproduce results obtained with an external grid-area file.
    params : :class:`EDJOParams`, optional
        Algorithm parameters. Individual fields can also be given as keyword arguments, e.g.
        ``find_edjos(u, lat, lon, ucrit=10, min_length_km="auto")``.
    lowpass_filter : bool
        Apply the Lanczos low-pass filter (``filter_window`` days, ``filter_cutoff_days`` cut-off) before
        identification. Apply it to a *continuous* daily series and subset seasons afterwards; the first and
        last ``(filter_window - 1) / 2`` days are dropped. Warns if ``time`` is not in steps of one day.
    n_jobs : int
        Number of worker processes. Negative values count back from the number of cores, as in joblib:
        ``-1`` = all cores, ``-2`` = all but one. Days are independent so this scales linearly. On macOS and
        Windows, a script that uses ``n_jobs != 1`` must call ``find_edjos`` under ``if __name__ == "__main__":``.

    Returns
    -------
    :class:`EDJOResults`
    """
    u, lat, lon, time, area = _unpack(u, lat, lon, time, area)
    if params is None:
        params = EDJOParams(**param_kwargs)
    elif param_kwargs:
        params = replace(params, **param_kwargs)
    if not isinstance(params.ucrit, str) and params.ucrit <= 0:
        raise ValueError("ucrit must be positive: the moments use the wind as a (positive) mass density.")
    n = _resolve_n_jobs(n_jobs)

    if u.ndim == 2:
        u = u[None]
        time = None if time is None else np.atleast_1d(time)
    if u.ndim != 3:
        raise ValueError(f"Expected wind with dimensions (time, lat, lon); got shape {u.shape}.")
    if u.shape[1:] != (len(lat), len(lon)):
        raise ValueError(f"Wind shape {u.shape[1:]} does not match (len(lat), len(lon)) = {(len(lat), len(lon))}.")
    if len(lat) < 2 or len(lon) < 2:
        raise ValueError(f"The domain needs at least 2 latitudes and 2 longitudes; got {len(lat)} x {len(lon)}.")
    if area is None:
        # Computed on the canonical (sorted, -180..180) grid: cell edges taken from the input order would be wrong
        # whenever the longitudes are not monotonic, e.g. [0, 300, ..., 358] from a 0..360 file cut to 60W-0.
        lat, lon, u = canonicalise(lat, lon, u)
        area = grid_cell_area(lat, lon)
    else:
        area = np.asarray(area, dtype=np.float64)
        if area.shape != (len(lat), len(lon)):
            raise ValueError(f"area must have shape (len(lat), len(lon)) = {(len(lat), len(lon))}; got {area.shape}.")
        lat, lon, u, area = canonicalise(lat, lon, u, area)
    if time is None:
        time = np.arange(u.shape[0])
    time = np.asarray(time)
    if len(time) != u.shape[0]:
        raise ValueError("time must have the same length as the first dimension of u.")

    _warn_full_circle(lon)
    if lowpass_filter:
        _warn_not_daily(time)
        m = filter_margin(filter_window, filter_cutoff_days)
        u = lowpass(u, filter_window, filter_cutoff_days, axis=0, normalise=normalise_filter)
        time = time[m : len(time) - m]

    u = np.ascontiguousarray(u)
    ctx = GridContext(lat, lon, area, params)
    if n == 1 or u.shape[0] < 50:
        objects = [detect_day(u[t], ctx) for t in range(u.shape[0])]
    else:
        chunks = np.array_split(np.arange(u.shape[0]), n * 4)
        with ProcessPoolExecutor(max_workers=n) as ex:
            parts = ex.map(_run_chunk, [(u[c], ctx) for c in chunks if len(c)])
        objects = [o for part in parts for o in part]
    return EDJOResults(objects=objects, time=time, params=params, lat=lat, lon=lon, min_length_km=ctx.min_length)


def object_geometry(u, lat=None, lon=None, area=None, params: Optional[EDJOParams] = None, **param_kwargs) -> dict:
    """Outline, axes and length end points of every candidate object in ONE 2-D wind field, for plotting.

    Takes the same inputs as :func:`find_edjos` (no time filtering: pass an already filtered day). Returns
    ``{"lat", "lon", "min_length_km", "objects"}`` where ``objects`` is the list from
    :func:`edjo.detect.describe_day`: accepted and rejected objects, each with its outline, axes, length end points
    and whether it is accepted.
    """
    u, lat, lon, _, area = _unpack(u, lat, lon, None, area)
    u = np.squeeze(u)
    if u.ndim != 2:
        raise ValueError(f"object_geometry takes one 2-D (lat, lon) field; got shape {u.shape}.")
    params = replace(params, **param_kwargs) if params is not None else EDJOParams(**param_kwargs)
    if area is None:
        lat, lon, u = canonicalise(lat, lon, u)
        area = grid_cell_area(lat, lon)
    else:
        lat, lon, u, area = canonicalise(lat, lon, u, np.asarray(area, dtype=np.float64))
    _warn_full_circle(lon)
    ctx = GridContext(lat, lon, area, params)
    return dict(lat=lat, lon=lon, min_length_km=ctx.min_length, objects=describe_day(np.asarray(u, dtype=np.float64), ctx))


def _warn_full_circle(lon) -> None:
    if is_full_circle(lon):
        warnings.warn("The grid covers the whole latitude circle, but objects are not joined across 180 degrees: a jet "
                      "that crosses it is cut in two and may be rejected. Select a domain that does not cross it.",
                      UserWarning, stacklevel=3)


def _warn_not_daily(time) -> None:
    """Warn if the time filter is about to run over gaps or over data that are not daily."""
    step = time_steps_days(time, len(time))
    bad = np.flatnonzero(~(np.abs(step - 1.0) < 1e-3))
    if len(bad):
        i = int(bad[0])
        warnings.warn(f"The low-pass filter assumes a continuous daily series, but {len(bad)} of {len(step)} time steps "
                      f"are not one day (the first: {step[i]:g} days, from {time[i]} to {time[i + 1]}; numeric times are "
                      "taken as days). Filter the whole daily record and select seasons afterwards.",
                      UserWarning, stacklevel=3)


def _resolve_n_jobs(n_jobs) -> int:
    """Number of worker processes, joblib convention: ``-1`` = all cores, ``-2`` = all but one, ..."""
    import os

    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs must be a positive number of processes or negative (-1 = all cores); got 0.")
    if n_jobs < 0:
        return max(1, (os.cpu_count() or 1) + 1 + n_jobs)
    return n_jobs


def _unpack(u, lat, lon, time, area):
    """Accept numpy arrays, xarray.DataArray or iris.cube.Cube."""
    mod = type(u).__module__
    if mod.startswith("xarray"):
        from .io import _from_xarray

        return _from_xarray(u, lat, lon, time, area)
    if mod.startswith("iris"):
        from .io import _from_iris

        return _from_iris(u, lat, lon, time, area)
    if lat is None or lon is None:
        raise ValueError("lat and lon must be given when u is a plain array.")
    if np.ma.isMaskedArray(u):  # before np.asarray, which drops the mask and keeps the fill values as wind
        u = np.ma.filled(u.astype(np.float32 if u.dtype == np.float32 else np.float64), np.nan)
    u = np.asarray(u)
    return u, np.asarray(lat, float), np.asarray(lon, float), time, area
