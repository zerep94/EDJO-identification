"""Lanczos low-pass time filter (Duchon, 1979) as used in the paper (61-day window, 10-day cut-off)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import correlate1d


def lanczos_weights(window: int, cutoff: float) -> np.ndarray:
    """Weights of a low-pass Lanczos filter.

    Identical to the weights used by the original implementation (taken from the Iris documentation example).
    ``cutoff`` is the cut-off frequency in inverse time steps, i.e. ``1/10`` for a 10-day cut-off on daily data.
    The weights are *not* renormalised to sum to one (see :func:`weight_sum`), matching the published results.
    """
    order = ((window - 1) // 2) + 1
    nwts = 2 * order + 1
    w = np.zeros([nwts])
    n = nwts // 2
    w[n] = 2 * cutoff
    k = np.arange(1.0, n)
    sigma = np.sin(np.pi * k / n) * n / (np.pi * k)
    firstfactor = np.sin(2.0 * np.pi * cutoff * k) / (np.pi * k)
    w[n - 1 : 0 : -1] = firstfactor * sigma
    w[n + 1 : -1] = firstfactor * sigma
    return w[1:-1]


def weight_sum(window: int = 61, cutoff_days: float = 10.0) -> float:
    """Sum of the filter weights; a value other than 1 rescales the time-mean wind slightly."""
    return float(lanczos_weights(window, 1.0 / cutoff_days).sum())


def filter_margin(window: int = 61, cutoff_days: float = 10.0) -> int:
    """Number of time steps lost at each end of the series by :func:`lowpass`."""
    return (len(lanczos_weights(window, 1.0 / cutoff_days)) - 1) // 2


def lowpass(data, window: int = 61, cutoff_days: float = 10.0, axis: int = 0, normalise: bool = False):
    """Apply the Lanczos filter along ``axis`` and return only the *valid* part.

    Like Iris ``cube.rolling_window`` (used by the original code) the output is shorter than the input:
    ``(window - 1) / 2`` points are lost at each end, and output index ``j`` corresponds to input index
    ``j + filter_margin()``. NaNs propagate to every output step whose window contains them.

    Parameters
    ----------
    normalise : bool
        Divide the weights by their sum so that the filter has exactly unit gain at zero frequency. The default
        (``False``) reproduces the published implementation.
    """
    w = lanczos_weights(window, 1.0 / cutoff_days)
    if normalise:
        w = w / w.sum()
    data = np.asarray(data)
    if data.shape[axis] < len(w):
        raise ValueError(f"Need at least {len(w)} time steps to apply the filter, got {data.shape[axis]}.")
    h = (len(w) - 1) // 2
    dtype = np.float64 if data.dtype == np.float64 else np.float32
    out = correlate1d(data.astype(dtype, copy=False), w, axis=axis, mode="constant")
    sl = [slice(None)] * data.ndim
    sl[axis] = slice(h, data.shape[axis] - h)
    return out[tuple(sl)]
