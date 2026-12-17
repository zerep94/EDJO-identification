"""Choosing one object per day: the "primary" jet, selected for continuity rather than mass alone.

On split-jet days the two branches often have similar mass, so the largest-mass object can flip between them from one
day to the next and the jet latitude appears to jump by 20 degrees or more. :func:`best_path` chooses, for each run of
consecutive days with objects, the sequence of objects that maximises

    sum over days of  log(Umass / largest Umass of that day)   -   jump_penalty * sum over days of |delta latitude|

by dynamic programming (the Viterbi algorithm), so the whole run is considered at once: a branch that is briefly
overtaken is kept, while a lasting shift to the other branch is followed. The first term is 0 for the largest
object and negative for the others (-0.69 for half the mass). ``jump_penalty = 0`` gives the largest-mass object.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def time_steps_days(time, n: int) -> np.ndarray:
    """Time steps in days between consecutive entries; all 1 when there is no usable time axis.

    Date objects (datetime, cftime) are subtracted from each other, so steps are counted in their own calendar.
    Numbers are taken as days."""
    if time is None:
        return np.ones(max(n - 1, 0))
    t = np.asarray(time)
    try:
        if t.dtype.kind in "iuf":
            return np.diff(t.astype(float))
        if t.dtype == object:
            return np.array([(b - a).total_seconds() / 86400.0 for a, b in zip(t[:-1], t[1:], strict=True)], dtype=float)
        return np.diff(t.astype("datetime64[ns]")) / np.timedelta64(1, "D")
    except (AttributeError, TypeError, ValueError):
        return np.ones(max(n - 1, 0))


def _runs(objects: Sequence[list], time, max_gap_days: float) -> List[range]:
    """Runs of consecutive days that have objects; a day without objects or a time step longer than
    ``max_gap_days`` ends a run."""
    n = len(objects)
    step = time_steps_days(time, n)
    runs, start = [], None
    for i in range(n):
        if not objects[i]:
            if start is not None:
                runs.append(range(start, i))
            start = None
            continue
        if start is None:
            start = i
        elif step[i - 1] > max_gap_days + 1e-9:
            runs.append(range(start, i))
            start = i
    if start is not None:
        runs.append(range(start, n))
    return runs


def best_path(objects: Sequence[list], time=None, jump_penalty: float = 0.05, max_gap_days: float = 1.0) -> np.ndarray:
    """Index (within each day) of the primary object; -1 on days without objects. See the module docstring.

    Parameters
    ----------
    objects : list (one per day) of lists of dicts with ``"umass"`` and ``"phibar"``.
    time : array-like, optional
        Times of the days; a step longer than ``max_gap_days`` (e.g. between seasons) starts a new run.
    jump_penalty : float
        Cost per degree of latitude change between consecutive days, in units of log mass ratio. With 0.05 a
        20-degree jump costs as much as taking, for one day, an object with e^-1 = 37% of the largest mass.
    """
    if jump_penalty < 0:
        raise ValueError("jump_penalty must be >= 0")
    out = np.full(len(objects), -1, dtype=int)
    for run in _runs(objects, time, max_gap_days):
        scores, lats, back = [], [], []
        for d in run:
            m = np.array([o["umass"] for o in objects[d]], dtype=float)
            scores.append(np.log(m / m.max()))
            lats.append(np.array([o["phibar"] for o in objects[d]], dtype=float))
        total = scores[0].copy()
        for k in range(1, len(scores)):
            # cand[i, j]: reach object i today from object j yesterday
            cand = total[None, :] - jump_penalty * np.abs(lats[k][:, None] - lats[k - 1][None, :])
            j = np.argmax(cand, axis=1)  # first maximum: ties go to the earlier (stronger-seed) object
            back.append(j)
            total = scores[k] + cand[np.arange(len(j)), j]
        i = int(np.argmax(total))
        path = [i]
        for j in reversed(back):
            i = int(j[i])
            path.append(i)
        out[list(run)] = path[::-1]
    return out
