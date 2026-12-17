"""Tracking EDJOs from day to day by the overlap of their footprints.

Objects on consecutive days belong to the same *track* when they share enough grid cells: the overlap is the number
of shared cells divided by the cells of the smaller object, so a jet that grows, shrinks or drifts a few grid points
is still followed. On each pair of days the continuations are a one-to-one matching that maximises the total
overlap (``scipy.optimize.linear_sum_assignment``) among pairs with overlap >= ``min_overlap``. Then

* an object on day t+1 that overlaps a track already continued by another object starts a new track that is
  recorded as having *split* from it;
* a track that ends while overlapping an object on day t+1 is recorded as having *merged* into that object's track;
* any other unmatched object starts a new track, and any other unmatched track ends.

A day without objects, or a time step longer than ``max_gap_days``, ends every track.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np


def footprint(r0: int, c0: int, mask: np.ndarray) -> tuple:
    """Compact footprint of an object: bounding-box origin, shape and bit-packed mask."""
    return (int(r0), int(c0), int(mask.shape[0]), int(mask.shape[1]), np.packbits(mask, axis=None))


def _unpack(fp) -> tuple:
    r0, c0, h, w, bits = fp
    return r0, c0, np.unpackbits(bits, count=h * w).reshape(h, w).astype(bool)


def overlap_matrix(fps_a: Sequence, fps_b: Sequence) -> np.ndarray:
    """``ov[i, j]`` = shared cells of objects ``a[i]`` and ``b[j]`` / cells of the smaller of the two."""
    A = [_unpack(f) for f in fps_a]
    B = [_unpack(f) for f in fps_b]
    ov = np.zeros((len(A), len(B)))
    for i, (ra, ca, ma) in enumerate(A):
        na = ma.sum()
        for j, (rb, cb, mb) in enumerate(B):
            r_lo, r_hi = max(ra, rb), min(ra + ma.shape[0], rb + mb.shape[0])
            c_lo, c_hi = max(ca, cb), min(ca + ma.shape[1], cb + mb.shape[1])
            if r_lo >= r_hi or c_lo >= c_hi:
                continue
            sa = ma[r_lo - ra:r_hi - ra, c_lo - ca:c_hi - ca]
            sb = mb[r_lo - rb:r_hi - rb, c_lo - cb:c_hi - cb]
            ov[i, j] = np.count_nonzero(sa & sb) / min(na, mb.sum())
    return ov


@dataclass
class Tracks:
    """Result of :func:`track_objects`. ``ids[t][k]`` is the track of object ``k`` on day ``t``;
    ``split_from[n]`` / ``merged_into[n]`` the track that track ``n`` split from / merged into (-1: none)."""

    ids: List[np.ndarray]
    split_from: List[int] = field(default_factory=list)
    merged_into: List[int] = field(default_factory=list)

    @property
    def n_tracks(self) -> int:
        return len(self.split_from)


def track_objects(objects: Sequence[list], time=None, min_overlap: float = 0.3, max_gap_days: float = 1.0) -> Tracks:
    """Assign a track to every object. ``objects`` as in :class:`edjo.EDJOResults` (each needs a ``"footprint"``,
    which :func:`edjo.find_edjos` stores). See the module docstring."""
    from scipy.optimize import linear_sum_assignment

    from .selection import time_steps_days

    if not 0 < min_overlap <= 1:
        raise ValueError("min_overlap must be in (0, 1]")
    for objs in objects:
        for o in objs:
            if "footprint" not in o:
                raise ValueError("objects have no footprints: tracking needs results from edjo.find_edjos")
    step = time_steps_days(time, len(objects))
    tr = Tracks(ids=[np.full(len(o), -1, dtype=int) for o in objects])

    def new_track(split=-1):
        tr.split_from.append(split)
        tr.merged_into.append(-1)
        return tr.n_tracks - 1

    for t, objs in enumerate(objects):
        prev = objects[t - 1] if t > 0 and step[t - 1] <= max_gap_days + 1e-9 else []
        if not objs:
            continue
        if not prev:
            tr.ids[t][:] = [new_track() for _ in objs]
            continue
        ov = overlap_matrix([o["footprint"] for o in prev], [o["footprint"] for o in objs])
        ok = ov >= min_overlap
        rows, cols = linear_sum_assignment(-np.where(ok, ov, 0.0))
        matched_prev, matched_now = set(), set()
        for i, j in zip(rows, cols, strict=True):
            if ok[i, j]:
                tr.ids[t][j] = tr.ids[t - 1][i]
                matched_prev.add(i)
                matched_now.add(j)
        for j in range(len(objs)):
            if j not in matched_now:
                i = int(np.argmax(ov[:, j]))
                tr.ids[t][j] = new_track(split=int(tr.ids[t - 1][i]) if ok[i, j] else -1)
        for i in range(len(prev)):
            if i not in matched_prev:
                j = int(np.argmax(ov[i]))
                if ok[i, j]:
                    tr.merged_into[tr.ids[t - 1][i]] = int(tr.ids[t][j])
    return tr
