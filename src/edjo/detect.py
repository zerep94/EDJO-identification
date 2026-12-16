"""Per-day identification of eddy-driven jet objects (EDJOs) and their moment diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from skimage.measure import find_contours

from .constants import EARTH_RADIUS_M as R
from .grid import default_min_length_km, geodesic_km
from .params import EDJOParams
from .tracking import footprint

_S8 = np.ones((3, 3), dtype=bool)  # 8-connectivity: diagonal neighbours count, as in the paper


@dataclass
class GridContext:
    """Per-grid quantities shared by every day (lat descending, lon ascending)."""

    lat: np.ndarray
    lon: np.ndarray
    area: np.ndarray
    params: EDJOParams

    def __post_init__(self):
        p = self.params
        self.min_length = default_min_length_km(self.lat, self.lon) if p.min_length_km == "auto" else float(p.min_length_km)
        nlat, nlon = len(self.lat), len(self.lon)
        # coordinate arrays extended by one cell each side, for exact index->coordinate interpolation
        self._lat_ext = np.concatenate([[2 * self.lat[0] - self.lat[1]], self.lat, [2 * self.lat[-1] - self.lat[-2]]])
        self._lon_ext = np.concatenate([[2 * self.lon[0] - self.lon[1]], self.lon, [2 * self.lon[-1] - self.lon[-2]]])
        self._idx_lat = np.arange(-1, nlat + 1, dtype=float)
        self._idx_lon = np.arange(-1, nlon + 1, dtype=float)


# --------------------------------------------------------------------------------------------------------------
# moments (paper Sect. 2.3)
# --------------------------------------------------------------------------------------------------------------
def _tilt_deg(a, b, c):
    """Angle in degrees, in [-90, 90), between the major axis and a latitude circle; positive = SW-NE.

    Same expression as the published code, with ``a`` = lat-lat, ``b`` = lat-lon, ``c`` = lon-lon second
    moments. The original's special branch for ``a == c`` returned radians; the general expression already
    covers that case except for a perfectly isotropic object, whose tilt is undefined (NaN).
    """
    if a == c and b == 0:
        return float("nan")
    return float(np.degrees(0.5 * np.arctan2(-2 * b, a - c)) % 180 - 90)


def _moments(rows, cols, F, ctx: GridContext) -> dict:
    """Wind- and area-weighted moment diagnostics of one object."""
    a_cell = ctx.area[rows, cols]
    w = F[rows, cols].astype(np.float64) * a_cell
    mass = w.sum()
    area = a_cell.sum()
    lat = ctx.lat[rows]
    lon = ctx.lon[cols]
    phibar = (w * lat).sum() / mass
    lambdabar = (w * lon).sum() / mass
    # (lon, lat) degrees as on a lat/lon map, scaled to metres along a meridian; one degree of longitude counts as
    # far as one of latitude, so a jet long in longitude stays long at any latitude (see EDJOParams)
    y = R * np.radians(lat - phibar)
    x = R * np.radians(lon - lambdabar)
    m_yy = (w * y * y).sum()
    m_xx = (w * x * x).sum()
    m_xy = (w * y * x).sum()
    half_tr, half_diff = 0.5 * (m_yy + m_xx), 0.5 * (m_yy - m_xx)
    disc = np.hypot(half_diff, m_xy)
    lmax, lmin = half_tr + disc, max(half_tr - disc, 0.0)
    return dict(
        phibar=float(phibar),
        lambdabar=float(lambdabar),
        alpha=_tilt_deg(m_yy, m_xy, m_xx),
        umean=float(mass / area),
        umass=float(mass),
        area=float(area),
        major_axis_length=float((3 / 1e3) * np.sqrt(lmax / mass)),
        minor_axis_length=float((3 / 1e3) * np.sqrt(lmin / mass)),
    )


# --------------------------------------------------------------------------------------------------------------
# length of an object (paper Sect. 2.2, step 3)
# --------------------------------------------------------------------------------------------------------------
def _length(mask_crop, r0, c0, mom, ctx: GridContext, geom=None) -> float:
    """Length along the moment-based major axis (the tilt) through the wind-weighted centre of mass, as described in
    the paper, with the object outline at the cell edges and true grid coordinates. If ``geom`` is a dict it is
    filled with the centroid, the outline polygons and the two end points (``ends``), all as (lat, lon)."""
    if geom is not None:
        geom["centroid"] = (mom["phibar"], mom["lambdabar"])
    if np.isnan(mom["alpha"]):
        return 0.0
    polys = []
    for cnt in find_contours(ndimage.binary_fill_holes(np.pad(mask_crop, 1)), level=0.5):
        if len(cnt) < 4:
            continue
        lat = np.interp(cnt[:, 0] - 1 + r0, ctx._idx_lat, ctx._lat_ext)  # padded crop index -> full-grid index
        lon = np.interp(cnt[:, 1] - 1 + c0, ctx._idx_lon, ctx._lon_ext)
        pg = Polygon(np.column_stack([lon, lat]))
        polys.append(pg if pg.is_valid else pg.buffer(0))
    if not polys:
        return 0.0
    poly = unary_union(polys)
    if geom is not None:
        geom["outline"] = [(np.asarray(g.exterior.xy[1]), np.asarray(g.exterior.xy[0])) for g in getattr(poly, "geoms", [poly])]
    alpha = np.radians(mom["alpha"])
    d = np.array([np.cos(alpha), np.sin(alpha)])  # major-axis direction in (lon, lat) degree space
    c = np.array([mom["lambdabar"], mom["phibar"]])
    big = 4.0 * max(np.ptp(ctx.lon), np.ptp(ctx.lat), 1.0)
    inter = poly.intersection(LineString([c - big * d, c + big * d]))
    if inter.is_empty:
        return 0.0
    pts = shapely.get_coordinates(inter)
    t = (pts - c) @ d
    p0, p1 = pts[np.argmin(t)], pts[np.argmax(t)]
    if geom is not None:
        geom["ends"] = (np.array([p0[1], p1[1]]), np.array([p0[0], p1[0]]))
    return geodesic_km(p0[1], p0[0], p1[1], p1[0])


# --------------------------------------------------------------------------------------------------------------
# one day
# --------------------------------------------------------------------------------------------------------------
def detect_day(F: np.ndarray, ctx: GridContext) -> List[dict]:
    """Identify the EDJOs of one 2-D wind field ``F`` (lat descending, lon ascending).

    The published code floods from each wind maximum above U* (strongest first) over all 8-connected points with
    ``U >= U*``, then removes the flooded points. That set is exactly the 8-connected components of ``U >= U*``
    that contain a point with ``U > U*``, so the components are found with one labelling pass per day and
    visited in order of their maximum (verified against the original on 10^4 synthetic days).
    """
    p = ctx.params
    if p.ucrit == "daily_mean":
        pos = F[F > 0]
        if pos.size == 0:
            return []
        ucrit = float(np.mean(pos))
    else:
        ucrit = float(p.ucrit)
    with np.errstate(invalid="ignore"):
        mask = F >= ucrit
    if not mask.any():
        return []
    lab, _ = ndimage.label(mask, structure=_S8)
    lon = ctx.lon
    nlat, nlon = F.shape
    # Cheap checks on the bounding boxes first (most small features fail the zonal test), then the maximum only of
    # the survivors: avoids ndimage.maximum, which sorts the whole field. Python's sort is stable, so the visiting
    # order equals a stable argsort of -max over all components.
    cands = []
    for j, sl in enumerate(ndimage.find_objects(lab)):
        zonal = float(lon[sl[1].stop - 1] - lon[sl[1].start])
        if not _zonal_ok(zonal, p):
            continue
        m = lab[sl] == (j + 1)
        vmax = float(F[sl][m].max())
        if not vmax > ucrit:  # no seed point strictly above the threshold
            continue
        cands.append((vmax, sl, m, zonal))
    cands.sort(key=lambda c: -c[0])
    out: List[dict] = []
    for _, sl, m, zonal in cands:
        r0, c0 = sl[0].start, sl[1].start
        rr, cc = np.nonzero(m)
        rows, cols = rr + r0, cc + c0
        mom = _moments(rows, cols, F, ctx)
        length = _length(m, r0, c0, mom, ctx)
        if not _length_ok(length, ctx):
            continue
        k = int(np.argmax(F[rows, cols]))
        mom.update(
            length_km=float(length),
            zonal_extent_deg=zonal,
            umax=float(F[rows[k], cols[k]]),
            seed_lat=float(ctx.lat[rows[k]]),
            seed_lon=float(ctx.lon[cols[k]]),
            ucrit=ucrit,
            touches_boundary=bool(r0 == 0 or c0 == 0 or sl[0].stop == nlat or sl[1].stop == nlon),
            footprint=footprint(r0, c0, m),  # grid cells of the object, for tracking
        )
        out.append(mom)
    return out


def _zonal_ok(zonal, p) -> bool:
    """L_lambda >= L*_lambda (paper) or > (published code). The extent is a difference of grid longitudes, so allow
    for round-off: e.g. on a 0.1-degree grid 20 degrees can come out as 19.999999999999996."""
    if p.inclusive_thresholds:
        return zonal >= p.min_zonal_extent_deg - 1e-9
    return zonal > p.min_zonal_extent_deg


def _axis_ends(mom) -> dict:
    """End points (lat, lon) of the major and minor axes, centred on the centre of mass and as long as the reported
    axis lengths. The moments measure distance as R * angle, so the conversion back to degrees undoes exactly that."""
    a = np.radians(mom["alpha"]) if np.isfinite(mom["alpha"]) else 0.0
    km_per_deg = R * np.pi / 180 / 1e3
    out = {}
    for name, (dx, dy), km in (("major", (np.cos(a), np.sin(a)), mom["major_axis_length"]),
                               ("minor", (-np.sin(a), np.cos(a)), mom["minor_axis_length"])):
        h = 0.5 * km / km_per_deg
        dlon, dlat = h * dx, h * dy
        out[name] = (np.array([mom["phibar"] - dlat, mom["phibar"] + dlat]),
                     np.array([mom["lambdabar"] - dlon, mom["lambdabar"] + dlon]))
        out[f"{name}_km"] = km
    return out


def _length_ok(length, ctx) -> bool:
    return length >= ctx.min_length if ctx.params.inclusive_thresholds else length > ctx.min_length


def describe_day(F: np.ndarray, ctx: GridContext) -> List[dict]:
    """Every candidate object of one day (a component of ``U >= U*`` with a point above ``U*``), accepted or not,
    with its geometry. For plotting; :func:`detect_day` is the algorithm itself.

    Each dict holds ``mask`` (full-grid bool), the moment diagnostics, ``zonal_extent_deg``, ``axes`` (major/minor
    axis end points as (lat, lon) and lengths in km), ``length_km``, ``geometry`` (centroid, outline and length end
    points, see :func:`_length`) and ``accepted`` under the parameters.
    """
    p = ctx.params
    ucrit = float(np.mean(F[F > 0])) if p.ucrit == "daily_mean" else float(p.ucrit)
    with np.errstate(invalid="ignore"):
        mask = F >= ucrit
    lab, _ = ndimage.label(mask, structure=_S8)
    out = []
    for j, sl in enumerate(ndimage.find_objects(lab)):
        m = lab[sl] == (j + 1)
        vmax = float(F[sl][m].max())
        if not vmax > ucrit:
            continue
        r0, c0 = sl[0].start, sl[1].start
        rr, cc = np.nonzero(m)
        rows, cols = rr + r0, cc + c0
        mom = _moments(rows, cols, F, ctx)
        zonal = float(ctx.lon[sl[1].stop - 1] - ctx.lon[c0])
        full = np.zeros(F.shape, bool)
        full[rows, cols] = True
        obj = dict(mom, mask=full, vmax=vmax, ucrit=ucrit, zonal_extent_deg=zonal, zonal_ok=_zonal_ok(zonal, p),
                   axes=_axis_ends(mom))
        g = {}
        length = _length(m, r0, c0, mom, ctx, geom=g)
        obj.update(length_km=float(length), geometry=g, accepted=bool(_zonal_ok(zonal, p) and _length_ok(length, ctx)))
        out.append(obj)
    out.sort(key=lambda o: -o["vmax"])
    return out
