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
# length (paper Sect. 2.2, step 3) and width of an object
# --------------------------------------------------------------------------------------------------------------
def _outline(mask_crop, r0, c0, ctx: GridContext, F=None, ucrit=None):
    """Footprint of an object (holes filled) as a shapely geometry in true (lon, lat); ``None`` if there is none.

    ``params.outline == "cell"``: outline at the cell edges. ``"isoline"``: the ``ucrit`` contour of ``F``, with the
    object's cells (holes filled) held at or above ``ucrit`` and every other cell below it, so the contour bounds
    this object only and lies where the wind crosses ``ucrit`` between an inside and an outside grid point. Beyond
    the domain, and where data are missing (NaN), the field is set far below ``ucrit``, so there the contour closes at
    the last grid point with data."""
    filled = ndimage.binary_fill_holes(np.pad(mask_crop, 1))
    if ctx.params.outline == "cell" or F is None:
        field, level, fc = filled, 0.5, "low"
    else:
        nlat, nlon = F.shape
        h, w = mask_crop.shape
        G = np.full((h + 2, w + 2), ucrit - 1e3)  # crop with a one-cell border; outside the domain: far below U*
        ra, rb = max(r0 - 1, 0), min(r0 + h + 1, nlat)
        ca, cb = max(c0 - 1, 0), min(c0 + w + 1, nlon)
        G[ra - r0 + 1:rb - r0 + 1, ca - c0 + 1:cb - c0 + 1] = F[ra:rb, ca:cb]
        G[np.isnan(G)] = ucrit - 1e3  # missing data, like the outside of the domain; NaN would break the contour
        eps = 1e-6 * max(1.0, abs(ucrit))
        field = np.where(filled, np.maximum(G, ucrit + eps), np.minimum(G, ucrit - eps))
        level, fc = ucrit, "high"  # 'high': diagonal neighbours of the object stay joined, as in the 8-connected fill
    polys = []
    for cnt in find_contours(field, level=level, fully_connected=fc):
        if len(cnt) < 4:
            continue
        lat = np.interp(cnt[:, 0] - 1 + r0, ctx._idx_lat, ctx._lat_ext)  # padded crop index -> full-grid index
        lon = np.interp(cnt[:, 1] - 1 + c0, ctx._idx_lon, ctx._lon_ext)
        pg = Polygon(np.column_stack([lon, lat]))
        pg = pg if pg.is_valid else pg.buffer(0)
        if not pg.is_empty:
            polys.append(pg)
    return unary_union(polys) if polys else None


def _axis_chord(poly, mom, ctx: GridContext, axis: str):
    """Great-circle distance (km) between the two outermost points where the line through the wind-weighted centre
    of mass, along the moment ``"major"`` or ``"minor"`` axis, leaves the footprint ``poly``. Returns ``(km, ends)``
    with ``ends`` = (lats, lons) of the two points, or ``(0.0, None)`` if the tilt is undefined or the line misses."""
    if poly is None or np.isnan(mom["alpha"]):
        return 0.0, None
    alpha = np.radians(mom["alpha"])
    # axis direction in (lon, lat) degree space, where the moments are taken, so the two axes are perpendicular
    d = np.array([np.cos(alpha), np.sin(alpha)] if axis == "major" else [-np.sin(alpha), np.cos(alpha)])
    c = np.array([mom["lambdabar"], mom["phibar"]])
    big = 4.0 * max(np.ptp(ctx.lon), np.ptp(ctx.lat), 1.0)
    inter = poly.intersection(LineString([c - big * d, c + big * d]))
    if inter.is_empty:
        return 0.0, None
    pts = shapely.get_coordinates(inter)
    t = (pts - c) @ d
    p0, p1 = pts[np.argmin(t)], pts[np.argmax(t)]
    return geodesic_km(p0[1], p0[0], p1[1], p1[0]), (np.array([p0[1], p1[1]]), np.array([p0[0], p1[0]]))


def _length(poly, mom, ctx: GridContext, geom=None) -> float:
    """Length along the moment-based major axis (the tilt) through the wind-weighted centre of mass, as described in
    the paper, with the object outline (``poly``, see :func:`_outline`) in true grid coordinates.
    If ``geom`` is a dict it is filled with the centroid, the outline polygons and the two end points (``ends``),
    all as (lat, lon)."""
    length, ends = _axis_chord(poly, mom, ctx, "major")
    if geom is not None:
        geom["centroid"] = (mom["phibar"], mom["lambdabar"])
        if poly is not None:
            geom["outline"] = [(np.asarray(g.exterior.xy[1]), np.asarray(g.exterior.xy[0]))
                               for g in getattr(poly, "geoms", [poly])]
        if ends is not None:
            geom["ends"] = ends
    return length


def _width(poly, mom, ctx: GridContext, geom=None) -> float:
    """Width: the same measurement as :func:`_length`, along the minor axis. NaN where it is undefined. If ``geom``
    is a dict, ``geom["width_ends"]`` is set to the two end points (lat, lon)."""
    width, ends = _axis_chord(poly, mom, ctx, "minor")
    if ends is None:
        return float("nan")
    if geom is not None:
        geom["width_ends"] = ends
    return width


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
        poly = _outline(m, r0, c0, ctx, F, ucrit)
        length = _length(poly, mom, ctx)
        if not _length_ok(length, ctx):
            continue
        k = int(np.argmax(F[rows, cols]))
        mom.update(
            length_km=float(length),
            width_km=float(_width(poly, mom, ctx)),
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
    axis end points as (lat, lon) and lengths in km), ``length_km``, ``width_km``, ``geometry`` (centroid, outline,
    length end points ``ends`` and width end points ``width_ends``, see :func:`_length`, :func:`_width`) and
    ``accepted`` under the parameters.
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
        poly = _outline(m, r0, c0, ctx, F, ucrit)
        length = _length(poly, mom, ctx, geom=g)
        obj["width_km"] = float(_width(poly, mom, ctx, geom=g))  # also sets g["width_ends"]
        obj.update(length_km=float(length), geometry=g, accepted=bool(_zonal_ok(zonal, p) and _length_ok(length, ctx)))
        out.append(obj)
    out.sort(key=lambda o: -o["vmax"])
    return out
