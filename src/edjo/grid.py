"""Grid helpers: cell areas, coordinate canonicalisation and automatic length threshold."""
from __future__ import annotations

import numpy as np
from geographiclib.geodesic import Geodesic

from .constants import EARTH_RADIUS_M


def geodesic_km(lat0, lon0, lat1, lon1) -> float:
    """WGS-84 geodesic distance in km (same ellipsoid/algorithm as ``geopy.distance.geodesic``)."""
    return Geodesic.WGS84.Inverse(float(lat0), float(lon0), float(lat1), float(lon1))["s12"] / 1000.0


def _edges(c: np.ndarray) -> np.ndarray:
    """Cell edges half-way between coordinate values, extrapolated half a step at each end."""
    c = np.asarray(c, dtype=float)
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def grid_cell_area(lat, lon) -> np.ndarray:
    """Area (m^2) of each cell of a regular lat/lon grid, shape ``(nlat, nlon)``.

    Cell edges are placed half-way between grid points (extrapolated at the domain edge) and the exact
    spherical area ``R^2 * dlon * |sin(lat_n) - sin(lat_s)|`` is used. Pass your own ``area`` array to
    :func:`edjo.find_edjos` to reproduce results obtained with an external grid-area file (e.g. ``cdo gridarea``).
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    sl = np.sin(np.radians(np.clip(_edges(lat), -90, 90)))
    dlat_term = np.abs(np.diff(sl))
    dlon = np.abs(np.radians(np.diff(_edges(lon))))
    return EARTH_RADIUS_M**2 * dlat_term[:, None] * dlon[None, :]


def default_min_length_km(lat, lon) -> float:
    """Length threshold motivated in the paper: geodesic length of a zonal jet spanning the whole domain at its
    most poleward latitude. Computed between grid points, so it depends on the grid: 1661 km if the domain has points
    at 75N, 60W and 0, 1769 km if its northernmost points are at 74N."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    phi = float(lat[np.argmax(np.abs(lat))])
    return geodesic_km(phi, lon.min(), phi, lon.max())


def is_full_circle(lon) -> bool:
    """Whether ascending longitudes (degrees) go all the way round, so that the first and last are neighbours."""
    lon = np.asarray(lon, dtype=float)
    if len(lon) < 3:
        return False
    return bool(lon[-1] - lon[0] + 1.5 * np.median(np.diff(lon)) >= 360.0)


def canonicalise(lat, lon, *arrays_with_latlon_last_two_axes):
    """Return ``lat`` (descending), ``lon`` (ascending, in [-180, 180)) and the input arrays re-ordered to match.

    The published implementation assumed ERA5 ordering (latitude descending, longitude ascending in [-180, 0]).
    Everything inside the package works in that canonical layout; other orderings/conventions are re-ordered here.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lon_n = (lon + 180.0) % 360.0 - 180.0
    lat_order = np.argsort(-lat, kind="stable")
    lon_order = np.argsort(lon_n, kind="stable")
    lat_c, lon_c = lat[lat_order], lon_n[lon_order]
    if len(lon_c) > 2 and np.any(np.diff(lon_c) > 4 * np.median(np.diff(lon_c))):
        raise ValueError(
            "Longitude range appears to cross the +/-180 degree meridian or has gaps; "
            "this is not supported. Select a domain that does not wrap."
        )
    identity = np.array_equal(lat_order, np.arange(len(lat))) and np.array_equal(lon_order, np.arange(len(lon)))
    out = []
    for a in arrays_with_latlon_last_two_axes:
        a = np.asarray(a)
        if not identity:  # one copy (instead of one per axis), and none at all for data already in canonical order
            a = a[..., lat_order[:, None], lon_order[None, :]]
        out.append(a)
    return (lat_c, lon_c, *out)
