"""Readers for xarray / iris / netCDF inputs."""
from __future__ import annotations

import numpy as np

_LAT = ("lat", "latitude")
_LON = ("lon", "longitude")
_TIME = ("time", "valid_time", "t")
_LEV = ("plev", "level", "pressure_level", "air_pressure", "pressure", "lev", "isobaricInhPa")
# Coordinates of rotated-pole or projected grids: not geographic, so areas and distances would be silently wrong.
_NOT_GEOGRAPHIC = ("rlat", "rlon", "x", "y", "grid_latitude", "grid_longitude", "projection_x_coordinate",
                   "projection_y_coordinate")


def _pick(names, candidates, what):
    low = {n.lower(): n for n in names}
    for c in candidates:
        if c in low:
            return low[c]
    bad = [n for n in names if n.lower() in _NOT_GEOGRAPHIC]
    if bad:
        raise ValueError(f"Dimensions {bad} look like a rotated-pole or projected grid. EDJO needs a regular "
                         "latitude/longitude grid: regrid first (e.g. 'cdo remapbil,r180x91').")
    raise ValueError(f"Could not find a {what} dimension among {list(names)}; rename it to one of {candidates}.")


def _is_level(name) -> bool:
    return name.lower() in [c.lower() for c in _LEV]


def _scalar_time(coords):
    """Time stamp of a single-day field whose time dimension was squeezed into a scalar coordinate."""
    for name in coords:
        if name.lower() in _TIME and np.ndim(coords[name]) == 0:
            return np.atleast_1d(np.asarray(coords[name]))
    return None


def _match_index(target, source, what, wrap=False):
    """Indices ``i`` such that ``source[i] == target`` (to 1e-6 deg); longitudes compared modulo 360."""
    target, source = np.asarray(target, float), np.asarray(source, float)
    if wrap:
        target, source = (target + 180) % 360 - 180, (source + 180) % 360 - 180
    i = np.abs(target[:, None] - source[None, :]).argmin(axis=1)
    if not np.allclose(source[i], target, atol=1e-6, rtol=0):
        raise ValueError(f"The area grid does not contain every {what} of the wind field.")
    return i


def _align_area(area, lat, lon):
    """Return a ``(lat, lon)`` area array matching the wind grid by coordinate value, whatever the area file's
    dimension names, ordering or longitude convention."""
    area = area.squeeze()
    latn = _pick(area.dims, _LAT, "latitude")
    lonn = _pick(area.dims, _LON, "longitude")
    a = area.transpose(latn, lonn).values
    return a[np.ix_(_match_index(lat, area[latn].values, "latitude"),
                    _match_index(lon, area[lonn].values, "longitude", wrap=True))]


def _from_xarray(da, lat, lon, time, area):
    da = da.squeeze(drop=False)
    for d in list(da.dims):
        if _is_level(d):
            if da.sizes[d] != 1:
                raise ValueError(f"More than one pressure level ({d}); select one, e.g. da.sel({d}=850).")
            da = da.isel({d: 0})
    latn = _pick(da.dims, _LAT, "latitude")
    lonn = _pick(da.dims, _LON, "longitude")
    tn = [d for d in da.dims if d not in (latn, lonn)]
    if len(tn) > 1:
        raise ValueError(f"Unexpected extra dimensions {tn}; select or stack them before calling find_edjos.")
    order = tuple(tn) + (latn, lonn)
    da = da.transpose(*order)
    lat = da[latn].values if lat is None else lat
    lon = da[lonn].values if lon is None else lon
    if time is None:
        time = da[tn[0]].values if tn else _scalar_time(da.coords)
    if area is not None and hasattr(area, "dims"):
        area = _align_area(area, lat, lon)
    return np.asarray(da.values, dtype=np.float32 if da.dtype == np.float32 else np.float64), lat, lon, time, area


def _from_iris(cube, lat, lon, time, area):
    import iris.util

    cube = iris.util.squeeze(cube)
    lat = cube.coord("latitude").points if lat is None else lat
    lon = cube.coord("longitude").points if lon is None else lon
    dims = [cube.coord_dims("latitude")[0], cube.coord_dims("longitude")[0]]
    others = [i for i in range(cube.ndim) if i not in dims]
    dtype = np.float32 if cube.dtype == np.float32 else np.float64
    data = np.ma.filled(np.ma.asarray(cube.data).astype(dtype, copy=False), np.nan).transpose(*others, *dims)
    if time is None:
        tc = cube.coord(dimensions=others[0]) if others else next(iter(cube.coords("time")), None)
        if tc is not None:
            time = np.atleast_1d(tc.units.num2date(tc.points) if hasattr(tc.units, "num2date") else tc.points)
    if area is not None and type(area).__module__.startswith("iris"):
        area = iris.util.squeeze(area)
        a = np.asarray(area.data)
        if area.coord_dims("latitude")[0] > area.coord_dims("longitude")[0]:
            a = a.T
        area = a[np.ix_(_match_index(lat, area.coord("latitude").points, "latitude"),
                        _match_index(lon, area.coord("longitude").points, "longitude", wrap=True))]
    return data, lat, lon, time, area


def open_wind(path, var=None, level=None, lat_bounds=None, lon_bounds=None):
    """Open a netCDF/GRIB file with xarray and return a ``(time, lat, lon)`` DataArray ready for
    :func:`edjo.find_edjos`. ``lon_bounds`` are given as (west, east) in -180..180 and work for either file
    convention; domains crossing the 180-degree meridian are not supported."""
    import xarray as xr

    ds = xr.open_dataset(path)
    if var is None:
        def gridded(v):  # a field on the lat/lon grid; skips e.g. CDO's time_bnds(time, bnds)
            dims = {d.lower() for d in ds[v].dims}
            return bool(dims & set(_LAT) and dims & set(_LON))

        cands = [v for v in ds.data_vars if gridded(v)]
        if len(cands) != 1:
            raise ValueError(f"Several data variables in {path}: {cands}; pass var=...")
        var = cands[0]
    da = ds[var]
    levs = [d for d in da.dims if _is_level(d)]
    if levs:
        if level is not None:
            da = da.sel({levs[0]: level})
        elif da.sizes[levs[0]] == 1:
            da = da.isel({levs[0]: 0})
        else:
            raise ValueError(f"{var} has {da.sizes[levs[0]]} levels on '{levs[0]}'; pass level=850 (in the file's units).")
    latn = _pick(da.dims, _LAT, "latitude")
    lonn = _pick(da.dims, _LON, "longitude")
    if lat_bounds is not None:
        lo, hi = sorted(lat_bounds)
        v = da[latn].values
        da = da.isel({latn: np.flatnonzero((v >= lo) & (v <= hi))})
    if lon_bounds is not None:
        west, east = lon_bounds
        if west > east:
            raise ValueError(f"lon_bounds=({west}, {east}): west must be less than east, in -180..180. Domains "
                             "crossing the 180-degree meridian are not supported.")
        v = (da[lonn].values + 180) % 360 - 180
        sel = np.flatnonzero((v >= west) & (v <= east))
        da = da.isel({lonn: sel[np.argsort(v[sel], kind="stable")]})  # ascending -180..180, whatever the file used
    if da.sizes[latn] == 0 or da.sizes[lonn] == 0:
        raise ValueError("No grid points inside lat_bounds/lon_bounds.")
    return da
