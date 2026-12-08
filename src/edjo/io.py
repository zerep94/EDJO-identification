"""Readers for xarray / iris / netCDF inputs."""
from __future__ import annotations

import numpy as np

_LAT = ("lat", "latitude", "y", "nav_lat", "rlat")
_LON = ("lon", "longitude", "x", "nav_lon", "rlon")
_TIME = ("time", "valid_time", "t")
_LEV = ("plev", "level", "pressure_level", "air_pressure", "pressure", "lev", "isobaricInhPa")


def _pick(names, candidates, what):
    low = {n.lower(): n for n in names}
    for c in candidates:
        if c in low:
            return low[c]
    raise ValueError(f"Could not find a {what} dimension among {list(names)}; rename it to one of {candidates}.")


def _from_xarray(da, lat, lon, time, area):
    da = da.squeeze(drop=False)
    for d in list(da.dims):
        if d.lower() in [c.lower() for c in _LEV]:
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
    if time is None and tn:
        time = da[tn[0]].values
    if area is not None and hasattr(area, "dims"):
        area = area.squeeze().transpose(latn, lonn).values
    return np.asarray(da.values, dtype=np.float32 if da.dtype == np.float32 else np.float64), lat, lon, time, area


def _from_iris(cube, lat, lon, time, area):
    import iris.util

    cube = iris.util.squeeze(cube)
    lat = cube.coord("latitude").points if lat is None else lat
    lon = cube.coord("longitude").points if lon is None else lon
    dims = [cube.coord_dims("latitude")[0], cube.coord_dims("longitude")[0]]
    others = [i for i in range(cube.ndim) if i not in dims]
    data = np.ma.filled(np.ma.asarray(cube.data).astype(float), np.nan).transpose(*others, *dims)
    if time is None and others:
        tc = cube.coord(dimensions=others[0])
        time = tc.units.num2date(tc.points) if hasattr(tc.units, "num2date") else tc.points
    if area is not None and type(area).__module__.startswith("iris"):
        area = iris.util.squeeze(area)
        a = np.asarray(area.data)
        if area.coord_dims("latitude")[0] > area.coord_dims("longitude")[0]:
            a = a.T
        area = a
    return data, lat, lon, time, area


def open_wind(path, var=None, level=None, lat_bounds=None, lon_bounds=None):
    """Open a netCDF/GRIB file with xarray and return a ``(time, lat, lon)`` DataArray ready for
    :func:`edjo.find_edjos`. ``lon_bounds`` are given in -180..180 and work for either file convention."""
    import xarray as xr

    ds = xr.open_dataset(path)
    if var is None:
        cands = [v for v in ds.data_vars if ds[v].ndim >= 2]
        if len(cands) != 1:
            raise ValueError(f"Several data variables in {path}: {cands}; pass var=...")
        var = cands[0]
    da = ds[var]
    levs = [d for d in da.dims if d.lower() in [c.lower() for c in _LEV]]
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
        lo, hi = sorted(lon_bounds)
        v = (da[lonn].values + 180) % 360 - 180
        da = da.isel({lonn: np.flatnonzero((v >= lo) & (v <= hi))})
    if da.sizes[latn] == 0 or da.sizes[lonn] == 0:
        raise ValueError("No grid points inside lat_bounds/lon_bounds.")
    return da
