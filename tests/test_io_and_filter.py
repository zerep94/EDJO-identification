import numpy as np
import pytest

import edjo
from conftest import random_winds


def test_lanczos_weights_match_reference_and_lowpass_is_rolling_sum():
    w = edjo.lanczos_weights(61, 1 / 10)
    assert len(w) == 61 and abs(w.sum() - 0.99928) < 1e-5
    x = np.random.default_rng(0).normal(size=(150, 2, 3))
    ref = np.stack([np.tensordot(w, x[i : i + 61], axes=(0, 0)) for i in range(150 - 60)])
    np.testing.assert_allclose(edjo.lowpass(x), ref, atol=1e-12)


def test_filter_trims_time(grid2):
    lat, lon = grid2
    w = random_winds(100, lat, lon)
    t = np.arange("2000-01-01", "2000-04-10", dtype="datetime64[D]")
    r = edjo.find_edjos(w, lat, lon, time=t, lowpass_filter=True)
    assert len(r) == 40 and r.time[0] == t[30] and r.time[-1] == t[69]


def test_xarray_roundtrip_and_outputs(tmp_path, grid2):
    xr = pytest.importorskip("xarray")
    lat, lon = grid2
    w = random_winds(30, lat, lon, seed=4)
    t = np.arange("2001-01-01", "2001-01-31", dtype="datetime64[D]")
    da = xr.DataArray(w[:, None], dims=("time", "plev", "lat", "lon"),
                      coords={"time": t, "plev": [85000.0], "lat": lat, "lon": lon + 360}, name="ua")
    r_np = edjo.find_edjos(w, lat, lon, time=t)
    r_xr = edjo.find_edjos(da)
    np.testing.assert_array_equal(r_np.n_objects, r_xr.n_objects)

    ds = r_xr.to_xarray()
    assert ds.sizes["time"] == 30 and "largest_phibar" in ds
    path = tmp_path / "out.nc"
    r_xr.to_netcdf(path)
    back = xr.open_dataset(path)
    np.testing.assert_allclose(back.largest_phibar.values, r_xr.largest.phibar.values, equal_nan=True)

    r_xr.to_legacy_npz(str(tmp_path / "leg"))
    lm = np.load(tmp_path / "leg_lm.npz", allow_pickle=True)
    assert set(["phibar", "alpha", "umass", "labels"]) <= set(lm.files)
    assert (lm["phibar"][lm["labels"] == 0] == 0).all()


def test_open_wind_and_cli(tmp_path):
    xr = pytest.importorskip("xarray")
    lat = np.arange(89, -89.1, -2.0)
    lon = np.arange(0, 360, 2.0)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    w = np.stack([20 * np.exp(-(((LON - 330) / 30) ** 2) - ((LAT - 45) / 6) ** 2) - 1 for _ in range(5)])
    ds = xr.Dataset({"u": (("time", "level", "latitude", "longitude"), w[:, None])},
                    coords={"time": np.arange("2002-01-01", "2002-01-06", dtype="datetime64[D]"),
                            "level": [850], "latitude": lat, "longitude": lon})
    src = tmp_path / "u.nc"
    ds.to_netcdf(src)

    da = edjo.open_wind(src, lat_bounds=(15, 75), lon_bounds=(-60, 0))
    assert da.sizes["latitude"] == 31 and da.sizes["longitude"] == 31
    assert edjo.find_edjos(da).n_objects.tolist() == [1] * 5

    from edjo.cli import main

    out = tmp_path / "res.nc"
    assert main([str(src), "-o", str(out)]) == 0
    assert xr.open_dataset(out).n_objects.values.tolist() == [1] * 5
    assert main([str(src), "-o", str(tmp_path / "res.csv"), "--length-method", "geodesic"]) == 0


def test_parallel_matches_serial(grid2):
    lat, lon = grid2
    w = random_winds(120, lat, lon, seed=5)
    a = edjo.find_edjos(w, lat, lon).all
    b = edjo.find_edjos(w, lat, lon, n_jobs=2).all
    assert a.equals(b)


def test_area_correct_for_0_360_file(tmp_path):
    """A 0..360 file cut to 60W-0 gives non-monotonic longitudes [0, 300, ..., 358]. The computed cell areas (and
    hence umass, umean, lambdabar) must match those from the same field stored in -180..180."""
    xr = pytest.importorskip("xarray")
    lat = np.arange(89, -89.1, -2.0)
    lon = np.arange(0, 360, 2.0)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    w = (20 * np.exp(-(((LON - 320) / 40) ** 2) - ((LAT - 45) / 6) ** 2) - 1)[None]  # reaches both domain edges
    coords = {"time": [np.datetime64("2002-01-01")], "latitude": lat}
    dims = ("time", "latitude", "longitude")
    xr.Dataset({"u": (dims, w)}, coords={**coords, "longitude": lon}).to_netcdf(tmp_path / "u360.nc")
    lon180 = (lon + 180) % 360 - 180
    xr.Dataset({"u": (dims, w)}, coords={**coords, "longitude": lon180}).sortby("longitude").to_netcdf(tmp_path / "u180.nc")

    res = {}
    for name in ("u360", "u180"):
        da = edjo.open_wind(tmp_path / f"{name}.nc", lat_bounds=(15, 75), lon_bounds=(-60, 0))
        res[name] = edjo.find_edjos(da)
    a, b = res["u360"].all, res["u180"].all
    assert len(a) == 1 and a.touches_boundary[0]
    for f in ("umass", "umean", "area", "phibar", "lambdabar", "alpha", "length_km"):
        assert a[f][0] == pytest.approx(b[f][0], rel=1e-12), f
