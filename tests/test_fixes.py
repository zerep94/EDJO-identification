"""Regression tests for bugs fixed after 2.0.0."""
import numpy as np
import pytest
from conftest import jet, make_grid

import edjo

xr = pytest.importorskip("xarray")


def _era5_like(tmp_path, ntime=3):
    """0..360, latitude-descending file with 'latitude'/'longitude' dims, as ERA5 from the CDS."""
    lat = np.arange(89, -89.1, -2.0)
    lon = np.arange(0, 360, 2.0)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    w = np.stack([20 * np.exp(-(((LON - 330) / 30) ** 2) - ((LAT - 45) / 6) ** 2) - 1 for _ in range(ntime)])
    t = np.arange("2002-01-01", f"2002-01-{1 + ntime:02d}", dtype="datetime64[D]")
    ds = xr.Dataset({"u": (("time", "latitude", "longitude"), w)}, coords={"time": t, "latitude": lat, "longitude": lon})
    path = tmp_path / "u.nc"
    ds.to_netcdf(path)
    return path, lat, lon, t


def test_open_wind_returns_sorted_longitudes(tmp_path):
    path, *_ = _era5_like(tmp_path)
    v = edjo.open_wind(path, lat_bounds=(15, 75), lon_bounds=(-60, 0)).longitude.values
    assert np.all(np.diff((v + 180) % 360 - 180) > 0)


def test_open_wind_ignores_bounds_variables(tmp_path):
    """CDO-processed files carry time_bnds(time, bnds), which is not a second data variable."""
    path, *_ = _era5_like(tmp_path)
    ds = xr.open_dataset(path).load()
    ds["time_bnds"] = (("time", "bnds"), np.zeros((ds.sizes["time"], 2)))
    ds.to_netcdf(tmp_path / "cdo.nc")
    assert edjo.open_wind(tmp_path / "cdo.nc").name == "u"


def test_lon_bounds_west_greater_than_east_rejected(tmp_path):
    path, *_ = _era5_like(tmp_path)
    with pytest.raises(ValueError, match="west must be less than east"):
        edjo.open_wind(path, lon_bounds=(170, -170))


def test_single_day_keeps_its_time(tmp_path):
    path, _, _, t = _era5_like(tmp_path, ntime=1)
    r = edjo.find_edjos(edjo.open_wind(path, lat_bounds=(15, 75), lon_bounds=(-60, 0)))
    assert r.time.tolist() == t.astype("datetime64[ns]").tolist()


def test_area_file_with_other_dim_names_and_order(tmp_path):
    """A cdo-gridarea-style file ('lat'/'lon', ascending latitude, -180..180) must match an ERA5-style wind file."""
    path, lat, lon, _ = _era5_like(tmp_path)
    lat_a, lon_a = lat[::-1], np.sort((lon + 180) % 360 - 180)
    xr.Dataset({"cell_area": (("lat", "lon"), edjo.grid_cell_area(lat_a, lon_a))},
               coords={"lat": lat_a, "lon": lon_a}).to_netcdf(tmp_path / "area.nc")
    u = edjo.open_wind(path, lat_bounds=(15, 75), lon_bounds=(-60, 0))
    area = edjo.open_wind(tmp_path / "area.nc", lat_bounds=(15, 75), lon_bounds=(-60, 0))
    with_file = edjo.find_edjos(u, area=area).all
    computed = edjo.find_edjos(u).all
    for f in ("umass", "area", "phibar", "lambdabar"):
        np.testing.assert_allclose(with_file[f], computed[f], rtol=1e-12)

    from edjo.cli import main

    assert main([str(path), "-o", str(tmp_path / "o.nc"), "--area", str(tmp_path / "area.nc")]) == 0


def test_area_grid_mismatch_rejected(tmp_path):
    path, *_ = _era5_like(tmp_path)
    lat, lon = np.arange(75, 14, -3.0), np.arange(-60, 1, 3.0)
    area = xr.DataArray(edjo.grid_cell_area(lat, lon), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    with pytest.raises(ValueError, match="area grid"):
        edjo.find_edjos(edjo.open_wind(path, lat_bounds=(15, 75), lon_bounds=(-60, 0)), area=area)


def test_cli_rejects_bad_output_before_running(tmp_path):
    from edjo.cli import main

    with pytest.raises(SystemExit) as e:
        main([str(tmp_path / "does_not_exist.nc"), "-o", str(tmp_path / "out.txt")])  # input is never opened
    assert e.value.code == 2


def test_csv_keeps_days_without_objects(tmp_path):
    lat, lon = make_grid(2.0)
    w = np.stack([jet(lat, lon), np.zeros((len(lat), len(lon)))])
    t = np.arange("2003-01-01", "2003-01-03", dtype="datetime64[D]")
    xr.Dataset({"u": (("time", "lat", "lon"), w)}, coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(tmp_path / "u.nc")
    from edjo.cli import main

    assert main([str(tmp_path / "u.nc"), "-o", str(tmp_path / "o.csv")]) == 0
    import pandas as pd

    df = pd.read_csv(tmp_path / "o.csv")
    assert df.object.tolist() == [0, -1] and df.n_objects.tolist() == [1, 0]


def test_n_jobs_convention(monkeypatch):
    from edjo.core import _resolve_n_jobs

    monkeypatch.setattr("os.cpu_count", lambda: 8)
    assert [_resolve_n_jobs(n) for n in (1, 3, -1, -2, -20)] == [1, 3, 8, 7, 1]
    with pytest.raises(ValueError):
        _resolve_n_jobs(0)


def test_rotated_grid_rejected():
    da = xr.DataArray(np.zeros((2, 5, 6)), dims=("time", "rlat", "rlon"))
    with pytest.raises(ValueError, match="rotated-pole"):
        edjo.find_edjos(da)


def test_single_row_grid_rejected():
    with pytest.raises(ValueError, match="at least 2"):
        edjo.find_edjos(np.zeros((3, 1, 5)), [45.0], np.arange(5.0))


def test_largest_and_xarray_consistent_with_objects():
    lat, lon = make_grid(2.0)
    from conftest import random_winds

    r = edjo.find_edjos(random_winds(80, lat, lon, seed=8), lat, lon)
    ds = r.to_xarray()
    for t, objs in enumerate(r.objects):
        if objs:
            k = int(np.argmax([o["umass"] for o in objs]))
            assert ds.largest_phibar.values[t] == objs[k]["phibar"] == r.largest.phibar[t]
            assert ds.phibar.values[t, len(objs) - 1] == objs[-1]["phibar"]
        else:
            assert np.isnan(ds.largest_phibar.values[t]) and np.isnan(r.largest.phibar[t])


def test_object_geometry_consistent_with_find_edjos():
    """The geometry used for plotting comes from the same code as the detection: same objects, same lengths, and
    the end points reproduce the length."""
    from conftest import random_winds

    lat, lon = make_grid(2.0)
    w = random_winds(40, lat, lon, seed=12)
    res = edjo.find_edjos(w, lat, lon)
    for t in range(len(w)):
        g = edjo.object_geometry(w[t], lat, lon)
        acc = [o for o in g["objects"] if o["accepted"]]
        assert len(acc) == res.n_objects[t]
        for o, r in zip(acc, res.objects[t], strict=True):
            assert o["phibar"] == r["phibar"] and o["length_km"] == r["length_km"]
            assert o["width_km"] == r["width_km"]
            (la0, la1), (lo0, lo1) = o["geometry"]["width_ends"]
            assert edjo.grid.geodesic_km(la0, lo0, la1, lo1) == pytest.approx(r["width_km"], rel=1e-12)
            ends = o["geometry"].get("ends")
            if ends is not None:
                (la0, la1), (lo0, lo1) = ends
                assert edjo.grid.geodesic_km(la0, lo0, la1, lo1) == pytest.approx(r["length_km"], rel=1e-12)


def test_cli_default_and_strict(tmp_path):
    from conftest import random_winds

    from edjo.cli import main

    lat, lon = make_grid(2.0)
    w = random_winds(30, lat, lon, seed=4)
    t = np.arange("2003-01-01", "2003-01-31", dtype="datetime64[D]")
    xr.Dataset({"u": (("time", "lat", "lon"), w)}, coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(tmp_path / "u.nc")
    for flags, params in (([], edjo.EDJOParams()), (["--strict-thresholds"], edjo.EDJOParams(inclusive_thresholds=False)),
                          (["--zonal-inclusive"], edjo.EDJOParams())):
        out = tmp_path / f"o{len(flags)}{''.join(flags)}.nc"
        assert main([str(tmp_path / "u.nc"), "-o", str(out), *flags]) == 0
        with xr.open_dataset(out) as got:
            want = edjo.find_edjos(w, lat, lon, params=params)
            np.testing.assert_array_equal(got.n_objects.values, want.n_objects)
            np.testing.assert_array_equal(got.largest_alpha.values, want.largest.alpha.values)
            assert got.attrs["param_inclusive_thresholds"] == str(params.inclusive_thresholds)
