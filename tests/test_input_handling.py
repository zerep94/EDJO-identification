"""Missing data, calendars, gaps and global grids (fixed in 3.0.1)."""
import datetime
import warnings

import numpy as np
import pytest

import edjo
from conftest import jet, random_winds
from edjo.selection import time_steps_days


@pytest.mark.parametrize("dtype,fill", [(np.float64, 9.97e36), (np.float32, 9.97e36), (np.float64, -999.0)])
def test_masked_array_is_missing_data(grid2, dtype, fill):
    lat, lon = grid2
    w = random_winds(30, lat, lon, seed=2).astype(dtype)
    m = np.zeros(w.shape, bool)
    m[:, lat >= 59] = True
    got = edjo.find_edjos(np.ma.array(np.where(m, dtype(fill), w), mask=m), lat, lon)
    want = edjo.find_edjos(np.where(m, dtype(np.nan), w), lat, lon)
    assert want.n_objects.sum() > 0
    np.testing.assert_array_equal(got._padded(), want._padded())


@pytest.mark.parametrize("outline", ["isoline", "cell"])
def test_jet_surrounded_by_missing_data(grid2, outline):
    """Every point outside the jet missing: still one object with the same moments, its outline at its last points."""
    lat, lon = grid2
    f = jet(lat, lon, lat_c=45, lon_c=-30, L=20, W=8)
    inside = f >= 8
    full = edjo.find_edjos(f, lat, lon, outline=outline).objects[0][0]
    cut = edjo.find_edjos(np.where(inside, f, np.nan), lat, lon, outline=outline).objects[0][0]
    for k in ("phibar", "alpha", "umass", "zonal_extent_deg"):
        assert cut[k] == full[k]
    step = 2 * 111.2  # the outline moves by less than one grid step at each end
    assert full["length_km"] - 2 * step < cut["length_km"] <= full["length_km"]
    assert full["width_km"] - 2 * step < cut["width_km"] <= full["width_km"]


def test_missing_data_touching_the_flanks(grid2):
    """NaN and strong easterlies next to the jet give the same outline to within the last interpolated step."""
    lat, lon = grid2
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    f = jet(lat, lon, L=40, W=8)
    hole = (np.abs(LAT - 45) > 7) & (np.abs(LON + 30) < 16)
    nan = edjo.find_edjos(np.where(hole, np.nan, f), lat, lon).objects[0][0]
    east = edjo.find_edjos(np.where(hole, -1e3, f), lat, lon).objects[0][0]
    assert nan["length_km"] == pytest.approx(east["length_km"], abs=1)
    assert nan["width_km"] == pytest.approx(east["width_km"], abs=10)


def test_time_steps_in_days():
    cftime = pytest.importorskip("cftime")
    d360, nolp = cftime.Datetime360Day, cftime.DatetimeNoLeap
    assert time_steps_days([d360(2000, 2, 29), d360(2000, 2, 30), d360(2000, 12, 1)], 3).tolist() == [1, 271]
    assert time_steps_days([nolp(2000, 2, 28), nolp(2000, 3, 1)], 2).tolist() == [1]
    assert time_steps_days([datetime.datetime(2000, 2, 28), datetime.datetime(2000, 3, 1)], 2).tolist() == [2]
    assert time_steps_days(np.array(["2000-02-28", "2000-03-01"], "datetime64[D]"), 2).tolist() == [2]
    assert time_steps_days(np.array([0, 1, 200]), 3).tolist() == [1, 199]
    assert time_steps_days(None, 3).tolist() == [1, 1]


def test_tracks_end_between_winters_in_a_360_day_calendar(grid2):
    cftime = pytest.importorskip("cftime")
    lat, lon = grid2
    time = [cftime.Datetime360Day(2000 + y + (m < 12), m, d) for y in range(2) for m in (12, 1, 2) for d in range(1, 31)]
    r = edjo.find_edjos(np.repeat(jet(lat, lon)[None], len(time), 0), lat, lon, time=np.array(time, dtype=object))
    assert r.track_summary().lifetime_days.tolist() == [90, 90]


def test_filter_warns_about_gaps_and_steps(grid2):
    lat, lon = grid2
    day = np.datetime64("2000-12-01")
    w = np.repeat(jet(lat, lon)[None], 180, 0)
    daily = day + np.arange(180)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        edjo.find_edjos(w, lat, lon, time=daily, lowpass_filter=True)
        edjo.find_edjos(w, lat, lon, lowpass_filter=True)
    winters = np.concatenate([day + np.arange(90), day + 365 + np.arange(90)])
    with pytest.warns(UserWarning, match="1 of 179 time steps"):
        edjo.find_edjos(w, lat, lon, time=winters, lowpass_filter=True)
    with pytest.warns(UserWarning, match="0.25 days"):
        edjo.find_edjos(w, lat, lon, time=day + np.arange(180) * np.timedelta64(6, "h"), lowpass_filter=True)


@pytest.mark.parametrize("lon", [np.arange(0, 360, 2.0), np.arange(-180, 180, 2.5)])
def test_full_circle_warns(lon):
    lat = np.arange(75, 14, -2.0)
    f = jet(lat, (lon + 180) % 360 - 180, lon_c=0)
    with pytest.warns(UserWarning, match="whole latitude circle"):
        assert len(edjo.find_edjos(f, lat, lon).objects[0]) == 1
    with pytest.warns(UserWarning, match="whole latitude circle"):
        edjo.object_geometry(f, lat, lon)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        edjo.find_edjos(f[:, 20:60], lat, lon[20:60])
