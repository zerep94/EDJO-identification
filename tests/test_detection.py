import numpy as np
import pytest

import edjo
from conftest import jet, make_grid, random_winds


def test_single_zonal_jet(grid2):
    lat, lon = grid2
    r = edjo.find_edjos(jet(lat, lon, lat_c=45, tilt_deg=0), lat, lon)
    assert r.n_objects.tolist() == [1]
    row = r.largest.iloc[0]
    assert abs(row.phibar - 45) < 0.5
    assert abs(row.alpha) < 1
    assert row.umean > 8


def test_no_jet_and_weak_wind(grid2):
    lat, lon = grid2
    weak = np.full((2, len(lat), len(lon)), 7.9)
    r = edjo.find_edjos(weak, lat, lon)
    assert r.n_objects.tolist() == [0, 0]
    assert np.isnan(r.largest.phibar).all()  # NaN, not 0, on empty days


def test_tilt_sign_sw_ne_positive(grid2):
    lat, lon = grid2
    assert edjo.find_edjos(jet(lat, lon, tilt_deg=20), lat, lon).largest.alpha[0] > 5
    assert edjo.find_edjos(jet(lat, lon, tilt_deg=-20), lat, lon).largest.alpha[0] < -5


def test_split_jet_two_objects_largest_by_mass(grid2):
    lat, lon = grid2
    f = jet(lat, lon, lat_c=35, amp=25, W=5) + jet(lat, lon, lat_c=62, amp=14, L=45, W=4, background=0)
    r = edjo.find_edjos(f, lat, lon)
    assert r.n_objects[0] == 2
    assert abs(r.largest.phibar[0] - 35) < 2
    assert len(r.all) == 2


def test_short_object_rejected_by_length(grid2):
    lat, lon = grid2
    r = edjo.find_edjos(jet(lat, lon, L=6, W=6), lat, lon)
    assert r.n_objects[0] == 0


def test_input_ordering_and_longitude_convention_invariant(grid2):
    lat, lon = grid2
    w = random_winds(60, lat, lon, seed=1)
    a = edjo.find_edjos(w, lat, lon).all
    b = edjo.find_edjos(w[:, ::-1, :], lat[::-1], lon + 360).all
    pd = pytest.importorskip("pandas")
    pd.testing.assert_frame_equal(a, b)


def test_domain_crossing_greenwich(grid2):
    lat, lon = grid2
    w = random_winds(80, lat, lon, seed=2)
    a = edjo.find_edjos(w, lat, lon).n_objects
    b = edjo.find_edjos(w, lat, lon + 30).n_objects  # 30W-30E
    np.testing.assert_array_equal(a, b)


def test_daily_mean_threshold_is_per_day(grid2):
    lat, lon = grid2
    w = np.stack([jet(lat, lon, amp=15), jet(lat, lon, amp=30) + 5])
    r = edjo.find_edjos(w, lat, lon, ucrit="daily_mean", min_length_km=0, min_zonal_extent_deg=0)
    u = r.largest.ucrit.to_numpy()
    expected = [np.mean(d[d > 0]) for d in w]
    np.testing.assert_allclose(u, expected)
    assert u[0] != u[1]


def test_zonal_threshold_inclusive_by_default():
    lat, lon = make_grid(2.0)
    f = np.full((len(lat), len(lon)), -1.0)
    f[14:17, 5:16] = 15.0  # 11 columns -> exactly 20 degrees
    paper = edjo.find_edjos(f, lat, lon, min_length_km=0).n_objects[0]
    strict = edjo.find_edjos(f, lat, lon, min_length_km=0, inclusive_thresholds=False).n_objects[0]
    published = edjo.find_edjos(f, lat, lon, params=edjo.EDJOParams.published(min_length_km=0)).n_objects[0]
    assert (paper, strict, published) == (1, 0, 0)


@pytest.mark.parametrize("method", ["geodesic", "legacy"])
def test_length_threshold_inclusive_by_default(method):
    """An object exactly L* long is kept with the default (>=) and rejected with the published strict test."""
    lat, lon = make_grid(2.0)
    f = jet(lat, lon, L=8, W=5)
    kw = dict(length_method=method, min_zonal_extent_deg=0)
    L = edjo.find_edjos(f, lat, lon, min_length_km=0, **kw).objects[0][0]["length_km"]
    keep = edjo.find_edjos(f, lat, lon, min_length_km=L, **kw).n_objects[0]
    drop = edjo.find_edjos(f, lat, lon, min_length_km=L, inclusive_thresholds=False, **kw).n_objects[0]
    assert (keep, drop) == (1, 0)


def test_zonal_inclusive_deprecated_alias():
    with pytest.warns(DeprecationWarning):
        p = edjo.EDJOParams(zonal_inclusive=False)
    assert p.inclusive_thresholds is False and p.zonal_inclusive is None


def test_defaults_and_published_preset():
    d, p = edjo.EDJOParams(), edjo.EDJOParams.published()
    assert (d.inclusive_thresholds, d.length_method, d.physical_metric) == (True, "geodesic", False)
    assert (p.inclusive_thresholds, p.length_method, p.physical_metric) == (False, "legacy", False)
    assert edjo.EDJOParams.published(ucrit=10).ucrit == 10


@pytest.mark.parametrize("lat_c", [45, 65])
def test_physical_metric_recovers_true_tilt(lat_c):
    lat, lon = make_grid(0.25)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    c, t = np.cos(np.radians(lat_c)), np.radians(20)
    x, y = (LON + 30) * c, LAT - lat_c
    u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    f = 20 * np.exp(-((u / 14) ** 2) - (v / 3.5) ** 2) - 1
    kw = dict(min_length_km=0, min_zonal_extent_deg=0)
    phys = edjo.find_edjos(f, lat, lon, physical_metric=True, **kw).largest.alpha[0]
    ang = edjo.find_edjos(f, lat, lon, physical_metric=False, **kw).largest.alpha[0]
    assert edjo.find_edjos(f, lat, lon, **kw).largest.alpha[0] == ang  # off by default
    assert abs(phys - 20) < 1
    assert abs(ang - np.degrees(np.arctan(np.tan(t) * c))) < 1


def test_geodesic_length_hemisphere_symmetric(grid2):
    lat, lon = grid2
    w = random_winds(80, lat, lon, seed=3)
    a = edjo.find_edjos(w, lat, lon, length_method="geodesic")
    b = edjo.find_edjos(w[:, ::-1, :], -lat[::-1], lon, length_method="geodesic")
    np.testing.assert_array_equal(a.n_objects, b.n_objects)
    np.testing.assert_allclose(a.all.length_km, b.all.length_km, rtol=1e-9)


def test_geodesic_length_of_a_bar():
    lat, lon = make_grid(1.0)
    f = np.full((len(lat), len(lon)), -1.0)
    i = np.argmin(abs(lat - 45))
    f[i - 1 : i + 2, 10:51] = 15.0  # 41 columns: cell edges span 41 degrees of longitude
    r = edjo.find_edjos(f, lat, lon, length_method="geodesic", min_length_km=0)
    expected = edjo.grid.geodesic_km(45, -50.5, 45, -9.5)
    assert abs(r.all.length_km[0] / expected - 1) < 0.005


def test_boundary_flag(grid2):
    lat, lon = grid2
    assert edjo.find_edjos(jet(lat, lon, lon_c=-30), lat, lon).largest.touches_boundary[0] == 0
    assert edjo.find_edjos(jet(lat, lon, lon_c=-5, L=40), lat, lon).largest.touches_boundary[0] == 1


def test_nan_handled(grid2):
    lat, lon = grid2
    f = jet(lat, lon)
    f[:3, :3] = np.nan
    r = edjo.find_edjos(f, lat, lon)
    assert r.n_objects[0] == 1 and np.isfinite(r.largest.phibar[0])


def test_default_min_length_auto():
    lat, lon = make_grid(2.0)
    assert abs(edjo.default_min_length_km(lat, lon) - 1661) < 1


def test_invalid_params():
    with pytest.raises(ValueError):
        edjo.EDJOParams(length_method="nope")
    lat, lon = make_grid(2.0)
    with pytest.raises(ValueError):
        edjo.find_edjos(jet(lat, lon), lat, lon, ucrit=-1)
    with pytest.raises(ValueError):
        edjo.find_edjos(np.zeros((3, 4, 5)), lat, lon)
