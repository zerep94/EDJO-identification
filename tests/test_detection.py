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
    assert (paper, strict) == (1, 0)


def test_length_threshold_inclusive_by_default():
    """An object exactly L* long is kept with the default (>=) and rejected with the published strict test."""
    lat, lon = make_grid(2.0)
    f = jet(lat, lon, L=8, W=5)
    kw = dict(min_zonal_extent_deg=0)
    L = edjo.find_edjos(f, lat, lon, min_length_km=0, **kw).objects[0][0]["length_km"]
    keep = edjo.find_edjos(f, lat, lon, min_length_km=L, **kw).n_objects[0]
    drop = edjo.find_edjos(f, lat, lon, min_length_km=L, inclusive_thresholds=False, **kw).n_objects[0]
    assert (keep, drop) == (1, 0)


def test_zonal_inclusive_deprecated_alias():
    with pytest.warns(DeprecationWarning):
        p = edjo.EDJOParams(zonal_inclusive=False)
    assert p.inclusive_thresholds is False and p.zonal_inclusive is None


def test_defaults():
    d = edjo.EDJOParams()
    assert (d.ucrit, d.min_length_km, d.min_zonal_extent_deg, d.inclusive_thresholds) == (8.0, 1661.0, 20.0, True)


@pytest.mark.parametrize("lat_c", [45, 65])
def test_tilt_is_the_map_angle(lat_c):
    """A straight band tilted 20 degrees on the lat/lon map has tilt 20 at any latitude."""
    lat, lon = make_grid(0.25)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    t = np.radians(20)
    x, y = LON + 30, LAT - lat_c
    u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    f = 20 * np.exp(-((u / 14) ** 2) - (v / 3.5) ** 2) - 1
    a = edjo.find_edjos(f, lat, lon, min_length_km=0, min_zonal_extent_deg=0).largest.alpha[0]
    assert abs(a - 20) < 1


def test_broad_high_latitude_jet_stays_zonal():
    """A zonal object 40 degrees long and 18 degrees deep at 62N has a zonal axis, and the length is measured along
    it."""
    lat, lon = make_grid(1.0)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    f = 20 * np.exp(-(((LON + 30) / 20) ** 4) - ((LAT - 62) / 9) ** 4) - 1
    o = edjo.find_edjos(f, lat, lon, min_length_km=0).objects[0][0]
    assert abs(o["alpha"]) < 1
    g = edjo.object_geometry(f, lat, lon, min_length_km=0)["objects"][0]
    (la0, la1), _ = g["geometry"]["ends"]
    assert abs(la0 - la1) < 0.5  # the length line runs east-west


def test_geodesic_length_hemisphere_symmetric(grid2):
    lat, lon = grid2
    w = random_winds(80, lat, lon, seed=3)
    a = edjo.find_edjos(w, lat, lon)
    b = edjo.find_edjos(w[:, ::-1, :], -lat[::-1], lon)
    np.testing.assert_array_equal(a.n_objects, b.n_objects)
    np.testing.assert_allclose(a.all.length_km, b.all.length_km, rtol=1e-9)


def test_geodesic_length_of_a_bar():
    lat, lon = make_grid(1.0)
    f = np.full((len(lat), len(lon)), -1.0)
    i = np.argmin(abs(lat - 45))
    f[i - 1 : i + 2, 10:51] = 15.0  # 41 columns: cell edges span 41 degrees of longitude
    r = edjo.find_edjos(f, lat, lon, min_length_km=0)
    expected = edjo.grid.geodesic_km(45, -50.5, 45, -9.5)
    assert abs(r.all.length_km[0] / expected - 1) < 0.005


def test_width_of_a_bar():
    """The width is measured like the length, along the minor axis."""
    lat, lon = make_grid(1.0)
    f = np.full((len(lat), len(lon)), -1.0)
    i = np.argmin(abs(lat - 45))
    f[i - 2 : i + 3, 10:51] = 15.0  # 5 rows: cell edges span 5 degrees of latitude
    r = edjo.find_edjos(f, lat, lon, min_length_km=0, outline="cell")
    assert r.all.width_km[0] == pytest.approx(edjo.grid.geodesic_km(42.5, -30, 47.5, -30), rel=0.005)
    # isoline: 8 m/s is crossed 7/16 of the way from 15 to -1, so the edges are 4 + 2 * 7/16 degrees apart
    r = edjo.find_edjos(f, lat, lon, min_length_km=0)
    assert r.all.width_km[0] == pytest.approx(edjo.grid.geodesic_km(45 - 2.4375, -30, 45 + 2.4375, -30), rel=0.005)


def test_isoline_outline_follows_the_wind():
    """The isoline outline lies where the wind crosses U*: a zonal band whose wind falls linearly to the north and
    south has its edges at the U* crossings, between grid points, not at the cell edges."""
    lat, lon = make_grid(1.0)
    LA = np.broadcast_to(lat[:, None], (len(lat), len(lon)))
    f = 20.0 - 3.0 * np.abs(LA - 45.3)  # crosses 8 m/s at 45.3 +- 4 degrees
    f = np.where((lon >= -50) & (lon <= -10), f, -5.0)
    o = edjo.object_geometry(f, lat, lon, min_length_km=0)["objects"][0]
    la, _ = o["geometry"]["width_ends"]
    assert sorted(la) == pytest.approx([41.3, 49.3], abs=0.02)
    oc = edjo.object_geometry(f, lat, lon, min_length_km=0, outline="cell")["objects"][0]
    assert sorted(oc["geometry"]["width_ends"][0]) == pytest.approx([41.5, 49.5], abs=0.02)


def test_width_of_a_tilted_jet():
    """Tilted elliptical jet: length and width are the two axes of the ellipse U = U* on the lat/lon map."""
    lat, lon = make_grid(0.25)
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    t, sx = np.radians(25), 1.0
    x, y = (LON + 30) * sx, LAT - 45
    u, v = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    f = 18 - 10 * ((u / 12) ** 2 + (v / 4) ** 2)  # 8 m/s on the ellipse with semi-axes 12 and 4 degrees
    r = edjo.find_edjos(f, lat, lon, min_length_km=0, min_zonal_extent_deg=0).all
    for got, h, (dx, dy) in ((r.length_km[0], 12, (np.cos(t), np.sin(t))), (r.width_km[0], 4, (-np.sin(t), np.cos(t)))):
        want = edjo.grid.geodesic_km(45 - h * dy, -30 - h * dx / sx, 45 + h * dy, -30 + h * dx / sx)
        assert got == pytest.approx(want, rel=0.03)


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
        edjo.EDJOParams(ucrit="nope")
    lat, lon = make_grid(2.0)
    with pytest.raises(ValueError):
        edjo.find_edjos(jet(lat, lon), lat, lon, ucrit=-1)
    with pytest.raises(ValueError):
        edjo.find_edjos(np.zeros((3, 4, 5)), lat, lon)
