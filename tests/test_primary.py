"""Primary-jet selection: continuity from day to day instead of largest mass alone."""
import numpy as np
import pandas as pd
import pytest

import edjo
from conftest import random_winds
from edjo.results import FIELDS, EDJOResults


def obj(lat, mass):
    d = {f: 0.0 for f in FIELDS}
    d.update(phibar=lat, umass=mass)
    return d


def results(objects, time=None):
    time = pd.date_range("2000-12-01", periods=len(objects)) if time is None else time
    return EDJOResults(objects=objects, time=np.asarray(time), params=edjo.EDJOParams(),
                       lat=np.zeros(1), lon=np.zeros(1), min_length_km=1661.0)


def test_flicker_between_branches_is_suppressed():
    """Two branches of similar mass that swap the largest mass every day: largest jumps 25 degrees daily."""
    days = [[obj(35, 1.0 + 0.05 * (t % 2)), obj(60, 1.0 + 0.05 * ((t + 1) % 2))] for t in range(20)]
    r = results(days)
    lat_largest = r.largest.phibar.to_numpy()
    lat_primary = r.primary().phibar.to_numpy()
    assert np.sum(np.abs(np.diff(lat_largest)) > 10) == 19
    assert np.sum(np.abs(np.diff(lat_primary)) > 10) == 0


def test_lasting_shift_is_followed():
    """Branch at 35N dominates for 10 days, then the 60N branch is twice as massive for 10 days: one switch."""
    days = [[obj(35, 2.0), obj(60, 1.0)] for _ in range(10)] + [[obj(35, 1.0), obj(60, 2.0)] for _ in range(10)]
    p = results(days).primary().phibar.to_numpy()
    assert np.sum(np.abs(np.diff(p)) > 10) == 1
    assert p[0] == 35 and p[-1] == 60


def test_zero_penalty_is_largest():
    rng = np.random.default_rng(0)
    days = [[obj(rng.uniform(30, 70), rng.uniform(0.5, 2)) for _ in range(rng.integers(0, 4))] for _ in range(200)]
    r = results(days)
    np.testing.assert_array_equal(r.primary_index(jump_penalty=0), r.largest_index())


def test_single_object_days_and_empty_days():
    days = [[obj(40, 1.0)], [], [obj(35, 1.0), obj(60, 1.1)], [obj(50, 1.0)]]
    r = results(days)
    idx = r.primary_index()
    assert idx[0] == 0 and idx[1] == -1 and idx[3] == 0
    assert np.isnan(r.primary().phibar[1])


def test_time_gap_starts_new_run():
    """Across a gap (e.g. between winters) the previous branch is not kept."""
    t = pd.to_datetime(["2000-02-27", "2000-02-28", "2000-02-29", "2000-12-01"])
    days = [[obj(35, 2.0), obj(60, 1.0)]] * 3 + [[obj(35, 1.0), obj(60, 1.01)]]
    with_gap = results(days, t).primary(jump_penalty=1.0).phibar.to_numpy()
    no_gap = results(days).primary(jump_penalty=1.0).phibar.to_numpy()
    assert with_gap[-1] == 60  # new winter: the largest object
    assert no_gap[-1] == 35    # consecutive days: stays on the branch


def test_on_detected_objects(grid2):
    lat, lon = grid2
    r = edjo.find_edjos(random_winds(80, lat, lon, seed=5), lat, lon)
    p = r.primary()
    one = r.n_objects == 1
    np.testing.assert_array_equal(p.phibar[one], r.largest.phibar[one])
    assert p.is_largest[one].all()
    np.testing.assert_array_equal(r.primary_index(0), r.largest_index())


def test_negative_penalty_rejected():
    with pytest.raises(ValueError):
        results([[obj(40, 1.0)]]).primary(jump_penalty=-1)
