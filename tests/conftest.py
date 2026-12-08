import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

R = 6371e3


def make_grid(step, lat0=75.0, lat1=15.0, lon0=-60.0, lon1=0.0):
    lat = np.arange(lat0, lat1 - 1e-9, -step)
    lon = np.arange(lon0, lon1 + 1e-9, step)
    return lat, lon


def jet(lat, lon, lat_c=45.0, lon_c=-30.0, tilt_deg=0.0, amp=20.0, L=30.0, W=6.0, background=-2.0):
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    t = np.radians(tilt_deg)
    dx, dy = LON - lon_c, LAT - lat_c
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    return amp * np.exp(-((u / L) ** 2) - (v / W) ** 2) + background


def random_winds(n, lat, lon, seed=0):
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(lat), len(lon)))
    for t in range(n):
        f = np.full((len(lat), len(lon)), -2.0)
        for _ in range(rng.choice([0, 1, 1, 1, 2])):
            f += jet(lat, lon, rng.normal(46, 9), rng.uniform(-45, -15), rng.normal(8, 12), rng.uniform(8, 28),
                     rng.uniform(12, 45), rng.uniform(4, 10), background=0)
        f += gaussian_filter(rng.normal(0, 1, f.shape), 1.5) * rng.uniform(1, 4)
        out[t] = f
    return out


@pytest.fixture
def grid2():
    return make_grid(2.0)
