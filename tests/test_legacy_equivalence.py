"""The object diagnostics must reproduce the published code (legacy/) to round-off.

Since 3.0 the package has one length measure (along the moment major axis), while the published code measured along
a separate pixel-space axis, so the length check is switched off on both sides (L* < 0) and the published strict
zonal test is used: both then keep the same objects, whose moments (latitude, longitude, tilt, intensity, mass, area,
axes) must agree. The two length measures are compared on ERA5 in analysis/length_tilt_comparison.py (edjo 2.1).

Needs the repository checkout (legacy/ and benchmarks/) and geopy; skipped otherwise, e.g. when testing an sdist.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "legacy" / "functions.py").exists():
    pytest.skip("legacy code not available (not a git checkout)", allow_module_level=True)
pytest.importorskip("geopy")
sys.path.insert(0, str(ROOT / "benchmarks"))

from harness_legacy import run_original  # noqa: E402
from synth import grid_area, make_grid, make_winds  # noqa: E402

import edjo  # noqa: E402

# The original length code divides by zero for a vertical major axis (scipy interp1d, then shapely on NaNs); that is
# the behaviour being reproduced (methodology review, L4), so only these warnings are silenced, and only here.
pytestmark = [
    pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:invalid value encountered in intersects:RuntimeWarning"),
]

KEYS = {"phibar": "phibar", "lambdabar": "lambdabar", "alpha": "alpha", "umean": "umean", "umass": "umass",
        "area": "area", "major": "major_axis_length"}


@pytest.mark.parametrize(
    "step,n,kw,seed",
    [
        (2.0, 300, {}, 7),
        (2.0, 300, dict(ucrit=6, min_length=1200, min_zonal=10), 11),
        (2.0, 300, dict(ucrit=10, min_length=800, min_zonal=6), 3),
        (1.0, 80, {}, 5),
        (0.5, 20, {}, 9),
    ],
)
def test_matches_legacy(step, n, kw, seed):
    lat, lon = make_grid(step)
    area = grid_area(lat, lon)
    w = make_winds(n, lat, lon, seed=seed)
    kw = dict(kw, min_length=-1)
    ref, _ = run_original(w, lat, lon, area, **kw)
    new = edjo.find_edjos(w, lat, lon, area=area, ucrit=kw.get("ucrit", 8), min_length_km=-1,
                          min_zonal_extent_deg=kw.get("min_zonal", 20), inclusive_thresholds=False)
    assert [len(r) for r in ref] == new.n_objects.tolist()
    for objs_ref, objs_new in zip(ref, new.objects, strict=True):
        for a, b in zip(objs_ref, objs_new, strict=True):
            for k_ref, k_new in KEYS.items():
                assert b[k_new] == pytest.approx(a[k_ref], rel=1e-9, abs=1e-12)
            assert b["minor_axis_length"] == pytest.approx(abs(a["minor"]), rel=1e-6, abs=1e-5)
