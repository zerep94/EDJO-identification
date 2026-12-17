"""Parameters of the EDJO identification algorithm."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Union


@dataclass(frozen=True)
class EDJOParams:
    """Parameters of the algorithm of Perez et al. (2024), Weather Clim. Dyn., 5, 1061-1078.

    An object is kept if its length is at least L* *and* its zonal extent is at least L*_lambda. There is one
    way of measuring an object, which follows the paper except for the choice of outline: tilt and axes come from the wind- and area-weighted
    second moments in (lon, lat) degrees, i.e. as seen on a latitude/longitude map, and the length is the
    great-circle distance (km) along that same major axis, through the wind-weighted centre of mass, between the two
    points where it leaves the object's outline. The tilt and the line the length is measured along are therefore
    the same axis. Only the thresholds below and the outline can be changed.

    Parameters
    ----------
    ucrit : float or ``"daily_mean"``
        Wind speed threshold U*_850 (m/s), used for the seed points (strict ``>``) and for the flooding (``>=``).
        ``"daily_mean"`` uses the mean of the positive wind values of *each* day.
    min_length_km : float or ``"auto"``
        Minimum length L* (km). ``"auto"``: geodesic length of a zonal jet spanning the whole domain along its
        most poleward row of grid points, which is how the paper motivates its value (1661 km if that row is at 75N;
        1769 km if it is at 74N).
    min_zonal_extent_deg : float
        Minimum longitudinal extent L*_lambda (degrees between the outermost grid-point centres).
    inclusive_thresholds : bool
        ``True`` (paper, default): keep objects with ``L >= L*`` and ``L_lambda >= L*_lambda``. ``False`` (published
        code): require ``L > L*`` and ``L_lambda > L*_lambda``. Only the zonal test matters in practice: L is a
        continuous distance, but L_lambda is a multiple of the grid spacing, so extents of exactly L*_lambda are
        common (on ERA5 at 2 degrees, DJF 1979/80-2019/20, 53 more objects on 51 of 3701 days).
    outline : ``"isoline"`` or ``"cell"``
        Outline that length, width (and so the L* test) are measured to, and that is drawn. ``"isoline"`` (default):
        the U* contour of the wind field, interpolated between grid points, restricted to the object's own cells
        (holes filled); where the object reaches the domain edge or missing data it closes at the last grid point. ``"cell"``:
        the outline at the cell edges, halfway between grid points inside and outside the object. The paper only says
        "a contour enveloping these points"; the published code drew it about one cell outside the object. The moment
        diagnostics (centre, tilt, strength, size) come from the grid points and do not depend on it.
    zonal_inclusive : bool, optional
        Deprecated alias of ``inclusive_thresholds``.
    """

    ucrit: Union[float, str] = 8.0
    min_length_km: Union[float, str] = 1661.0
    min_zonal_extent_deg: float = 20.0
    inclusive_thresholds: bool = True
    outline: str = "isoline"
    zonal_inclusive: Optional[bool] = None

    def __post_init__(self):
        if self.zonal_inclusive is not None:
            warnings.warn("zonal_inclusive is deprecated: use inclusive_thresholds (True by default).",
                          DeprecationWarning, stacklevel=3)
            object.__setattr__(self, "inclusive_thresholds", bool(self.zonal_inclusive))
            object.__setattr__(self, "zonal_inclusive", None)
        if isinstance(self.ucrit, str) and self.ucrit != "daily_mean":
            raise ValueError("ucrit must be a number or 'daily_mean'")
        if self.outline not in ("isoline", "cell"):
            raise ValueError("outline must be 'isoline' or 'cell'")
        if isinstance(self.min_length_km, str) and self.min_length_km != "auto":
            raise ValueError("min_length_km must be a number or 'auto'")

