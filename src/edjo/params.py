"""Parameters of the EDJO identification algorithm."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Union


@dataclass(frozen=True)
class EDJOParams:
    """Parameters of the algorithm of Perez et al. (2024), Weather Clim. Dyn., 5, 1061-1078.

    An object is kept if its length is at least L* *and* its zonal extent is at least L*_lambda. There is one
    way of measuring an object, as described in the paper: tilt and axes come from the wind- and area-weighted
    second moments in (lon, lat) degrees, i.e. as seen on a latitude/longitude map, and the length is the
    great-circle distance (km) along that same major axis, through the wind-weighted centre of mass, between the two
    points where it leaves the object's footprint (cell edges). The tilt and the line the length is measured along
    are therefore the same axis. Only the thresholds below can be changed.

    Versions before 3.0 also offered the published code's pixel-based length (``length_method="legacy"``) and
    moments with east-west distances scaled by cos(latitude) (``physical_metric=True``); see the changelog and
    ``docs/METHODOLOGY_REVIEW.md`` for why they were removed. ``legacy/`` keeps the published code for reproducing
    the paper's numbers exactly.

    Parameters
    ----------
    ucrit : float or ``"daily_mean"``
        Wind speed threshold U*_850 (m/s), used for the seed points (strict ``>``) and for the flooding (``>=``).
        ``"daily_mean"`` uses the mean of the positive wind values of *each* day.
    min_length_km : float or ``"auto"``
        Minimum length L* (km). ``"auto"``: geodesic length of a zonal jet spanning the whole domain at its most
        poleward latitude (about 1661 km for the paper's domain), which is how the paper motivates its value.
    min_zonal_extent_deg : float
        Minimum longitudinal extent L*_lambda (degrees between the outermost grid-point centres).
    inclusive_thresholds : bool
        ``True`` (paper, default): keep objects with ``L >= L*`` and ``L_lambda >= L*_lambda``. ``False`` (published
        code): require ``L > L*`` and ``L_lambda > L*_lambda``. Only the zonal test matters in practice: L is a
        continuous distance, but L_lambda is a multiple of the grid spacing, so extents of exactly L*_lambda are
        common (on ERA5 at 2 degrees, DJF 1979/80-2019/20, 53 more objects on 51 of 3701 days).
    zonal_inclusive : bool, optional
        Deprecated alias of ``inclusive_thresholds``.
    """

    ucrit: Union[float, str] = 8.0
    min_length_km: Union[float, str] = 1661.0
    min_zonal_extent_deg: float = 20.0
    inclusive_thresholds: bool = True
    zonal_inclusive: Optional[bool] = None

    def __post_init__(self):
        if self.zonal_inclusive is not None:
            warnings.warn("zonal_inclusive is deprecated: use inclusive_thresholds (True by default).",
                          DeprecationWarning, stacklevel=3)
            object.__setattr__(self, "inclusive_thresholds", bool(self.zonal_inclusive))
            object.__setattr__(self, "zonal_inclusive", None)
        if isinstance(self.ucrit, str) and self.ucrit != "daily_mean":
            raise ValueError("ucrit must be a number or 'daily_mean'")
        if isinstance(self.min_length_km, str) and self.min_length_km != "auto":
            raise ValueError("min_length_km must be a number or 'auto'")


REMOVED = {
    "length_method": "the length is always the great-circle distance along the moment major axis (the paper's method)",
    "physical_metric": "tilt and axes are always taken on the latitude/longitude map",
}


def check_removed(kwargs) -> None:
    """Clear error for options removed in 3.0, instead of the dataclass's 'unexpected keyword argument'."""
    for k in REMOVED:
        if k in kwargs:
            raise TypeError(f"'{k}' was removed in edjo 3.0: {REMOVED[k]}. For the published code's exact numbers, "
                            "use legacy/ in the repository or edjo 2.x.")
