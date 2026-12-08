"""Parameters of the EDJO identification algorithm."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass(frozen=True)
class EDJOParams:
    """Parameters of the algorithm of Perez et al. (2024), Weather Clim. Dyn., 5, 1061-1078.

    The defaults reproduce the published implementation. The remaining switches expose the corrections discussed
    in ``docs/METHODOLOGY_REVIEW.md``; they change results and are therefore opt-in.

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
    zonal_inclusive : bool
        ``False`` (published code): reject objects with extent ``<= L*_lambda``. ``True`` (paper text,
        "L_lambda >= L*_lambda"): keep objects whose extent equals the threshold.
    length_method : ``"legacy"`` or ``"geodesic"``
        * ``"legacy"`` - bit-compatible with the published code.
        * ``"geodesic"`` - the length described in the paper: the line through the wind-weighted centre of mass
          along the moment-based major axis, intersected exactly with the object's footprint (cell edges), using
          the true grid coordinates.
    physical_metric : bool
        ``False`` (paper): moments are taken in angular (lon, lat) coordinates, i.e. as seen on an equirectangular
        map. ``True``: east-west distances are scaled by cos(latitude), so tilt and axis lengths are physical.
    """

    ucrit: Union[float, str] = 8.0
    min_length_km: Union[float, str] = 1661.0
    min_zonal_extent_deg: float = 20.0
    zonal_inclusive: bool = False
    length_method: str = "legacy"
    physical_metric: bool = False

    def __post_init__(self):
        if self.length_method not in ("legacy", "geodesic"):
            raise ValueError("length_method must be 'legacy' or 'geodesic'")
        if isinstance(self.ucrit, str) and self.ucrit != "daily_mean":
            raise ValueError("ucrit must be a number or 'daily_mean'")
        if isinstance(self.min_length_km, str) and self.min_length_km != "auto":
            raise ValueError("min_length_km must be a number or 'auto'")
