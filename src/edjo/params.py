"""Parameters of the EDJO identification algorithm."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Optional, Union


@dataclass(frozen=True)
class EDJOParams:
    """Parameters of the algorithm of Perez et al. (2024), Weather Clim. Dyn., 5, 1061-1078.

    The defaults follow the method as described in the paper: an object is kept if its length is at least L* *and*
    its zonal extent is at least L*_lambda, and the length is the great-circle distance (km) along the major axis
    through the wind-weighted centre of mass (``length_method="geodesic"``). Tilt and axes come from moments on the
    latitude/longitude map, as in the paper.

    :meth:`published` returns the parameters that reproduce the published code (Perez et al. 2024) exactly: strict
    thresholds, the code's pixel-based length, and moments on the latitude/longitude map. Use it to compare with
    the paper. The differences are listed in ``docs/METHODOLOGY_REVIEW.md``.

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
    length_method : ``"geodesic"`` or ``"legacy"``
        * ``"geodesic"`` (default) - the length described in the paper: the great-circle distance between the two
          points where the line through the wind-weighted centre of mass, along the moment-based major axis, leaves
          the object's footprint (cell edges), in true grid coordinates.
        * ``"legacy"`` - bit-compatible with the published code (line through the unweighted pixel centroid along
          the pixel-space orientation, with its pixel-to-coordinate conversion).
    physical_metric : bool
        ``False`` (default, paper): moments in angular (lon, lat) coordinates, i.e. as seen on a lat/lon map, where
        one degree of longitude counts as far as one degree of latitude. The tilt is then the angle of the jet on
        the map. ``True``: east-west distances are scaled by cos(latitude), so tilt and axis lengths are those on
        the sphere. Not recommended for jets: at high latitude a broad or curved object that is long in longitude can
        be shorter east-west than north-south in true distance, and its major axis then turns meridional (e.g. ERA5
        1998-02-13, 59.7N: tilt -81 instead of -19 degrees), which also turns the line the length is measured along.
    """

    ucrit: Union[float, str] = 8.0
    min_length_km: Union[float, str] = 1661.0
    min_zonal_extent_deg: float = 20.0
    inclusive_thresholds: bool = True
    length_method: str = "geodesic"
    physical_metric: bool = False
    zonal_inclusive: Optional[bool] = None

    @classmethod
    def published(cls, **kwargs) -> "EDJOParams":
        """Parameters that reproduce the published code (Perez et al. 2024) exactly. Keyword arguments override
        individual fields, e.g. ``EDJOParams.published(ucrit=10)``."""
        return replace(cls(inclusive_thresholds=False, length_method="legacy", physical_metric=False), **kwargs)

    def __post_init__(self):
        if self.zonal_inclusive is not None:
            warnings.warn("zonal_inclusive is deprecated: use inclusive_thresholds (now True by default), or "
                          "EDJOParams.published() to reproduce the published code.", DeprecationWarning, stacklevel=3)
            object.__setattr__(self, "inclusive_thresholds", bool(self.zonal_inclusive))
            object.__setattr__(self, "zonal_inclusive", None)
        if self.length_method not in ("legacy", "geodesic"):
            raise ValueError("length_method must be 'legacy' or 'geodesic'")
        if isinstance(self.ucrit, str) and self.ucrit != "daily_mean":
            raise ValueError("ucrit must be a number or 'daily_mean'")
        if isinstance(self.min_length_km, str) and self.min_length_km != "auto":
            raise ValueError("min_length_km must be a number or 'auto'")
