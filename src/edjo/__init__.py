"""EDJO: Eddy-Driven Jet Object identification and 2-D moment diagnostics.

Implements the method of Perez, Maycock, Griffiths, Hardiman & McKenna (2024), "A new characterisation of the
North Atlantic eddy-driven jet using two-dimensional moment analysis", Weather Clim. Dynam., 5, 1061-1078,
https://doi.org/10.5194/wcd-5-1061-2024.

Quick start::

    import edjo
    u = edjo.open_wind("era5_u850.nc", level=850, lat_bounds=(15, 75), lon_bounds=(-60, 0))
    res = edjo.find_edjos(u, lowpass_filter=True)
    res.largest            # one row per day: phibar, alpha, umean, umass, ...
    res.to_netcdf("edjo.nc")
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("edjo")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0+unknown"

from .core import find_edjos, object_geometry
from .filtering import lanczos_weights, lowpass
from .grid import default_min_length_km, grid_cell_area
from .io import open_wind
from .params import EDJOParams
from .results import EDJOResults

__all__ = [
    "find_edjos", "object_geometry", "EDJOParams", "EDJOResults", "open_wind", "lowpass", "lanczos_weights",
    "grid_cell_area", "default_min_length_km", "__version__",
]
