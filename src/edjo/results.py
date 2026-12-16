"""Container for EDJO identification results."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List

import numpy as np

from .params import EDJOParams

#: Diagnostics stored for every object, in output order.
FIELDS = (
    "phibar", "lambdabar", "alpha", "umean", "umass", "area", "major_axis_length", "minor_axis_length",
    "length_km", "width_km", "zonal_extent_deg", "umax", "seed_lat", "seed_lon", "ucrit", "touches_boundary",
)

FIELD_ATTRS = {
    "phibar": ("degrees_north", "Wind-weighted centre-of-mass latitude (jet latitude, phi)"),
    "lambdabar": ("degrees_east", "Wind-weighted centre-of-mass longitude"),
    "alpha": ("degrees", "Jet tilt: angle of major axis to a latitude circle, positive SW-NE"),
    "umean": ("m s-1", "Mean jet strength Umass/area"),
    "umass": ("m3 s-1", "Jet 'mass' (area-integrated zonal wind)"),
    "area": ("m2", "Object area"),
    "major_axis_length": ("km", "3 x RMS spread along the major axis"),
    "minor_axis_length": ("km", "3 x RMS spread along the minor axis"),
    "length_km": ("km", "Object length used in the length check"),
    "width_km": ("km", "Object width: great-circle distance across the object along the minor axis"),
    "zonal_extent_deg": ("degrees", "Longitude span between outermost grid points"),
    "umax": ("m s-1", "Maximum wind in the object (seed point value)"),
    "seed_lat": ("degrees_north", "Latitude of the seed point"),
    "seed_lon": ("degrees_east", "Longitude of the seed point"),
    "ucrit": ("m s-1", "Wind threshold used on that day"),
    "touches_boundary": ("1", "1 if the object touches the domain edge (diagnostics may be truncated)"),
}


@dataclass
class EDJOResults:
    """Objects found on each day. ``objects[t]`` is a list of dicts sorted by decreasing seed wind speed."""

    objects: List[List[dict]]
    time: np.ndarray
    params: EDJOParams
    lat: np.ndarray
    lon: np.ndarray
    min_length_km: float
    _cache: dict = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------------------------------------------------- basic
    def __len__(self):
        return len(self.objects)

    @property
    def n_objects(self) -> np.ndarray:
        """Number of objects found on each day."""
        return np.array([len(o) for o in self.objects])

    def largest_index(self) -> np.ndarray:
        """Index (within each day) of the object with the largest Umass; -1 on days without objects."""
        if "largest_index" not in self._cache:
            self._cache["largest_index"] = np.array(
                [int(np.argmax([x["umass"] for x in o])) if o else -1 for o in self.objects], dtype=int)
        return self._cache["largest_index"]

    def _padded(self) -> np.ndarray:
        """All diagnostics as one ``(time, object, field)`` float array, NaN-padded (built once)."""
        if "padded" not in self._cache:
            nmax = max(1, int(self.n_objects.max()) if len(self) else 1)
            arr = np.full((len(self), nmax, len(FIELDS)), np.nan)
            for t, objs in enumerate(self.objects):
                if objs:
                    arr[t, : len(objs)] = [[o[f] for f in FIELDS] for o in objs]
            self._cache["padded"] = arr
        return self._cache["padded"]

    def primary_index(self, jump_penalty: float = 0.05, max_gap_days: float = 1.0) -> np.ndarray:
        """Index (within each day) of the *primary* object: chosen for continuity from day to day rather than by mass
        alone, so the selection does not flip between the branches of a split jet. -1 on days without objects.

        For each run of consecutive days, the sequence of objects that maximises the sum of
        ``log(Umass / largest Umass of the day)`` minus ``jump_penalty`` times the latitude changes (degrees) is
        found by dynamic programming (see :mod:`edjo.selection`). ``jump_penalty=0`` gives :meth:`largest_index`;
        on days with a single object both are the same.
        """
        from .selection import best_path

        key = ("primary_index", float(jump_penalty), float(max_gap_days))
        if key not in self._cache:
            self._cache[key] = best_path(self.objects, self.time, jump_penalty, max_gap_days)
        return self._cache[key]

    def _select(self, idx) -> np.ndarray:
        """``(time, field)`` diagnostics of the object ``idx[t]`` of each day; NaN where ``idx < 0``."""
        arr = self._padded()[np.arange(len(self)), np.maximum(idx, 0)]
        arr[idx < 0] = np.nan
        return arr

    def _largest_array(self) -> np.ndarray:
        """``(time, field)`` diagnostics of the largest-mass object of each day; NaN on days without objects."""
        return self._select(self.largest_index())

    # ------------------------------------------------------------------------------------------------ tracking
    def tracks(self, min_overlap: float = 0.3, max_gap_days: float = 1.0):
        """Track the objects from day to day by footprint overlap (see :mod:`edjo.tracking`); cached."""
        from .tracking import track_objects

        key = ("tracks", float(min_overlap), float(max_gap_days))
        if key not in self._cache:
            self._cache[key] = track_objects(self.objects, self.time, min_overlap, max_gap_days)
        return self._cache[key]

    def tracked(self, min_overlap: float = 0.3, max_gap_days: float = 1.0):
        """:attr:`all` with ``track_id`` and ``track_day`` (days since the track started, 0 on its first day)."""
        tr = self.tracks(min_overlap, max_gap_days)
        df = self.all.copy()
        ids = np.concatenate([i for i in tr.ids if len(i)]) if len(df) else np.array([], dtype=int)
        df["track_id"] = ids
        df["track_day"] = df.groupby("track_id").cumcount()
        return df

    def track_summary(self, min_overlap: float = 0.3, max_gap_days: float = 1.0):
        """One row per track: start, end, lifetime (days), mean latitude, tilt and strength, total and maximum
        mass, start and end latitude, and the track it split from / merged into (-1: none)."""
        tr = self.tracks(min_overlap, max_gap_days)
        df = self.tracked(min_overlap, max_gap_days)
        g = df.groupby("track_id")
        out = g.agg(start=("time", "first"), end=("time", "last"), lifetime_days=("time", "size"),
                    phibar_mean=("phibar", "mean"), phibar_start=("phibar", "first"), phibar_end=("phibar", "last"),
                    alpha_mean=("alpha", "mean"), umean_mean=("umean", "mean"),
                    umass_total=("umass", "sum"), umass_max=("umass", "max"))
        out["split_from"] = np.asarray(tr.split_from)[out.index]
        out["merged_into"] = np.asarray(tr.merged_into)[out.index]
        return out

    def track_primary_index(self, min_overlap: float = 0.3, max_gap_days: float = 1.0) -> np.ndarray:
        """Index (within each day) of the object on the *dominant track*: of the day's objects, the one whose track
        has the largest total mass over its whole lifetime. A long-lived jet is therefore followed through days on
        which another, shorter-lived object is briefly larger. -1 on days without objects."""
        tr = self.tracks(min_overlap, max_gap_days)
        total = np.zeros(tr.n_tracks)
        for ids, objs in zip(tr.ids, self.objects, strict=True):
            for k, o in zip(ids, objs, strict=True):
                total[k] += o["umass"]
        return np.array([int(np.argmax(total[ids])) if len(ids) else -1 for ids in tr.ids], dtype=int)

    def primary(self, jump_penalty: float = 0.05, max_gap_days: float = 1.0):
        """Primary object per day as a :class:`pandas.DataFrame`, like :attr:`largest` (see :meth:`primary_index`),
        with an ``is_largest`` column (True where it is also the largest-mass object)."""
        return self._selection_frame(self.primary_index(jump_penalty, max_gap_days))

    def track_primary(self, min_overlap: float = 0.3, max_gap_days: float = 1.0):
        """Object on the dominant track per day as a :class:`pandas.DataFrame` (see :meth:`track_primary_index`),
        like :attr:`largest`, with ``is_largest`` and ``track_id`` columns."""
        idx = self.track_primary_index(min_overlap, max_gap_days)
        df = self._selection_frame(idx)
        ids = self.tracks(min_overlap, max_gap_days).ids
        df["track_id"] = [int(i[k]) if k >= 0 else -1 for i, k in zip(ids, idx, strict=True)]
        return df

    def _selection_frame(self, idx):
        import pandas as pd

        df = pd.DataFrame(self._select(idx), columns=list(FIELDS))
        df.insert(0, "is_largest", (idx == self.largest_index()) & (idx >= 0))
        df.insert(0, "n_objects", self.n_objects)
        df.insert(0, "time", self.time)
        return df

    # ---------------------------------------------------------------------------------------------- tabular
    def to_dataframe(self, which: str = "all", include_empty: bool = False):
        """``which="all"``: one row per object (columns ``time``, ``object``, ``n_objects`` + diagnostics);
        with ``include_empty=True`` days without objects also get a row (``object = -1``, NaN diagnostics), so
        that every day appears.
        ``which="largest"``: one row per day for the largest-mass object; NaN where no object was found."""
        import pandas as pd

        if which == "all":
            rows = []
            for t, objs in zip(self.time, self.objects, strict=True):
                for k, o in enumerate(objs):
                    rows.append({"time": t, "object": k, "n_objects": len(objs), **{f: o[f] for f in FIELDS}})
                if include_empty and not objs:
                    rows.append({"time": t, "object": -1, "n_objects": 0, **{f: np.nan for f in FIELDS}})
            return pd.DataFrame(rows, columns=["time", "object", "n_objects", *FIELDS])
        if which == "largest":
            df = pd.DataFrame(self._largest_array(), columns=list(FIELDS))
            df.insert(0, "n_objects", self.n_objects)
            df.insert(0, "time", self.time)
            return df
        raise ValueError("which must be 'all' or 'largest'")

    @property
    def all(self):
        """Every object as a :class:`pandas.DataFrame` (see :meth:`to_dataframe`)."""
        if "all" not in self._cache:
            self._cache["all"] = self.to_dataframe("all")
        return self._cache["all"]

    @property
    def largest(self):
        """Largest-mass object per day as a :class:`pandas.DataFrame` (see :meth:`to_dataframe`)."""
        if "largest" not in self._cache:
            self._cache["largest"] = self.to_dataframe("largest")
        return self._cache["largest"]

    # -------------------------------------------------------------------------------------------------- xarray
    def to_xarray(self):
        """Dataset with dimensions ``(time, object)``: all objects (NaN-padded), plus ``largest_*`` variables."""
        import xarray as xr

        arr = self._padded()
        lg = self._largest_array()
        ds = xr.Dataset(coords={"time": self.time, "object": np.arange(arr.shape[1])})
        ds["n_objects"] = ("time", self.n_objects)
        ds["n_objects"].attrs["long_name"] = "Number of EDJOs on each day"
        ds["largest_object"] = ("time", self.largest_index())
        ds["largest_object"].attrs["long_name"] = "Index of the largest-Umass object (-1: none)"
        for i, f in enumerate(FIELDS):
            units, name = FIELD_ATTRS[f]
            ds[f] = (("time", "object"), arr[:, :, i], {"units": units, "long_name": name})
        for i, f in enumerate(FIELDS):
            units, name = FIELD_ATTRS[f]
            ds[f"largest_{f}"] = ("time", lg[:, i], {"units": units, "long_name": name + " (largest-mass object)"})
        p = asdict(self.params)
        ds.attrs.update({f"param_{k}": str(v) for k, v in p.items() if v is not None})
        ds.attrs["min_length_km_used"] = self.min_length_km
        ds.attrs["references"] = "Perez et al. (2024), Weather Clim. Dynam., 5, 1061-1078, doi:10.5194/wcd-5-1061-2024"
        from . import __version__

        ds.attrs["edjo_version"] = __version__
        return ds

    def to_netcdf(self, path):
        """Write :meth:`to_xarray` to a netCDF file."""
        self.to_xarray().to_netcdf(path)

    # -------------------------------------------------------------------------------------------- legacy npz
    def to_legacy_npz(self, prefix: str):
        """Write ``<prefix>_full.npz`` and ``<prefix>_lm.npz`` with the keys used by the original scripts
        (``phibar, lambdabar, alpha, umean, umass, area, major_axis_length, minor_axis_length, labels, ucrit``).

        As in the original, days without an object hold ``0`` (not NaN) - filter on ``labels > 0`` before
        averaging. ``regions``/``flood`` (scikit-image objects and masks) are not written.
        """
        keymap = {"phibar": "phibar", "lambdabar": "lambdabar", "alpha": "alpha", "umean": "umean",
                  "umass": "umass", "area": "area", "major_axis_length": "major_axis_length",
                  "minor_axis_length": "minor_axis_length"}
        n = self.n_objects
        ucrit = np.array([o[0]["ucrit"] if o else (self.params.ucrit if not isinstance(self.params.ucrit, str) else np.nan)
                          for o in self.objects], dtype=object)
        full, lm = {}, {}
        for out, f in keymap.items():
            per_day = [[o[f] for o in objs] if objs else [0] for objs in self.objects]
            full[out] = np.array(per_day + [None], dtype=object)[:-1]  # force a 1-D object array
            lg = self.largest[f].to_numpy()
            lm[out] = np.where(np.isnan(lg), 0, lg).astype(object)
        np.savez(f"{prefix}_full.npz", ucrit=ucrit, labels=n, time=self.time, **full)
        np.savez(f"{prefix}_lm.npz", ucrit=ucrit, labels=n, time=self.time, **lm)
