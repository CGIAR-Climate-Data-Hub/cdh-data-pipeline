"""Zarr layout of the monthly heatwave cubes (one store per variable).

Coordinates, tiles, chunks and encodings are those of the SPEI and SPI cubes
(:mod:`cdh_data_pipeline.spei_cube`), so the stores line up cell for cell and
chunk for chunk with them and with each other. Per percentile NN, with ``v``
the variable (``tmax`` or ``tmin``):

``{v}_exceed_days_pNN``  uint8   days above the threshold in the month
``{v}_spell_count_pNN``  uint8   spells of at least 3 days within the month
``{v}_spell_mean_pNN``   uint16  mean spell length, scale 0.1 day
``{v}_spell_max_pNN``    uint8   longest spell
``{v}_threshold_pNN``    float32 whole-year threshold (lat, lon)
"""

from __future__ import annotations

import numpy as np
import zarr

from cdh_data_pipeline import heatwave as H
from cdh_data_pipeline.daily_cube import GridSpec
from cdh_data_pipeline.spei_cube import (
    TIME_CHUNK,
    DailyCube,
    Window,
    _bounded_map,
    _chunks,
    create_coords,
    new_array,
)

U8_FILL = 255
U16_FILL = 65535
MEAN_SCALE = 0.1

#: Indicator -> dtype, fill, attributes. ``{what}`` is days or nights, ``{label}``
#: Tmax or Tmin, ``{p}`` the percentile. Counts have units "1", not "days":
#: xarray decodes a variable in "days" as a time duration.
INDICATOR_ARRAYS = {
    "exceed_days": (
        "uint8",
        U8_FILL,
        {
            "long_name": "number of {what} with {label} above the p{p} threshold "
            "in the month",
            "units": "1",
        },
    ),
    "spell_count": (
        "uint8",
        U8_FILL,
        {
            "long_name": "number of spells of at least {min_spell} consecutive "
            "{what} with {label} above the p{p} threshold, within the month",
            "units": "1",
        },
    ),
    "spell_mean": (
        "uint16",
        U16_FILL,
        {
            "long_name": "mean length of the spells within the month (0 without "
            "a spell)",
            "units": "days",
            "scale_factor": MEAN_SCALE,
            "add_offset": 0.0,
        },
    ),
    "spell_max": (
        "uint8",
        U8_FILL,
        {
            "long_name": "length in {what} of the longest spell with {label} above "
            "the p{p} threshold within the month (0 without a spell)",
            "units": "1",
        },
    ),
}


def name(var: str, what: str, p: int) -> str:
    """``tmax_exceed_days_p90``, ``tmin_threshold_p80``, ..."""
    return f"{var}_{what}_p{p:02d}"


def indicator_attrs(
    var: str,
    ind: str,
    p: int,
    var_attrs: dict,
    what: str = "days",
    min_spell: int = H.MIN_SPELL,
) -> dict:
    """Attributes of the indicator array ``ind`` for percentile ``p``."""
    _, fill, attrs = INDICATOR_ARRAYS[ind]
    nm = name(var, ind, p)
    fmt = {"what": what, "label": var.capitalize(), "p": p, "min_spell": min_spell}
    return {
        **{k: v.format(**fmt) if isinstance(v, str) else v for k, v in attrs.items()},
        "_FillValue": fill,
        "grid_mapping": "spatial_ref",
        "percentile": p,
        "threshold": name(var, "threshold", p),
        **var_attrs.get(nm, {}),
    }


def create_store(
    url_or_store,
    grid: GridSpec,
    months,
    var: str,
    percentiles,
    root_attrs: dict,
    var_attrs: dict,
    what: str = "days",
    min_spell: int = H.MIN_SPELL,
):
    """Create the empty cube; arrays already present are left alone."""
    root = zarr.open_group(url_or_store, mode="a")
    root.attrs.update(root_attrs)
    create_coords(root, grid, months, "calendar month bounds", month_axis=False)
    n = len(months)
    cy, cx = _chunks(grid)
    space = (grid.height, grid.width)
    for p in percentiles:
        th = name(var, "threshold", p)
        new_array(
            root,
            th,
            space,
            (cy, cx),
            "float32",
            ("lat", "lon"),
            np.nan,
            {"grid_mapping": "spatial_ref", **var_attrs.get(th, {})},
        )
        for ind, (dtype, fill, _) in INDICATOR_ARRAYS.items():
            new_array(
                root,
                name(var, ind, p),
                (n, *space),
                (TIME_CHUNK, cy, cx),
                dtype,
                ("time", "lat", "lon"),
                fill,
                indicator_attrs(var, ind, p, var_attrs, what, min_spell),
            )
    return root


def refresh_indicator_attrs(
    root,
    var: str,
    percentiles,
    var_attrs: dict,
    what: str = "days",
    min_spell: int = H.MIN_SPELL,
) -> list[str]:
    """Bring the indicator attributes of an existing store to the current ones.

    Only the arrays' metadata (``zarr.json``) is rewritten, never a chunk; the
    caller re-consolidates. Returns the arrays changed.
    """
    changed = []
    for p in percentiles:
        for ind in INDICATOR_ARRAYS:
            arr = root[name(var, ind, p)]
            want = indicator_attrs(var, ind, p, var_attrs, what, min_spell)
            diff = {k: v for k, v in want.items() if arr.attrs.get(k) != v}
            if diff:
                arr.attrs.update(diff)
                changed.append(arr.basename)
    return changed


def encode(res: dict, i: int) -> dict[str, np.ndarray]:
    """``heatwave.monthly_indices`` output for percentile index ``i`` as stored arrays."""
    valid = res["valid"]

    def put(a, dtype, fill):
        return np.where(valid, a[:, i], fill).astype(dtype)

    return {
        "exceed_days": put(res["exceed_days"], "uint8", U8_FILL),
        "spell_count": put(res["spell_count"], "uint8", U8_FILL),
        "spell_mean": put(res["spell_mean_x10"], "uint16", U16_FILL),
        "spell_max": put(res["spell_max"], "uint8", U8_FILL),
    }


def day_range(cube: DailyCube, months) -> tuple[int, int]:
    """Indices of the first and after-last day of ``months`` in ``cube``."""
    m = np.asarray(months, "datetime64[M]")
    edges = np.r_[m[0], m[-1] + np.timedelta64(1, "M")].astype("datetime64[D]")
    t0, t1 = np.searchsorted(cube.dates, edges)
    return int(t0), int(t1)


def read_days(cube: DailyCube, t0: int, t1: int, win: Window, workers: int = 8):
    """Raw int16 days ``t0:t1`` over ``win``, read in time-chunk blocks in parallel."""
    out = np.empty((t1 - t0, *win.shape), "int16")
    c = cube.time_chunk
    blocks = [(max(t, t0), min(t + c, t1)) for t in range(t0 // c * c, t1, c)]

    def one(rng):
        a, b = rng
        out[a - t0 : b - t0] = cube.read_raw(a, b, win)

    for _ in _bounded_map(one, blocks, workers):
        pass
    return out
