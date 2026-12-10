"""Zarr layout of the monthly dry and wet spell cubes (one store per kind).

Coordinates, tiles, chunks and encodings are those of the SPEI, SPI and
heatwave cubes (:mod:`cdh_data_pipeline.spei_cube`), so the stores line up cell
for cell and chunk for chunk. With ``k`` the kind (``dry`` or ``wet``) and L a
minimum spell length:

``{k}_days``               uint8   dry (wet) days in the month
``{k}_spell_count_dL``     uint8   spells of at least L days within the month
``{k}_spell_mean_dL``      uint16  their mean length, scale 0.1 day
``{k}_spell_max``          uint8   longest run of any length within the month
"""

from __future__ import annotations

import numpy as np
import zarr

from cdh_data_pipeline.daily_cube import GridSpec
from cdh_data_pipeline.spei_cube import TIME_CHUNK, _chunks, create_coords, new_array

U8_FILL = 255
U16_FILL = 65535
MEAN_SCALE = 0.1

#: Day wording per kind, for the attributes.
DAY = {
    "dry": "dry days (precipitation below 1 mm)",
    "wet": "wet days (precipitation of 1 mm or more)",
}

#: Indicator -> (per length, dtype, fill, attributes). ``{day}`` is the day
#: definition, ``{k}`` the kind, ``{n}`` the length. Counts have units "1", not
#: "days": xarray decodes a variable in "days" as a time duration.
INDICATOR_ARRAYS = {
    "days": (
        False,
        "uint8",
        U8_FILL,
        {"long_name": "number of {day} in the month", "units": "1"},
    ),
    "spell_count": (
        True,
        "uint8",
        U8_FILL,
        {
            "long_name": "number of {k} spells of at least {n} consecutive {k} days "
            "within the month",
            "units": "1",
        },
    ),
    "spell_mean": (
        True,
        "uint16",
        U16_FILL,
        {
            "long_name": "mean length of the {k} spells of at least {n} days within "
            "the month (0 without such a spell)",
            "units": "days",
            "scale_factor": MEAN_SCALE,
            "add_offset": 0.0,
        },
    ),
    "spell_max": (
        False,
        "uint8",
        U8_FILL,
        {
            "long_name": "length in days of the longest run of consecutive {k} days "
            "within the month (any length; 0 without a {k} day)",
            "units": "1",
        },
    ),
}


def name(kind: str, ind: str, n: int | None = None) -> str:
    """``dry_days``, ``wet_spell_count_d5``, ``dry_spell_max``, ..."""
    if ind == "days":
        return f"{kind}_days"
    if INDICATOR_ARRAYS[ind][0]:
        return f"{kind}_{ind}_d{n}"
    return f"{kind}_{ind}"


def array_names(kind: str, lengths) -> list[tuple[str, str, int | None]]:
    """(name, indicator, length) of every indicator array, in a fixed order."""
    out = []
    for ind, (per_length, *_) in INDICATOR_ARRAYS.items():
        for n in lengths if per_length else (None,):
            out.append((name(kind, ind, n), ind, n))
    return out


def indicator_attrs(kind: str, ind: str, n, var_attrs: dict) -> dict:
    """Attributes of the indicator array ``ind`` (length ``n`` if it has one)."""
    per_length, _, fill, attrs = INDICATOR_ARRAYS[ind]
    nm = name(kind, ind, n)
    fmt = {"day": DAY[kind], "k": kind, "n": n}
    return {
        **{k: v.format(**fmt) if isinstance(v, str) else v for k, v in attrs.items()},
        "_FillValue": fill,
        "grid_mapping": "spatial_ref",
        **({"min_spell_length": n} if per_length else {}),
        **var_attrs.get(nm, {}),
    }


def create_store(
    url_or_store,
    grid: GridSpec,
    months,
    kind: str,
    lengths,
    root_attrs: dict,
    var_attrs: dict,
):
    """Create the empty cube (or add the arrays of a new length); arrays already
    present are left alone."""
    root = zarr.open_group(url_or_store, mode="a")
    root.attrs.update(root_attrs)
    create_coords(root, grid, months, "calendar month bounds", month_axis=False)
    cy, cx = _chunks(grid)
    for nm, ind, n in array_names(kind, lengths):
        _, dtype, fill, _ = INDICATOR_ARRAYS[ind]
        new_array(
            root,
            nm,
            (len(months), grid.height, grid.width),
            (TIME_CHUNK, cy, cx),
            dtype,
            ("time", "lat", "lon"),
            fill,
            indicator_attrs(kind, ind, n, var_attrs),
        )
    return root


def refresh_indicator_attrs(root, kind: str, lengths, var_attrs: dict) -> list[str]:
    """Bring the indicator attributes of an existing store to the current ones.

    Only the arrays' metadata (``zarr.json``) is rewritten, never a chunk; the
    caller re-consolidates. Returns the arrays changed.
    """
    changed = []
    for nm, ind, n in array_names(kind, lengths):
        arr = root[nm]
        want = indicator_attrs(kind, ind, n, var_attrs)
        diff = {k: v for k, v in want.items() if arr.attrs.get(k) != v}
        if diff:
            arr.attrs.update(diff)
            changed.append(nm)
    return changed


def encode(res: dict, kind: str, lengths) -> dict[str, np.ndarray]:
    """``spells.monthly_spells`` output for one kind as the stored arrays."""
    valid = res["valid"]
    r = res[kind]

    def u8(a):
        return np.where(valid, a, U8_FILL).astype("uint8")

    out = {
        name(kind, "days"): u8(r["days"]),
        name(kind, "spell_max"): u8(r["max"]),
    }
    for n in lengths:
        out[name(kind, "spell_count", n)] = u8(r[f"count_{n}"])
        out[name(kind, "spell_mean", n)] = np.where(
            valid, r[f"mean_x10_{n}"], U16_FILL
        ).astype("uint16")
    return out
