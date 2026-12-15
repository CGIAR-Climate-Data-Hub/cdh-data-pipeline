"""Monthly cold and frost indicators from daily Tmin, and their Zarr layout.

The indicators reuse :mod:`cdh_data_pipeline.heatwave`: on the negated daily
values, ``tmin < t`` is ``-tmin > -t``, so the warm-day and spell code counts
cold days and frost days unchanged (strict comparison, ties never cold;
spells of at least 3 days cut at the month's end; a missing day is not cold
and ends a spell; a cell-month without any valid day has no value).

Coordinates, tiles, chunks and encodings are those of the heatwave cubes
(:mod:`cdh_data_pipeline.heatwave_cube`). Per percentile NN:

``tmin_cold_days_pNN``         uint8   days with Tmin below the threshold
``tmin_cold_spell_count_pNN``  uint8   spells of at least 3 cold days
``tmin_cold_spell_mean_pNN``   uint16  mean spell length, scale 0.1 day
``tmin_cold_spell_max_pNN``    uint8   longest spell
``tmin_threshold_pNN``         float32 whole-year threshold (lat, lon)

and, with 0 degC as the threshold, ``frost_days``, ``frost_spell_count``,
``frost_spell_mean``, ``frost_spell_max``; ``tnn`` (int16, scale 0.1 degC) is
the month's lowest Tmin.
"""

from __future__ import annotations

import itertools

import numpy as np
import zarr

from cdh_data_pipeline import heatwave as H
from cdh_data_pipeline import heatwave_cube as Q
from cdh_data_pipeline.daily_cube import GridSpec
from cdh_data_pipeline.spei_cube import TIME_CHUNK, _chunks, create_coords, new_array

PERCENTILES = (10, 15, 20)
VAR = "tmin"
U8_FILL = Q.U8_FILL
U16_FILL = Q.U16_FILL
TNN_FILL = np.iinfo(np.int16).min
TNN_SCALE = 0.1

#: Heatwave indicator -> cold name (``tmin_<name>_pNN``) and frost name.
COLD_NAMES = {
    "exceed_days": "cold_days",
    "spell_count": "cold_spell_count",
    "spell_mean": "cold_spell_mean",
    "spell_max": "cold_spell_max",
}
FROST_NAMES = {
    "exceed_days": "frost_days",
    "spell_count": "frost_spell_count",
    "spell_mean": "frost_spell_mean",
    "spell_max": "frost_spell_max",
}

#: Indicator -> long name; ``{cond}`` is "Tmin below the p10 threshold" or
#: "Tmin below 0 degC". dtype, fill and units are those of the heatwave arrays.
LONG_NAMES = {
    "exceed_days": "number of days with {cond} in the month",
    "spell_count": "number of spells of at least {min_spell} consecutive days with "
    "{cond}, within the month",
    "spell_mean": "mean length of the spells within the month (0 without a spell)",
    "spell_max": "length in days of the longest spell with {cond} within the month "
    "(0 without a spell)",
}


def name(ind: str, p: int | None = None) -> str:
    """``tmin_cold_days_p10``, ``tmin_threshold_p20``, ``frost_days``, ``tnn``."""
    if ind == "tnn":
        return "tnn"
    if p is None:
        return FROST_NAMES[ind]
    if ind == "threshold":
        return Q.name(VAR, "threshold", p)
    return Q.name(VAR, COLD_NAMES[ind], p)


def indicator_attrs(
    ind: str, p: int | None, var_attrs: dict, min_spell: int = H.MIN_SPELL
) -> dict:
    """Attributes of the cold (``p``) or frost (``p`` None) indicator ``ind``."""
    _, fill, attrs = Q.INDICATOR_ARRAYS[ind]
    cond = f"Tmin below the p{p} threshold" if p is not None else "Tmin below 0 degC"
    out = {
        **attrs,
        "long_name": LONG_NAMES[ind].format(cond=cond, min_spell=min_spell),
        "_FillValue": fill,
        "grid_mapping": "spatial_ref",
    }
    if p is not None:
        out.update(percentile=p, threshold=name("threshold", p))
    else:
        out["threshold_degC"] = 0.0
    return {**out, **var_attrs.get(name(ind, p), {})}


def tnn_attrs(var_attrs: dict) -> dict:
    return {
        "long_name": "lowest daily minimum temperature of the month (TNn)",
        "units": "degC",
        "scale_factor": TNN_SCALE,
        "add_offset": 0.0,
        "_FillValue": TNN_FILL,
        "grid_mapping": "spatial_ref",
        **var_attrs.get("tnn", {}),
    }


def array_specs(percentiles, var_attrs: dict, min_spell: int = H.MIN_SPELL):
    """(name, shape kind, dtype, fill, attributes) of every array, in a fixed order.

    Shape kind is ``"map"`` (lat, lon) or ``"cube"`` (time, lat, lon).
    """
    out = []
    for p in percentiles:
        th = name("threshold", p)
        out.append(
            (
                th,
                "map",
                "float32",
                np.nan,
                {"grid_mapping": "spatial_ref", **var_attrs.get(th, {})},
            )
        )
        for ind, (dtype, fill, _) in Q.INDICATOR_ARRAYS.items():
            out.append(
                (
                    name(ind, p),
                    "cube",
                    dtype,
                    fill,
                    indicator_attrs(ind, p, var_attrs, min_spell),
                )
            )
    for ind, (dtype, fill, _) in Q.INDICATOR_ARRAYS.items():
        out.append(
            (
                name(ind),
                "cube",
                dtype,
                fill,
                indicator_attrs(ind, None, var_attrs, min_spell),
            )
        )
    out.append(("tnn", "cube", "int16", TNN_FILL, tnn_attrs(var_attrs)))
    return out


def create_store(
    url_or_store,
    grid: GridSpec,
    months,
    percentiles,
    root_attrs: dict,
    var_attrs: dict,
    min_spell: int = H.MIN_SPELL,
):
    """Create the empty cube (or add the arrays of a new percentile); arrays
    already present are left alone."""
    root = zarr.open_group(url_or_store, mode="a")
    root.attrs.update(root_attrs)
    create_coords(root, grid, months, "calendar month bounds", month_axis=False)
    cy, cx = _chunks(grid)
    space = (grid.height, grid.width)
    for nm, kind, dtype, fill, attrs in array_specs(percentiles, var_attrs, min_spell):
        if kind == "map":
            new_array(root, nm, space, (cy, cx), dtype, ("lat", "lon"), fill, attrs)
        else:
            new_array(
                root,
                nm,
                (len(months), *space),
                (TIME_CHUNK, cy, cx),
                dtype,
                ("time", "lat", "lon"),
                fill,
                attrs,
            )
    return root


def refresh_indicator_attrs(
    root, percentiles, var_attrs: dict, min_spell: int = H.MIN_SPELL
) -> list[str]:
    """Bring the array attributes of an existing store to the current ones.

    Only the arrays' metadata (``zarr.json``) is rewritten, never a chunk; the
    caller re-consolidates. Returns the arrays changed.
    """
    changed = []
    for nm, _, _, _, want in array_specs(percentiles, var_attrs, min_spell):
        arr = root[nm]
        diff = {k: v for k, v in want.items() if arr.attrs.get(k) != v}
        if diff:
            arr.attrs.update(diff)
            changed.append(nm)
    return changed


# ------------------------------------------------------------- indicators


def neg_fill(fill: int) -> int:
    """The fill value of the negated int16 record (``-fill`` with int16 wrap)."""
    return int(np.negative(np.int16(fill)))


def cold_kmin(th, scale: float) -> np.ndarray:
    """Smallest negated raw value that is cold: ``tmin < th`` is
    ``-raw >= cold_kmin``. NaN gives ``heatwave.NEVER`` (never cold)."""
    return H.exceed_min(-np.asarray(th, "f8"), scale)


def frost_kmin(space) -> np.ndarray:
    """``tmin < 0`` is ``-raw >= 1`` (raw is an integer)."""
    return np.ones((1, *space), "int64")


def monthly_tnn(neg, nfill: int, dates, months) -> np.ndarray:
    """Lowest raw Tmin of each month from the negated record (M, ...), int16;
    ``TNN_FILL`` where the month has no valid day."""
    edges = H.month_starts(dates, months)
    out = np.full((len(months), *neg.shape[1:]), TNN_FILL, "int16")
    low = np.iinfo(np.int16).min
    for m, (a, b) in enumerate(itertools.pairwise(edges)):
        r = neg[a:b]
        ok = r != nfill
        mx = np.where(ok, r, low).max(0).astype("int32")
        out[m] = np.where(ok.any(0), -mx, TNN_FILL)
    return out


def monthly_cold(
    neg, nfill: int, dates, months, th, scale: float, min_spell=H.MIN_SPELL
):
    """Cold (one per threshold in ``th``, P x ...) and frost indicators.

    ``neg`` is the negated raw record (D, ...). Returns the
    :func:`heatwave.monthly_indices` output with P + 1 thresholds, the last
    being 0 degC, plus ``tnn``.
    """
    kmin = np.concatenate([cold_kmin(th, scale), frost_kmin(neg.shape[1:])])
    res = H.monthly_indices(neg, nfill, dates, months, kmin, min_spell)
    res["tnn"] = monthly_tnn(neg, nfill, dates, months)
    return res


def encode(res: dict, th, percentiles) -> dict[str, np.ndarray]:
    """``monthly_cold`` output as the stored arrays, by name. Cold indicators
    have no value where the cell has no threshold; frost and ``tnn`` only need a
    valid day."""
    th = np.asarray(th)
    out = {}
    for i, p in enumerate(percentiles):
        r = {**res, "valid": res["valid"] & np.isfinite(th[i])}
        for ind, a in Q.encode(r, i).items():
            out[name(ind, p)] = a
    for ind, a in Q.encode(res, len(percentiles)).items():
        out[name(ind)] = a
    out["tnn"] = np.where(res["valid"], res["tnn"], TNN_FILL).astype("int16")
    return out
