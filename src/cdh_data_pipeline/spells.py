"""Monthly dry and wet spell indicators from daily precipitation.

Pure numpy, like :mod:`cdh_data_pipeline.heatwave`. Day definitions are those
of the ETCCDI indices (CDD, CWD, R1mm):

1. A day is wet when precipitation is at least 1 mm and dry when it is below
   1 mm. The input is the raw int16 of the daily cube (CHIRPS v3: 0.1 mm), and
   the test is made on those integers (:func:`wet_min_raw`), so it is exact.
2. Per calendar month and per kind (dry, wet): the number of days; the runs of
   consecutive days *within the month* (a run is cut at the month's end, so
   each month uses only its own days); for each minimum length L, the number
   of runs of at least L days and their mean length; and the longest run of
   any length.
3. A cell-month with any missing day has no value, for both kinds.

Months without a spell of the length get count 0 and mean 0; months without a
dry (wet) day get max 0.
"""

from __future__ import annotations

import itertools

import numpy as np

from cdh_data_pipeline.heatwave import month_starts, spell_mean_x10

KINDS = ("dry", "wet")
#: Minimum spell length of the published datasets.
SPELL_LENGTHS = (5,)
#: A day is wet from this amount on (mm); below it, dry.
WET_DAY_MM = 1.0


def wet_min_raw(scale: float, threshold: float = WET_DAY_MM) -> int:
    """Smallest raw value of a wet day: ``raw * scale >= threshold``.

    The threshold must be a whole number of raw steps (1 mm = 10 x 0.1 mm), so
    that the test on the integers is the test on the values.
    """
    k = threshold / scale
    if abs(k - round(k)) > 1e-6:
        raise ValueError(f"{threshold} is not a whole number of steps of {scale}")
    return round(k)


def month_runs(flag, lengths) -> dict:
    """Indicators of one month of daily flags ``flag`` (D, ...), bool.

    Returns ``days``, ``max`` and, per length L, ``count_L`` and
    ``total_L`` (days in runs of at least L), each int16 (...).
    """
    flag = np.asarray(flag, bool)
    c = np.cumsum(flag, axis=0, dtype="int16")
    run = c - np.maximum.accumulate(np.where(flag, 0, c), axis=0)
    last = np.zeros((1, *flag.shape[1:]), bool)  # the month's end cuts the run
    ends = flag & ~np.concatenate([flag[1:], last])
    length = np.where(ends, run, 0)  # each run's length, on its last day
    out = {
        "days": flag.sum(0, dtype="int16"),
        "max": length.max(0).astype("int16"),
    }
    for n in lengths:
        sp = length >= n
        out[f"count_{n}"] = sp.sum(0, dtype="int16")
        out[f"total_{n}"] = np.where(sp, length, 0).sum(0, dtype="int16")
    return out


def monthly_spells(
    raw, fill: int, dates, months, wet_min: int, lengths=SPELL_LENGTHS, kinds=KINDS
) -> dict:
    """Indicators for every month from daily ``raw`` (D, ...).

    Returns ``{"valid": (M, ...) bool, kind: {name: (M, ...)}}`` with, per kind,
    ``days``, ``max`` and ``count_L`` (int16) and ``mean_x10_L``
    (int32, tenths of a day). ``valid`` is False for a cell-month with any
    missing day; the values there are meaningless.
    """
    raw = np.asarray(raw)
    edges = month_starts(dates, months)
    if np.any(np.diff(edges) == 0):
        raise ValueError("a month has no days in the input")
    space = raw.shape[1:]
    shape = (len(months), *space)
    keys = ["days", "max"] + [f"{k}_{n}" for n in lengths for k in ("count", "total")]
    res = {k: {key: np.zeros(shape, "int16") for key in keys} for k in kinds}
    valid = np.zeros(shape, bool)
    for m, (a, b) in enumerate(itertools.pairwise(edges)):
        r = raw[a:b]
        valid[m] = (r != fill).all(0)
        wet = r >= wet_min
        for k in kinds:
            for key, v in month_runs(~wet if k == "dry" else wet, lengths).items():
                res[k][key][m] = v
    for k in kinds:
        for n in lengths:
            total = res[k].pop(f"total_{n}")
            res[k][f"mean_x10_{n}"] = spell_mean_x10(total, res[k][f"count_{n}"])
    res["valid"] = valid
    return res
