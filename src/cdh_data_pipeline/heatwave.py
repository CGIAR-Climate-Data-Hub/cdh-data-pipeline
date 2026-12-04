"""Monthly heatwave indicators from daily temperature.

Pure numpy, like :mod:`cdh_data_pipeline.spei` and :mod:`cdh_data_pipeline.spi`.
The method follows the CGIAR LATAM heatwave script
(``Script_Historical_Heatwaves_LATAM.R``), with the baseline and percentiles of
the CDH datasets:

1. Per cell, one threshold for the whole year: the R type 7 quantile (linear
   interpolation between order statistics) of all daily values of the baseline
   years, for each percentile.
2. A day (or night) is warm when its value is strictly above the threshold.
3. Per calendar month: the number of warm days, and the spells of at least
   ``MIN_SPELL`` consecutive warm days *within the month* (a spell is cut at
   the month's end, as R's ``rle`` on each month's stack): their number, mean
   and maximum length. Months without a spell get 0, 0, 0.
4. A missing day is not warm and ends a spell; a cell-month without any valid
   day has no value.

The input is the raw int16 of the daily cube (tenths of a degree for
CHIRTS-ERA5). Thresholds are exact: with integer data, ``value > threshold``
is decided in integers (:func:`exceed_min`), so ties with the threshold, which
are common with 0.1 degree data, are never decided by rounding.
"""

from __future__ import annotations

import itertools

import numpy as np

PERCENTILES = (80, 85, 90)
MIN_SPELL = 3
BASELINE = (1991, 2020)
#: Cells per batch when ordering the baseline values (memory: 2 bytes x days x batch).
BATCH = 9000
#: Smallest warm value for a cell without a threshold: never reached by int16.
NEVER = np.iinfo(np.int16).max + 1

INDICATORS = ("exceed_days", "spell_count", "spell_mean", "spell_max")


# ------------------------------------------------------------ thresholds


def baseline_mask(dates, period: tuple[int, int]) -> np.ndarray:
    years = (
        np.asarray(dates, "datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    )
    return (years >= period[0]) & (years <= period[1])


def quantile7_x100(raw, fill: int, percentiles) -> np.ndarray:
    """R type 7 quantiles of each column of ``raw`` (D, ...), times 100, exactly.

    For a column with n valid values in ascending order x_1..x_n and a
    percentile p, R type 7 gives x_j + f (x_{j+1} - x_j) with
    j = floor((n - 1) p / 100) + 1 and f the fractional part. With p an integer,
    100 f is the integer ((n - 1) p) mod 100, so 100 x quantile is an integer
    and is returned exactly (int64). Columns without valid values give
    ``np.iinfo(int64).min``.
    """
    raw = np.asarray(raw)
    space = raw.shape[1:]
    x = raw.reshape(raw.shape[0], -1)
    out = np.full((len(percentiles), x.shape[1]), np.iinfo(np.int64).min, "int64")
    top = np.iinfo(raw.dtype).max
    for s in range(0, x.shape[1], BATCH):
        b = x[:, s : s + BATCH]
        ok = b != fill
        n = ok.sum(0)
        b = np.where(ok, b, top)  # missing values sort last
        for nv in np.unique(n[n > 0]):
            cols = np.flatnonzero(n == nv)
            pos = [divmod((int(nv) - 1) * p, 100) for p in percentiles]
            kth = sorted({j for j, _ in pos} | {min(j + 1, nv - 1) for j, _ in pos})
            part = np.partition(b[:, cols], kth, axis=0)
            for i, (j, f) in enumerate(pos):
                lo = part[j].astype("int64")
                hi = part[min(j + 1, nv - 1)].astype("int64")
                out[i, s + cols] = 100 * lo + f * (hi - lo)
    return out.reshape((len(percentiles), *space))


def thresholds(raw, fill: int, scale: float, dates, period, percentiles) -> np.ndarray:
    """Whole-year thresholds per percentile, physical units, float32 (P, ...).

    NaN where the baseline has no valid value.
    """
    idx = np.flatnonzero(baseline_mask(dates, period))
    raw = np.asarray(raw)
    if len(idx) and idx[-1] - idx[0] + 1 == len(idx):
        base = raw[idx[0] : idx[-1] + 1]  # a view: no copy of the daily stack
    else:
        base = raw[idx]
    q = quantile7_x100(base, fill, percentiles)
    out = q.astype("f8") * (scale / 100.0)
    out[q == np.iinfo(np.int64).min] = np.nan
    return out.astype("f4")


def exceed_min(threshold, scale: float) -> np.ndarray:
    """Smallest raw value strictly above each stored float32 ``threshold``.

    The stored threshold is a whole number of hundredths of a raw step (see
    :func:`quantile7_x100`), well inside float32 precision, so it is recovered
    exactly and ``raw > threshold`` becomes ``raw >= exceed_min``. Both the
    full build and ``update`` use this, so they agree bit for bit. NaN gives
    ``NEVER``.
    """
    t = np.asarray(threshold, "f8")
    ok = np.isfinite(t)
    x100 = np.rint(np.where(ok, t, 0.0) / scale * 100.0).astype("int64")
    return np.where(ok, x100 // 100 + 1, NEVER)


# --------------------------------------------------------------- spells


def month_starts(dates, months) -> np.ndarray:
    """Index of the first day of each month and of the day after the last one."""
    d = np.asarray(dates, "datetime64[D]")
    m = np.asarray(months, "datetime64[M]")
    edges = np.r_[m, m[-1] + np.timedelta64(1, "M")].astype("datetime64[D]")
    return np.searchsorted(d, edges)


def month_indices(raw, fill: int, kmin, min_spell: int = MIN_SPELL) -> dict:
    """Indicators of one month of days ``raw`` (D, ...) for each threshold.

    ``kmin`` (P, ...) is the smallest warm raw value (:func:`exceed_min`).
    Returns ``exceed_days``, ``spell_count``, ``spell_max`` (int16) and
    ``spell_total`` (days in spells), each (P, ...), and ``valid`` (...),
    whether the cell has any valid day in the month.
    """
    raw = np.asarray(raw)
    kmin = np.asarray(kmin)
    ok = raw != fill
    out = {k: [] for k in ("exceed_days", "spell_count", "spell_max", "spell_total")}
    for k in kmin:
        w = ok & (raw >= k)
        c = np.cumsum(w, axis=0, dtype="int16")
        run = c - np.maximum.accumulate(np.where(w, 0, c), axis=0)
        last = np.zeros((1, *w.shape[1:]), bool)  # the month's end cuts the spell
        ends = w & ~np.concatenate([w[1:], last])
        spell = np.where(ends & (run >= min_spell), run, 0)
        out["exceed_days"].append(w.sum(0, dtype="int16"))
        out["spell_count"].append((spell > 0).sum(0, dtype="int16"))
        out["spell_max"].append(spell.max(0))
        out["spell_total"].append(spell.sum(0, dtype="int16"))
    res = {k: np.stack(v) for k, v in out.items()}
    res["valid"] = ok.any(0)
    return res


def spell_mean_x10(total, count) -> np.ndarray:
    """Mean spell length in tenths of a day, rounded half to even; 0 without spells."""
    total = np.asarray(total)
    count = np.asarray(count)
    with np.errstate(all="ignore"):
        m = np.rint(10.0 * total / np.where(count > 0, count, 1))
    return np.where(count > 0, m, 0).astype("int32")


def monthly_indices(raw, fill: int, dates, months, kmin, min_spell=MIN_SPELL) -> dict:
    """Indicators for every month (M, P, ...) from daily ``raw`` (D, ...).

    Returns ``exceed_days``, ``spell_count``, ``spell_max`` (int16),
    ``spell_mean_x10`` (int32) and ``valid`` (M, ...).
    """
    raw = np.asarray(raw)
    kmin = np.asarray(kmin)
    edges = month_starts(dates, months)
    shape = (len(months), *kmin.shape)
    res = {
        k: np.zeros(shape, "int16")
        for k in ("exceed_days", "spell_count", "spell_max", "spell_total")
    }
    res["valid"] = np.zeros((len(months), *raw.shape[1:]), bool)
    for m, (a, b) in enumerate(itertools.pairwise(edges)):
        for k, v in month_indices(raw[a:b], fill, kmin, min_spell).items():
            res[k][m] = v
    res["spell_mean_x10"] = spell_mean_x10(res.pop("spell_total"), res["spell_count"])
    return res
