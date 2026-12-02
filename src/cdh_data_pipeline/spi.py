"""SPI (Standardized Precipitation Index) on monthly grids.

Pure numpy, like :mod:`cdh_data_pipeline.spei`, whose monthly accumulation,
window sums and calibration helpers it reuses.

Method (McKee et al. 1993; gamma fitted as in R SPEI ``spi()``, zeros as in
Stagge et al. 2015):

1. Daily precipitation summed to calendar months (a month with any missing day
   is missing), then over ``window`` months; the label is the last month.
2. For each cell and calendar month, the window sums of the calibration years
   are split into zeros and non-zero values. A two-parameter gamma
   distribution G is fitted to the non-zero values by unbiased
   probability-weighted moments -> L-moments, with Hosking's rational
   approximation for the shape (``lmom::pelgam``, as R SPEI uses).
3. Zeros follow the centre-of-mass rule of Stagge et al. (2015), as
   implemented by its authors in the R package SCI (``fitSCI`` /
   ``transformSCI`` with ``p0.center.mass = TRUE``)::

       p0   = n0 / (n + 1)
       H(x) = p0 + (1 - p0) * G(x)          x > 0
       H(0) = (n0 + 1) / (2 * (n + 1))

   with n the number of calibration values and n0 the number of zeros among
   them. A zero month therefore always gets a finite, below-median index.
4. SPI = standard normal quantile of H, clipped to [-3, 3].

Each calendar month of each cell gets a status code (``STATUS``): no value
when the calibration sample is too small, has too few non-zero values or the
fit fails; a value flagged as low confidence when the zero share p0 is above
``P0_HIGH``.
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammainc, gammaincinv, ndtri

from cdh_data_pipeline.spei import (
    MIN_CALIB,
    SPEI_CLIP,
    calendar_month,
    calibration_mask,
    rolling_sum,
)

#: Fewer non-zero calibration values than this for a calendar month: no index.
MIN_NONZERO = 10
#: Zero share above this: index kept but flagged as low confidence.
P0_HIGH = 0.5
SPI_CLIP = SPEI_CLIP

#: Status codes per cell and calendar month (int8; -1 = no data at all).
STATUS = {
    0: "fitted",
    1: "high zero share (p0 > 0.5): value kept, low confidence",
    2: "fewer than 20 calibration values: no value",
    3: "fewer than 10 non-zero calibration values: no value",
    4: "gamma fit failed (invalid L-moments): no value",
}
NO_DATA = -1
#: Codes that leave the index missing.
NO_VALUE = (2, 3, 4)

#: Parameters per calendar month, in this order on axis 1 of ``fit_params``.
PARAMS = ("alpha", "beta", "p0", "n")


# ------------------------------------------------------------- gamma


def pwm_lmoments(x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First two L-moments of the finite values of ``x`` along axis 0.

    Unbiased probability-weighted moments b0, b1 (Hosking 1990; R
    ``TLMoments::PWM``) on each column's own sample: NaN marks a value that is
    not part of the sample. Returns ``(l1, l2, n)``.
    """
    x = np.asarray(x, "f8")
    ok = np.isfinite(x)
    n = ok.sum(0)
    xs = np.sort(np.where(ok, x, np.inf), axis=0)  # sample first, ascending
    xs = np.where(np.isfinite(xs), xs, 0.0)
    j = np.arange(x.shape[0], dtype="f8").reshape((-1,) + (1,) * (x.ndim - 1))
    with np.errstate(all="ignore"):
        b0 = xs.sum(0) / n
        b1 = (xs * j).sum(0) / (n * (n - 1))
    return b0, 2 * b1 - b0, n


def gam_from_lmoments(l1, l2) -> tuple[np.ndarray, np.ndarray]:
    """Gamma shape and scale from L-moments (Hosking's PELGAM; ``lmom::pelgam``).

    NaN unless 0 < l2 < l1.
    """
    l1 = np.asarray(l1, "f8")
    l2 = np.asarray(l2, "f8")
    with np.errstate(all="ignore"):
        cv = l2 / l1
        t = np.where(cv >= 0.5, 1 - cv, np.pi * cv**2)
        high = t * (0.7213 - 0.5947 * t) / (1 - 2.1817 * t + 1.2113 * t**2)
        low = (1 - 0.308 * t) / (t * (1 - 0.05812 * t + 0.01765 * t**2))
        alpha = np.where(cv >= 0.5, high, low)
        beta = l1 / alpha
    bad = ~((l2 > 0) & (l2 < l1))
    return np.where(bad, np.nan, alpha), np.where(bad, np.nan, beta)


def gam_cdf(x, alpha, beta) -> np.ndarray:
    """Gamma F(x); 0 for x <= 0; NaN where x or a parameter is missing."""
    with np.errstate(all="ignore"):
        f = gammainc(alpha, np.maximum(np.asarray(x, "f8"), 0) / beta)
    return np.where(np.isfinite(np.asarray(x, "f8") + alpha + beta), f, np.nan)


def gam_quantile(f, alpha, beta) -> np.ndarray:
    """Inverse of :func:`gam_cdf`. Used by tests."""
    return gammaincinv(alpha, f) * beta


# -------------------------------------------------------------- SPI


def fit_params(
    tot,
    months,
    period: tuple[int, int],
    min_calib: int = MIN_CALIB,
    min_nonzero: int = MIN_NONZERO,
) -> tuple[np.ndarray, np.ndarray]:
    """Fitted parameters and status per calendar month and cell.

    Parameters
    ----------
    tot
        Window sums of precipitation, shape (M, ...), months on axis 0.
    months
        ``datetime64[M]`` label of each row of ``tot``.
    period
        Calibration years, inclusive, e.g. (1991, 2020).

    Returns
    -------
    params : ndarray, shape (12, 4, ...)
        Index 0 is January; axis 1 is ``PARAMS`` = (alpha, beta, p0, n): gamma
        shape and scale of the non-zero values, zero share n0 / (n + 1) and the
        number of calibration values. alpha and beta are NaN where there is no
        value; p0 and n are kept wherever the sample has data.
    status : ndarray of int8, shape (12, ...)
        ``STATUS`` code, or ``NO_DATA`` where the calibration sample is empty.
    """
    tot = np.asarray(tot, "f8")
    cal = calibration_mask(months, period)
    cm = calendar_month(months)
    space = tot.shape[1:]
    params = np.full((12, len(PARAMS)) + space, np.nan)
    status = np.full((12,) + space, NO_DATA, "int8")
    for m in range(1, 13):
        x = tot[(cm == m) & cal]
        ok = np.isfinite(x)
        n = ok.sum(0)
        n0 = (ok & (x <= 0)).sum(0)
        nz = n - n0
        l1, l2, _ = pwm_lmoments(np.where(ok & (x > 0), x, np.nan))
        alpha, beta = gam_from_lmoments(l1, l2)
        st = np.where(n == 0, NO_DATA, 0)
        st = np.where((n > 0) & (n0 / (n + 1) > P0_HIGH), 1, st)
        st = np.where((st >= 0) & ~np.isfinite(alpha), 4, st)
        st = np.where((n > 0) & (nz < min_nonzero), 3, st)
        st = np.where((n > 0) & (n < min_calib), 2, st)
        status[m - 1] = st
        keep = (st == 0) | (st == 1)
        with np.errstate(all="ignore"):
            params[m - 1, 0] = np.where(keep, alpha, np.nan)
            params[m - 1, 1] = np.where(keep, beta, np.nan)
            params[m - 1, 2] = np.where(n > 0, n0 / (n + 1), np.nan)
            params[m - 1, 3] = np.where(n > 0, n, np.nan)
    return params, status


def spi_from_params(tot, months, params) -> np.ndarray:
    """SPI of window sums ``tot`` (M, ...) with ``params`` (12, 4, ...).

    Clipped to [-3, 3]; NaN where the window sum or the fit is missing.
    """
    tot = np.asarray(tot, "f8")
    p = np.asarray(params, "f8")[calendar_month(months) - 1]  # (M, 4, ...)
    alpha, beta, p0, n = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    n0 = np.rint(p0 * (n + 1))
    h = np.where(
        tot > 0,
        p0 + (1 - p0) * gam_cdf(tot, alpha, beta),
        (n0 + 1) / (2 * (n + 1)),
    )
    with np.errstate(all="ignore"):
        out = ndtri(h)  # the standard normal quantile (norm.ppf without its checks)
    out = np.clip(out, -SPI_CLIP, SPI_CLIP)
    out[~(np.isfinite(tot) & np.isfinite(alpha + beta))] = np.nan
    return out


def spi(
    precip,
    months,
    window: int,
    period: tuple[int, int],
    min_calib: int = MIN_CALIB,
    min_nonzero: int = MIN_NONZERO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SPI of monthly precipitation (M, ...), all months on axis 0.

    Returns ``(values, params, status)``; the first ``window - 1`` months are
    NaN.
    """
    tot = rolling_sum(precip, window)
    params, status = fit_params(tot, months, period, min_calib, min_nonzero)
    return spi_from_params(tot, months, params), params, status
