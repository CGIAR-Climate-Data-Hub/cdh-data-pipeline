"""Monthly SPI on the CHIRPS v3 0.05 deg grid (60 N - 60 S) -> Zarr cube.

Run from the repo root: uv run --env-file .env recipes/spi.py
A bare run does the whole build and can be stopped and started again: every
tile is recorded in ``tiles.json`` when it is finished. Individual steps:

    uv run recipes/spi.py inspect          # pin the CHIRPS revision, find the months
    uv run recipes/spi.py monthly_inputs   # daily CHIRPS -> monthly precip
    uv run recipes/spi.py spi              # fit and transform, per window
    uv run recipes/spi.py verify
    uv run recipes/spi.py update           # new and recent months (never in a bare run)
    uv run recipes/spi.py publish_plan     # what publish would send (never in a bare run)
    uv run recipes/spi.py publish

Method: see :mod:`cdh_data_pipeline.spi`. Gamma distribution fitted per cell
and calendar month to the non-zero window sums of 1991-2020 by unbiased
probability-weighted moments; zeros by the centre-of-mass rule of Stagge et
al. (2015), as implemented in the SCI R package 1.0-3 (same authors).

Settings come from environment variables:

``SPI_OUTPUT``     folder for the store and its sidecars.
``SPI_BBOX``       ``W,S,E,N`` to build only part of the grid (pilots).
``SPI_WINDOWS``    comma-separated windows in months, default ``1,...,12``.
                   Windows already in the store are always kept.
``SPI_THROUGH``    ``YYYY-MM``: last month to build (default: the latest month
                   complete in CHIRPS).
``SPI_CHIRPS_REVISION``  CHIRPS repo revision for ``inspect`` (default: the
                   current one). ``update`` always moves to the current one.
``SPI_WORKERS``    parallel reads (default 8).
``SPI_HF_REPO``    Hugging Face dataset repo (default ``CGIAR-CDH/<dataset>``).
"""

import json
import os
import subprocess
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np
import zarr

from cdh_data_pipeline import GridSpec, hf, log, run, write_json
from cdh_data_pipeline import spei_cube as C
from cdh_data_pipeline import spi as P
from cdh_data_pipeline import spi_cube as Q
from cdh_data_pipeline.spei import complete_months

DATASET = "spi-chirps-v3-monthly"
OUTPUT = os.environ.get("SPI_OUTPUT", f"output/{DATASET}")
STORE_NAME = f"{DATASET}.zarr"
URL = f"{OUTPUT}/{STORE_NAME}"
INPUTS = f"{OUTPUT}/inputs.json"
TILE_LOG = f"{OUTPUT}/tiles.json"

BBOX = (
    tuple(float(v) for v in os.environ["SPI_BBOX"].split(","))
    if os.environ.get("SPI_BBOX")
    else None
)
#: Windows asked for in this run; ``_windows()`` adds those already in the store.
REQUESTED_WINDOWS = tuple(
    int(w)
    for w in os.environ.get("SPI_WINDOWS", ",".join(map(str, range(1, 13)))).split(",")
)
THROUGH = os.environ.get("SPI_THROUGH")
CHIRPS_REVISION = os.environ.get("SPI_CHIRPS_REVISION")
WORKERS = int(os.environ.get("SPI_WORKERS", "8"))

#: WMO climatological standard normal; same as the SPEI cube.
CALIBRATION = (1991, 2020)
#: Months recomputed by ``update`` behind the last one, because CHIRPS revises
#: its latest months after first release.
RECOMPUTE_MONTHS = 6

CHIRPS_REPO = "aaguilar90/chirps-v3-daily-rnl"
CHIRPS_STORE = "chirps-v3-daily-rnl.zarr"
CHIRPS_GRID = GridSpec(height=2400, width=7200, res=0.05, north=60.0, nodata=-9999.0)

HF_REPO = os.environ.get("SPI_HF_REPO", f"CGIAR-CDH/{DATASET}")
HF_SIDECARS = ("README.md", "sources.json", "inputs.json", f"{DATASET}.yaml")

DISTRIBUTION = (
    "two-parameter gamma fitted to the non-zero window sums; zeros by the "
    "centre-of-mass rule of Stagge et al. (2015), as implemented in the SCI R "
    "package 1.0-3 (same authors)"
)
FITTING = "unbiased probability-weighted moments (L-moments), Hosking 1990"
ZERO_RULE = (
    "p0 = n0 / (n + 1); H(x) = p0 + (1 - p0) G(x) for x > 0; "
    "H(0) = (n0 + 1) / (2 (n + 1))"
)

#: Credit and terms of CHIRPS v3 for the card's Attribution section and the
#: CDH record (CHC page https://chc.ucsb.edu/data/chirps3, "Data Citation").
CHIRPS_ATTRIBUTION = (
    "CHIRPS v3 precipitation by the Climate Hazards Center, UC Santa Barbara, "
    "licensed under CC BY 4.0 (https://chc.ucsb.edu/data/chirps3)"
)

#: (use, reason) shown under "Not suitable for" in the card and written to
#: ``cdh.usage.not_recommended_for`` in the CDH record.
NOT_SUITABLE = [
    (
        "Sub-monthly drought analysis",
        "the index is built from monthly sums",
    ),
    (
        "Field-level or station-level analysis",
        (
            "cells are 0.05 degree (about 5.5 km) and CHIRPS blends satellite and "
            "station data"
        ),
    ),
    (
        "Drought driven by evaporative demand (heat, wind, humidity)",
        "SPI uses precipitation only; use an SPEI product",
    ),
    (
        "Cell-months without a value or flagged in `spi_NN_status`",
        (
            "too few rain events in 1991-2020 to fit a distribution, or a zero "
            "share above 0.5"
        ),
    ),
]
CHIRPS_CITATION = """\
* Climate Hazards Center Infrared Precipitation with Stations version 3
  (CHIRPS3) Data Repository (2025). doi:10.15780/G2JQ0P. Data accessed on
  {accessed}.
* Funk, C., Peterson, P., Harrison, L., Saldivar, R., Landsfeld, M., Pedreros,
  D., Shukla, S., Fink, A. H., Davenport, F., Peterson, S., Turner, W., Sonnier,
  A., Budde, M., Tabor, K., Verdin, J., Hauzaree, N. D., Naim, M., Alaso, D. &
  Husak, G. (2026). The Climate Hazards Center Infrared Precipitation with
  Stations, Version 3. Sci. Data 13, 718. doi:10.1038/s41597-026-07096-4
"""
#: Organisation that produces, licenses and maintains the dataset.
PRODUCER = "Alliance of Bioversity International and CIAT"
#: CDH record ``version``: a counter, since the dataset has no source version.
#: Raise it for a new release (e.g. a refit), not for monthly updates.
RECORD_VERSION = "1"
CDH_STANDARD = "v0.4.1"
CDH_BASE = (
    f"https://cgiar-climate-data-hub.github.io/cdh-metadata-standard/{CDH_STANDARD}"
)
MONTH_ABBR = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]  # fmt: skip


# ------------------------------------------------------------- helpers


def _area():
    """Target grid of this run and its place in the global CHIRPS grid."""
    if BBOX is None:
        return CHIRPS_GRID, C.Window(0, CHIRPS_GRID.height, 0, CHIRPS_GRID.width)
    return C.subgrid(CHIRPS_GRID, BBOX)


@cache
def _windows() -> tuple[int, ...]:
    """``SPI_WINDOWS`` plus the windows already in the store, sorted.

    A window once built is never dropped by leaving it out of ``SPI_WINDOWS``:
    otherwise ``update`` would leave it stale and the card would omit it.
    """
    try:
        stored = zarr.open_group(C.cube_store_url(URL), mode="r").attrs.get(
            "spi_windows", []
        )
    except FileNotFoundError:
        stored = []
    stored = tuple(int(w) for w in stored)
    windows = tuple(sorted({*REQUESTED_WINDOWS, *stored}))
    from_store = sorted(set(stored) - set(REQUESTED_WINDOWS))
    log.info(
        "windows %s (SPI_WINDOWS %s, in the store %s)",
        list(windows),
        list(REQUESTED_WINDOWS),
        list(stored),
    )
    if from_store:
        log.warning(
            "SPI_WINDOWS leaves out window(s) %s that the store already has; "
            "keeping them",
            from_store,
        )
    return windows


def _inputs() -> dict:
    if not Path(INPUTS).exists():
        raise SystemExit(f"{INPUTS} missing: run the inspect step first")
    return json.loads(Path(INPUTS).read_text())


def _months(pins: dict) -> np.ndarray:
    first, last = pins["months"]
    return np.arange(
        np.datetime64(first, "M"), np.datetime64(last, "M") + np.timedelta64(1, "M")
    )


def _open(pins: dict) -> C.DailyCube:
    return C.DailyCube(C.open_http_group(pins["chirps"]["url"]), "precip", CHIRPS_GRID)


def _resolve_inputs(revision: str | None = None) -> dict:
    """Pin CHIRPS to ``revision`` (default: the current one); find the months."""
    rev = revision or C.hf_revision(CHIRPS_REPO)
    url = C.hf_store_url(CHIRPS_REPO, rev, CHIRPS_STORE)
    p = C.DailyCube(C.open_http_group(url), "precip", CHIRPS_GRID)
    months = complete_months(p.dates)
    if THROUGH:
        months = months[months <= np.datetime64(THROUGH, "M")]
    return {
        "resolved": _today(),
        "chirps": {
            "repo": CHIRPS_REPO,
            "revision": rev,
            "url": url,
            "time_coverage": [str(p.dates[0]), str(p.dates[-1])],
        },
        "months": [str(months[0]), str(months[-1])],
    }


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _root_attrs(grid: GridSpec, months) -> dict:
    return {
        "Conventions": "CF-1.10",
        "id": DATASET,
        "title": "SPI monthly on the CHIRPS v3 0.05 deg grid",
        "institution": PRODUCER,
        "source": "CHIRPS v3.0 daily precipitation (RNL)",
        "references": "McKee, Doesken & Kleist (1993), 8th Conf. Applied "
        "Climatology, 179-184; Stagge et al. (2015), Int. J. Climatol. "
        "35:4027-4040; Hosking (1990), J. R. Stat. Soc. B 52:105-124",
        "license": "CC-BY-4.0",
        "spatial_resolution_deg": grid.res,
        "geospatial_lat_min": grid.south,
        "geospatial_lat_max": grid.north,
        "geospatial_lon_min": grid.west,
        "geospatial_lon_max": grid.east,
        "time_coverage_start": str(months[0]),
        "time_coverage_end": str(months[-1]),
        "spi_windows": list(_windows()),
        "calibration_period": f"{CALIBRATION[0]}-{CALIBRATION[1]}",
        "distribution": DISTRIBUTION,
        "fitting_method": FITTING,
        "zero_rule": ZERO_RULE,
        "min_calibration_values": P.MIN_CALIB,
        "min_nonzero_values": P.MIN_NONZERO,
        "high_zero_share": P.P0_HIGH,
        "build_complete": False,
    }


def _var_attrs() -> dict:
    out = {
        "precip": {
            "long_name": "monthly precipitation, CHIRPS v3.0 (RNL)",
            "standard_name": "precipitation_amount",
            "units": "mm",
            "cell_methods": "time: sum",
            "comment": "Missing for a cell if any day of the month is missing.",
        }
    }
    for w in _windows():
        out[Q.spi_name(w)] = {
            "long_name": f"Standardized Precipitation Index, {w}-month",
            "cell_methods": f"time: sum (interval: {w} months) of precip",
            "calibration_period": f"{CALIBRATION[0]}-{CALIBRATION[1]}",
            "distribution": DISTRIBUTION,
            "fitting_method": FITTING,
            "zero_rule": ZERO_RULE,
            "comment": "Labelled by the last month of the window (bounds in "
            f"time_bnds_{w:02d}). Clipped to [-3, 3]. Missing where any month of "
            f"the window is missing or spi_{w:02d}_status is 2, 3 or 4; status 1 "
            "flags a zero share above 0.5 (low confidence).",
        }
    return out


def _rows(tile: C.Window, area: C.Window) -> tuple[slice, slice]:
    """Slices of ``tile`` inside the store, whose origin is ``area``."""
    return (
        slice(tile.row0 - area.row0, tile.row1 - area.row0),
        slice(tile.col0 - area.col0, tile.col1 - area.col0),
    )


def _stored_params(root, name, ry, rx) -> np.ndarray:
    return Q.params_from_store(
        {p: root[f"{name}_{p}"][:, ry, rx] for p in ("alpha", "beta", "pzero", "ncal")}
    )


def _tile_spi(root, tile, area, months, w, rows=None):
    """SPI for one tile and window, fitted on the full record.

    With ``rows`` (a slice of months), only those months are transformed, with
    the stored parameters: that is how ``update`` adds months without refitting.
    """
    ry, rx = _rows(tile, area)
    name = Q.spi_name(w)
    if rows is None:
        tot = P.rolling_sum(root["precip"][:, ry, rx], w)
        params, status = P.fit_params(tot, months, CALIBRATION)
        stored = Q.params_for_store(params)
        # Transform with the parameters exactly as stored, so a later update,
        # which reads them back, reproduces these values bit for bit.
        values = P.spi_from_params(tot, months, Q.params_from_store(stored))
        root[name][:, ry, rx] = C.encode_spei(values)
        for p, a in stored.items():
            root[f"{name}_{p}"][:, ry, rx] = a
        root[f"{name}_status"][:, ry, rx] = status
        return {
            str(k): int((status == k).sum())
            for k in sorted(P.STATUS)
            if (status == k).any()
        }
    start = max(rows.start - (w - 1), 0)
    tot = P.rolling_sum(root["precip"][start : rows.stop, ry, rx], w)
    tot = tot[rows.start - start :]
    values = P.spi_from_params(tot, months[rows], _stored_params(root, name, ry, rx))
    root[name][rows, ry, rx] = C.encode_spei(values)
    return None


# --------------------------------------------------------------- steps


def inspect():
    """Pin the CHIRPS revision and the months to build, in ``inputs.json``.

    An existing ``inputs.json`` is always kept, so a resumed build reads exactly
    the same inputs. ``update`` is the only step that moves the pin.
    """
    Path(OUTPUT).mkdir(parents=True, exist_ok=True)
    if Path(INPUTS).exists():
        pins = _inputs()
        log.info("keeping the pinned inputs in %s: %s", INPUTS, pins["months"])
    else:
        pins = _resolve_inputs(CHIRPS_REVISION)
        write_json(INPUTS, pins)
    grid, area = _area()
    _open(pins)  # checks the CHIRPS cell centres
    log.info(
        "grid %dx%d (%s..%s N, %s..%s E), %d tile(s); months %s..%s; CHIRPS %s",
        grid.height,
        grid.width,
        grid.south,
        grid.north,
        grid.west,
        grid.east,
        len(C.tiles(area)),
        *pins["months"],
        pins["chirps"]["revision"][:12],
    )


def create_store():
    """Create the empty cube (or add the arrays of a new window)."""
    pins = _inputs()
    months = _months(pins)
    grid, _ = _area()
    root = Q.create_store(
        C.cube_store_url(URL),
        grid,
        months,
        _windows(),
        _root_attrs(grid, months),
        _var_attrs(),
    )
    if root["time"].shape[0] != len(months):
        raise SystemExit(
            f"store has {root['time'].shape[0]} months, inputs.json {len(months)}: "
            "run update instead"
        )


def monthly_inputs():
    """Monthly precip, tile by tile; finished tiles are skipped."""
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    done = tl.done("monthly_inputs")
    src = _open(pins)
    todo = [t for t in C.tiles(area) if t.key not in done]
    log.info("monthly_inputs: %d tile(s) to do, %d done", len(todo), len(done))
    for n, tile in enumerate(todo, 1):
        precip = C.monthly_from_daily(src, months, tile, WORKERS)
        ry, rx = _rows(tile, area)
        land = int(np.isfinite(precip).any(0).sum())
        if land:
            root["precip"][:, ry, rx] = precip.astype("f4")
        tl.mark("monthly_inputs", tile.key, {"land_cells": land})
        log.info("  tile %s (%d/%d): %d land cells", tile.key, n, len(todo), land)


def spi():
    """Fit and transform each window, tile by tile; finished tiles are skipped."""
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    ready = tl.done("monthly_inputs")
    for w in _windows():
        step = Q.spi_name(w)
        done = tl.done(step)
        todo = [t for t in C.tiles(area) if t.key in ready and t.key not in done]
        log.info("%s: %d tile(s) to do, %d done", step, len(todo), len(done))
        for tile in todo:
            info = {}
            if ready[tile.key]["land_cells"]:
                info = _tile_spi(root, tile, area, months, w)
            tl.mark(step, tile.key, {"status": info})
    C.consolidate(URL)


def verify():
    """Check values against the status codes and the land mask; count the codes.

    Sets ``build_complete`` when nothing is wrong. Missing values in dry cells
    and seasons are expected (status 2-4) and only counted.
    """
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    report, problems = {}, []
    all_tiles = C.tiles(area)
    for step in ["monthly_inputs"] + [Q.spi_name(w) for w in _windows()]:
        missing = [t.key for t in all_tiles if t.key not in tl.done(step)]
        if missing:
            problems.append(f"{step}: {len(missing)} tile(s) not done")
    cm = P.calendar_month(months) - 1
    codes = sorted(P.STATUS)
    for w in _windows():
        name = Q.spi_name(w)
        per_month = np.zeros(len(months), np.int64)
        status_by_month = np.zeros((len(codes), 12), np.int64)
        stats = {
            k: 0
            for k in (
                "land",
                "spi",
                "land_without_spi",
                "spi_without_land",
                "values",
                "clipped",
                "out_of_range",
                "value_without_fit",
                "fit_without_value",
                "negative_precip",
            )
        }
        for tile in all_tiles:
            ry, rx = _rows(tile, area)
            precip = root["precip"][:, ry, rx]
            land = np.isfinite(precip).any(0)
            if not land.any():
                continue
            raw = root[name][:, ry, rx]
            ok = raw != C.SPEI_FILL
            has = ok.any(0)
            status = root[f"{name}_status"][:, ry, rx]
            fitted = np.isin(status, (0, 1))[cm]  # (time, y, x)
            tot_ok = np.isfinite(P.rolling_sum(precip, w))
            stats["land"] += int(land.sum())
            stats["spi"] += int(has.sum())
            stats["land_without_spi"] += int((land & ~has).sum())
            stats["spi_without_land"] += int((has & ~land).sum())
            stats["values"] += int(ok.sum())
            stats["clipped"] += int((ok & (np.abs(raw) == 300)).sum())
            stats["out_of_range"] += int((ok & (np.abs(raw) > 300)).sum())
            stats["value_without_fit"] += int((ok & ~(fitted & tot_ok)).sum())
            stats["fit_without_value"] += int((~ok & fitted & tot_ok).sum())
            stats["negative_precip"] += int((precip < 0).sum())
            per_month += ok.reshape(len(months), -1).sum(1)
            for i, k in enumerate(codes):
                status_by_month[i] += ((status == k) & land).reshape(12, -1).sum(1)
        stats["clipped_share"] = round(stats["clipped"] / max(stats["values"], 1), 6)
        stats["status_cell_months"] = {
            f"{k} {P.STATUS[k].split(':')[0]}": int(status_by_month[i].sum())
            for i, k in enumerate(codes)
        }
        stats["status_by_calendar_month"] = {
            str(k): status_by_month[i].tolist() for i, k in enumerate(codes)
        }
        stats["months_without_values"] = [
            str(m) for m, c in zip(months[w - 1 :], per_month[w - 1 :]) if c == 0
        ]
        report[name] = stats
        for k in (
            "spi_without_land",
            "out_of_range",
            "value_without_fit",
            "fit_without_value",
            "negative_precip",
        ):
            if stats[k]:
                problems.append(f"{name}: {k} = {stats[k]}")
    report["problems"] = problems
    write_json(f"{OUTPUT}/verify.json", report)
    log.info("verify: %s", json.dumps({k: v for k, v in report.items()}))
    if problems:
        raise RuntimeError("verify failed: " + "; ".join(problems))
    root.attrs["build_complete"] = True
    C.consolidate(URL)


def write_sources():
    """``sources.json``: input revision and span, method, code version."""
    pins = _inputs()
    write_json(
        f"{OUTPUT}/sources.json",
        {
            "dataset": DATASET,
            "inputs": {k: v for k, v in pins.items() if isinstance(v, dict)},
            "attribution": CHIRPS_ATTRIBUTION,
            "months": pins["months"],
            "windows": list(_windows()),
            "calibration_period": list(CALIBRATION),
            "distribution": DISTRIBUTION,
            "fitting_method": FITTING,
            "zero_rule": ZERO_RULE,
            "status_codes": {str(k): v for k, v in P.STATUS.items()},
            "bbox": list(BBOX) if BBOX else None,
            "code": {
                "repo": "https://github.com/CGIAR-Climate-Data-Hub/cdh-data-pipeline",
                "commit": _git_commit(),
            },
            "tiles": "tiles.json",
        },
    )


def _window_names(ws) -> str:
    """`spi_01`, `spi_02`, ..., `spi_12` (all names when three or fewer)."""
    names = [f"`{Q.spi_name(w)}`" for w in ws]
    if len(names) <= 3:
        return ", ".join(names)
    return f"{names[0]}, {names[1]}, ..., {names[-1]}"


def _window_months(ws) -> str:
    """3 months / 1 to 12 months / 3, 6 and 12 months."""
    if len(ws) == 1:
        return f"{ws[0]} month" + ("s" if ws[0] > 1 else "")
    if list(ws) == list(range(ws[0], ws[-1] + 1)):
        return f"{ws[0]} to {ws[-1]} months"
    return ", ".join(map(str, ws[:-1])) + f" and {ws[-1]} months"


def _span(end, w: int) -> str:
    """Months covered by a ``w``-month window ending in ``end``: Oct-Dec 2015."""
    start = end - np.timedelta64(w - 1, "M")
    (sy, sm), (ey, em) = (divmod(int(m.astype(int)), 12) for m in (start, end))
    sy, ey = sy + 1970, ey + 1970
    if (sy, sm) == (ey, em):
        return f"{MONTH_ABBR[em]} {ey}"
    if sy == ey:
        return f"{MONTH_ABBR[sm]}-{MONTH_ABBR[em]} {ey}"
    return f"{MONTH_ABBR[sm]} {sy}-{MONTH_ABBR[em]} {ey}"


def _lat_label(v: float) -> str:
    return f"{abs(v):g} {'S' if v < 0 else 'N'}"


def write_card():
    """Hugging Face dataset card (README.md), filled from the store's windows."""
    pins = _inputs()
    grid, _ = _area()
    ws = _windows()
    first, last = pins["months"]
    ends = tuple(dict.fromkeys((ws[0], ws[-1])))  # first and last window
    lo, hi = Q.spi_name(ws[0]), Q.spi_name(ws[-1])
    windows = (
        f"windows of {_window_months(ws)}"
        if len(ws) > 1
        else f"a window of {_window_months(ws)}"
    )
    m0 = np.datetime64(first, "M")
    if first.endswith("-01"):
        rule = f"`spi_NN` starts in month NN of {first[:4]}"
    else:
        rule = f"`spi_NN` starts NN - 1 months after {first}"
    starts = ", ".join(
        f"`{Q.spi_name(w)}` {m0 + np.timedelta64(w - 1, 'M')}" for w in ends
    )
    covers = " and ".join(
        f"`{Q.spi_name(w)}` covers {_span(np.datetime64('2015-12', 'M'), w)}"
        for w in ends
    )
    others = [w for w in ws if w in (3, 6, 12) and w != ws[0]] or list(ws[1:3])
    more = ", ..." if len(ws) - 1 > len(others) else ""
    other_windows = (
        "# use "
        + ", ".join(f"ds.{Q.spi_name(w)}" for w in others)
        + f"{more} for other windows\n"
        if others
        else ""
    )
    status_lines = "\n".join(f"  * {k}: {v}" for k, v in P.STATUS.items())
    caveats = [
        (
            "SPI uses precipitation only. Where evaporative demand matters (hot,\n"
            "  dry seasons) it can show less drought than an SPEI; compare with an\n"
            "  SPEI product there."
        ),
        (
            "Months with no rain: the gamma distribution G is fitted to the non-zero\n"
            "  window sums, and zeros get the centre-of-mass probability of Stagge et\n"
            "  al. (2015), as implemented in the SCI R package 1.0-3 (same\n"
            "  authors):\n"
            "  p0 = n0 / (n + 1); H(x) = p0 + (1 - p0) G(x) for x > 0;\n"
            "  H(0) = (n0 + 1) / (2 (n + 1)),\n"
            "  with n the calibration values and n0 the zeros among them. A zero\n"
            "  month is always below the median, but in dry seasons its value\n"
            f"  depends on how often zeros occurred in {CALIBRATION[0]}-{CALIBRATION[1]}."
        ),
        (
            f"`spi_NN_status` gives, per cell and calendar month, whether the index\n"
            f"  could be fitted:\n{status_lines}\n  * {P.NO_DATA}: no data (sea)."
        ),
        (
            "Dry climates and short windows have many cell-months without a value\n"
            "  (status 2-4) or flagged (status 1): deserts, and the dry season of\n"
            "  semi-arid regions, mostly for windows of 1-3 months."
        ),
        (
            f"SPI values are relative to {CALIBRATION[0]}-{CALIBRATION[1]}. Products "
            "calibrated on another period\n  (for example the whole record) give "
            "somewhat different values for the same\n  precipitation. Where "
            "the climate outside that period differs strongly,\n  many values "
            "reach the clip limit: in the pilots, 11% of the Sahel SPI-12\n  values "
            "of the 1980s are -3, against under 0.5% within 1991-2020."
        ),
        (
            "A month is missing for a cell when any of its days is missing in CHIRPS.\n"
            f"  Updates recompute the latest {RECOMPUTE_MONTHS} months, because CHIRPS "
            "revises recent data."
        ),
        (
            f"Chunks are ({C.TIME_CHUNK} months, {C.TILE}, {C.TILE} cells): regional "
            "time series are fast,\n  global maps of a single month are slower."
        ),
    ]
    caveat_lines = "\n".join(f"* {c}" for c in caveats)
    unsuitable_lines = "\n".join(f"* {u}." for u, _ in NOT_SUITABLE)
    url = f"https://huggingface.co/datasets/{HF_REPO}"
    region = "global " if BBOX is None else ""
    lats = f"{_lat_label(grid.south)} to {_lat_label(grid.north)}"
    spi_rows = f"`{lo}` ... `{hi}`" if len(ws) > 1 else f"`{lo}`"
    text = f"""---
license: cc-by-4.0
pretty_name: SPI monthly, CHIRPS v3 grid
tags: [drought, spi, climate, precipitation, monthly, gridded, zarr]
---

# SPI monthly on the CHIRPS v3 0.05 degree grid

The Standardized Precipitation Index (SPI) for every month
from {first[:4]} to {last}, on the {region}CHIRPS v3 grid (0.05 degree, {lats}),
stored as a chunked Zarr v3 datacube. It is computed from CHIRPS v3.0 daily
precipitation (RNL). The release contains SPI for {windows}
({_window_names(ws)}). Only land cells have values.

## Coverage

| | |
|---|---|
| Time | {first} to {last} (monthly; {rule}, e.g. {starts}) |
| Bounding box | {grid.west}, {grid.south}, {grid.east}, {grid.north} (W, S, E, N) |
| Resolution | 0.05 degree (about 5.5 km at the equator) |
| CRS | EPSG:4326 |
| Calibration period | {CALIBRATION[0]}-{CALIBRATION[1]} |

## Variables

| Name | Unit | Type | Description |
|---|---|---|---|
| {spi_rows} | - | int16 (scale 0.01) | SPI for {windows} (`spi_NN` = NN-month window), clipped to [-3, 3]. Each value is labelled by the last month of its window: for `time` = 2015-12-01, {covers}. |
| `precip` | mm | float32 | Monthly CHIRPS v3.0 precipitation. |
| `spi_NN_alpha`, `spi_NN_beta` | 1, mm | float32 | Gamma shape and scale fitted to the non-zero window sums, per cell and calendar month (dims `month`, `lat`, `lon`). |
| `spi_NN_pzero` | 1 | float32 | Zero share of the calibration window sums, n0 / (n + 1). |
| `spi_NN_ncal` | 1 | int8 | Number of calibration values n. |
| `spi_NN_status` | - | int8 | Fit status per calendar month (see Caveats). |
| `time_bnds_NN` | days | int32 | Start and end of each NN-month window. |
| `time`, `lat`, `lon` | {C.TIME_UNITS}, degree | int32, float64 | Coordinates; `time` is the first day of the month. |
| `month` | - | int8 | Calendar month of the fitted parameters (1 = January). |
| `spatial_ref` | - | int32 | CRS information (EPSG:4326). |

## Usage

```python
import xarray as xr

url = "{url}/resolve/main/{STORE_NAME}"
ds = xr.open_zarr(url, consolidated=True, chunks={{}})

# SPI-{ws[0]} time series at one location (Bogota, Colombia)
{other_windows}ts = (
    ds.{lo}.sel(lat=4.6, lon=-74.1, method="nearest")
    .sel(time=slice("2015-01", "2016-12"))
    .load()
)

# SPI-{ws[-1]} map for one month over southern Africa (lat runs north to south)
m = ds.{hi}.sel(time="2016-03-01", lat=slice(-10, -35), lon=slice(10, 41)).load()

# where the March fit is flagged or missing (status != 0)
flag = ds.{hi}_status.sel(month=3, lat=slice(-10, -35), lon=slice(10, 41)).load()
```

Only the chunks needed for the selection are downloaded. The int16 values are
decoded to SPI automatically (`scale_factor` 0.01, `_FillValue` {C.SPEI_FILL}).

## Caveats

{caveat_lines}

### Not suitable for

{unsuitable_lines}

## Provenance

* Precipitation: CHIRPS v3.0 daily RNL, from
  [{CHIRPS_REPO}](https://huggingface.co/datasets/{CHIRPS_REPO})
  (revision `{pins["chirps"]["revision"][:12]}`).
* Method: daily data summed to months; window sums of {_window_months(ws)};
  per cell and calendar month over {CALIBRATION[0]}-{CALIBRATION[1]}, a
  two-parameter gamma distribution fitted to the non-zero window sums by
  unbiased probability-weighted moments (L-moments, Hosking 1990), zeros by
  the centre-of-mass rule of Stagge et al. (2015), as implemented in the SCI
  R package 1.0-3 (same authors); no value with fewer than
  {P.MIN_CALIB} calibration values or fewer than {P.MIN_NONZERO} non-zero values;
  SPI is the standard normal quantile of the probability, clipped to [-3, 3].
* Storage: Zarr v3, Zstandard level 5, chunks ({C.TIME_CHUNK}, {C.TILE}, {C.TILE}).
* Code: https://github.com/CGIAR-Climate-Data-Hub/cdh-data-pipeline
"""
    if CHIRPS_ATTRIBUTION:
        text += f"""
## Attribution

{CHIRPS_ATTRIBUTION}
"""
    accessed = pins["chirps"].get("accessed", pins["resolved"])
    text += f"""
## Citation

* McKee, T. B., Doesken, N. J. & Kleist, J. (1993). The relationship of
  drought frequency and duration to time scales. Proceedings of the 8th
  Conference on Applied Climatology, American Meteorological Society, 179-184.
* Stagge, J. H., Tallaksen, L. M., Gudmundsson, L., Van Loon, A. F. & Stahl,
  K. (2015). Candidate distributions for climatological drought indices (SPI
  and SPEI). Int. J. Climatol. 35, 4027-4040. doi:10.1002/joc.4267
* Hosking, J. R. M. (1990). L-moments: analysis and estimation of
  distributions using linear combinations of order statistics. J. R. Stat.
  Soc. B 52, 105-124.
* Gudmundsson, L. & Stagge, J. H. (2025). SCI: Standardized Climate Indices
  Such as SPI, SRI or SPEI. R package version 1.0-3.
  https://CRAN.R-project.org/package=SCI
{CHIRPS_CITATION.format(accessed=accessed)}
---

Metadata follows the [CGIAR CDH metadata standard](https://github.com/CGIAR-Climate-Data-Hub/cdh-metadata-standard)
{CDH_STANDARD}. The full record ships beside the data as
[`{DATASET}.yaml`]({url}/blob/main/{DATASET}.yaml).
"""
    Path(OUTPUT, "README.md").write_text(text, encoding="utf-8")
    log.info("wrote %s/README.md", OUTPUT)


def write_cdh():
    """CDH metadata record (``<dataset>.yaml``), in the structure of the SPEI record."""
    import yaml

    pins = _inputs()
    grid, _ = _area()
    today = _today()
    variables = []
    for w in _windows():
        name = Q.spi_name(w)
        variables += [
            {
                "name": name,
                "description": f"{w}-month SPI, clipped to [-3, 3]. int16, "
                f"scale_factor 0.01. See {name}_status.",
                "data_type": "int16",
                "unit": "1",
                "nodata": C.SPEI_FILL,
            },
            {
                "name": f"{name}_alpha",
                "description": f"Gamma shape parameter of the non-zero {w}-month "
                f"precipitation sums, fitted over {CALIBRATION[0]}-{CALIBRATION[1]}; "
                "dimensions (month, lat, lon), month 1-12 = January-December.",
                "data_type": "float32",
                "unit": "1",
            },
            {
                "name": f"{name}_beta",
                "description": f"Gamma scale parameter of the non-zero {w}-month "
                "precipitation sums; dimensions (month, lat, lon).",
                "data_type": "float32",
                "unit": "mm",
            },
            {
                "name": f"{name}_pzero",
                "description": "Zero share n0 / (n + 1) of the calibration window "
                "sums; dimensions (month, lat, lon).",
                "data_type": "float32",
                "unit": "1",
            },
            {
                "name": f"{name}_ncal",
                "description": "Number of calibration window sums n; dimensions "
                "(month, lat, lon).",
                "data_type": "int8",
                "unit": "1",
                "nodata": 0,
            },
            {
                "name": f"{name}_status",
                "description": "Fit status per calendar month: "
                + "; ".join(f"{k} {v}" for k, v in P.STATUS.items())
                + f"; {P.NO_DATA} no data. Dimensions (month, lat, lon).",
                "data_type": "int8",
                "unit": "1",
                "nodata": P.NO_DATA,
            },
            {
                "name": f"time_bnds_{w:02d}",
                "description": f"First and last day of the {w}-month window of "
                f"{name}, as {C.TIME_UNITS}; dimensions (time, bnds).",
                "data_type": "int32",
                "unit": C.TIME_UNITS,
            },
        ]
    variables += [
        {
            "name": "time_bnds",
            "description": "First and last day of each calendar month of precip, "
            f"as {C.TIME_UNITS}; dimensions (time, bnds).",
            "data_type": "int32",
            "unit": C.TIME_UNITS,
        },
        {
            "name": "precip",
            "description": "Monthly CHIRPS v3.0 precipitation.",
            "data_type": "float32",
            "unit": "mm",
        },
    ]
    title = "SPI monthly on the CHIRPS v3 0.05 degree grid"
    rec = {
        "cdh_schema_version": CDH_STANDARD,
        "extensions": [f"{CDH_BASE}/extensions/cdh/schema.json"],
        "id": DATASET,
        "title": title,
        "version": RECORD_VERSION,
        "description": (
            "Standardized Precipitation Index from CHIRPS v3.0 daily precipitation. "
            "A two-parameter gamma distribution is fitted per cell and calendar "
            f"month over {CALIBRATION[0]}-{CALIBRATION[1]} to the non-zero window "
            f"sums by {FITTING}; zero sums follow the centre-of-mass rule of "
            "Stagge et al. (2015), as implemented in the SCI R package 1.0-3 "
            "(same authors)."
        ),
        "license": "CC-BY-4.0",
        **({"attribution": CHIRPS_ATTRIBUTION} if CHIRPS_ATTRIBUTION else {}),
        "resource_type": "dataset",
        "keywords": ["drought", "SPI", "precipitation", "monthly", "gridded"],
        "contact": [
            {
                "organization": PRODUCER,
                "roles": ["licensor", "producer", "processor", "maintainer"],
                "url": "https://alliancebioversityciat.org/",
            }
        ],
        "citation": {
            "title": title,
            "authors": [{"organization": PRODUCER}],
            "date": today[:4],
            "publisher": "Hugging Face",
            "url": f"https://huggingface.co/datasets/{HF_REPO}",
        },
        "related_publications": [
            {"doi": "10.1002/joc.4267"},  # Stagge et al. 2015
            {"doi": "10.1038/s41597-026-07096-4"},  # CHIRPS v3
        ],
        "created": today,
        "updated": today,
        "spatial": {
            "bbox": [grid.west, grid.south, grid.east, grid.north],
            "geography": ["world"],
            "crs": "EPSG:4326",
        },
        "temporal": {
            "start_date": f"{pins['months'][0]}-01",
            "end_date": str(
                (np.datetime64(pins["months"][1], "M") + np.timedelta64(1, "M")).astype(
                    "datetime64[D]"
                )
                - np.timedelta64(1, "D")
            ),
            # "monthly" once a scheduled update runs
            "update_frequency": "irregular",
        },
        "structures": [
            {
                "name": "zarr",
                "dimensions": [
                    {
                        "name": "time",
                        "type": "temporal",
                        "step": "P1M",
                        "description": "Month; for SPI, the last month of the window.",
                    },
                    {
                        "name": "cell",
                        "type": "xy",
                        "step": grid.res,
                        "unit": "degree",
                        "description": "Regular 0.05 degree grid (the CHIRPS v3 grid).",
                    },
                ],
                "variables": variables,
            }
        ],
        "processing": [
            {
                "id": "source",
                "description": "Daily input.",
                "derived_from": [
                    {
                        "url": f"https://huggingface.co/datasets/{CHIRPS_REPO}",
                        "title": "CHIRPS v3.0 daily RNL Zarr",
                    }
                ],
            },
            {
                "id": "spi",
                "description": "Daily to monthly sums, window sums, gamma fit with "
                "zero share, standardisation.",
                "date": today,
                "code": {
                    "url": "https://github.com/CGIAR-Climate-Data-Hub/cdh-data-pipeline"
                },
            },
        ],
        "data": [
            {
                "name": "zarr",
                "locations": [
                    {
                        "url": f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{STORE_NAME}",
                        "title": "HTTPS",
                    }
                ],
                "processing_steps": ["spi"],
                "media_type": "application/vnd.zarr; version=3",
            }
        ],
        "cdh": {
            "domain": ["climate"],
            "usage": {
                "not_recommended_for": [
                    {"use": use, "reason": reason} for use, reason in NOT_SUITABLE
                ]
            },
        },
    }
    path = Path(OUTPUT, f"{DATASET}.yaml")
    header = (
        f"# yaml-language-server: $schema={CDH_BASE}/schemas/profiles/cdh.schema.json\n"
    )
    path.write_text(
        header + yaml.safe_dump(rec, sort_keys=False, width=100), encoding="utf-8"
    )
    log.info("wrote %s", path)


def update():
    """Add new months and recompute the last ``RECOMPUTE_MONTHS``, without refitting.

    Re-pins CHIRPS to its current revision. Revisions inside the calibration
    period are not picked up here: rebuild ``spi`` with a fresh
    ``monthly_inputs`` for that (an explicit refit).
    """
    old = _inputs()
    old_months = _months(old)
    pins = _resolve_inputs()
    months = _months(pins)
    if months[0] != old_months[0]:
        raise SystemExit("the first month changed; rebuild instead of updating")
    start = max(len(old_months) - RECOMPUTE_MONTHS, 0)
    rows = slice(start, len(months))
    step = f"update-{pins['months'][1]}"
    _, area = _area()
    root = C.open_store_rw(URL)
    root.attrs["build_complete"] = False
    C.extend_time(root, months, _windows())
    tl = C.TileLog(TILE_LOG)
    done = tl.done(step)
    src = _open(pins)
    log.info(
        "update: months %s..%s (recompute from %s)", *pins["months"], months[start]
    )
    for tile in C.tiles(area):
        if tile.key in done:
            continue
        if not tl.done("monthly_inputs").get(tile.key, {}).get("land_cells"):
            tl.mark(step, tile.key, {})
            continue
        precip = C.monthly_from_daily(src, months[rows], tile, WORKERS)
        ry, rx = _rows(tile, area)
        root["precip"][rows, ry, rx] = precip.astype("f4")
        for w in _windows():
            _tile_spi(root, tile, area, months, w, rows=rows)
        tl.mark(step, tile.key, {})
    root.attrs.update(time_coverage_end=str(months[-1]), last_updated=_today())
    history = old.get("history", []) + [{k: old[k] for k in ("resolved", "months")}]
    write_json(INPUTS, {**pins, "history": history})
    C.consolidate(URL)
    log.info("update done; run verify, then write_sources and write_card")


def publish_plan():
    """Report what ``publish`` would send to Hugging Face. Sends nothing.

    Also checks that the token can write to the repo's organisation.
    """
    local = hf.local_files(Path(OUTPUT), STORE_NAME, HF_SIDECARS)
    in_store = [f for k, f in local.items() if k.startswith(f"{STORE_NAME}/")]
    log.info(
        "target https://huggingface.co/datasets/%s: %d files, %.2f GB "
        "(store %d files, %.2f GB; sidecars %s)",
        HF_REPO,
        len(local),
        sum(f.stat().st_size for f in local.values()) / 1e9,
        len(in_store),
        sum(f.stat().st_size for f in in_store) / 1e9,
        sorted(k for k in local if not k.startswith(f"{STORE_NAME}/")),
    )
    from huggingface_hub import HfApi

    me = HfApi().whoami()
    owner = HF_REPO.split("/")[0]
    if owner != me["name"]:
        roles = {o["name"]: o.get("roleInOrg") for o in me.get("orgs", [])}
        if roles.get(owner) not in ("admin", "write", "contributor"):
            log.warning(
                "token of %s has role %r in %s: publish may be refused",
                me["name"],
                roles.get(owner),
                owner,
            )
        else:
            log.info("token of %s has role %r in %s", me["name"], roles[owner], owner)
    log.info(
        "plan for %s: %s",
        HF_REPO,
        hf.publish(OUTPUT, HF_REPO, STORE_NAME, HF_SIDECARS, dry_run=True),
    )


def publish():
    """Send the files that differ from the Hugging Face repo, then confirm it matches."""
    pins = _inputs()
    result = hf.publish(
        OUTPUT,
        HF_REPO,
        STORE_NAME,
        HF_SIDECARS,
        message=f"{STORE_NAME}: coverage {pins['months'][0]} to {pins['months'][1]}",
    )
    log.info("published: %s", result)


if __name__ == "__main__":
    run(
        inspect,
        create_store,
        monthly_inputs,
        spi,
        verify,
        write_sources,
        write_card,
        write_cdh,
        on_request=(update, publish_plan, publish),
    )
