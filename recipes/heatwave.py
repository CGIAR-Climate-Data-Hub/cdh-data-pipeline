"""Monthly heatwave indicators from CHIRTS-ERA5 on the CHIRPS v3 grid -> Zarr cube.

One variable per run and per store: ``HW_VARIABLE=tmax`` builds
``heatwaves-tmax-chirts-era5-monthly`` (warm days, heatwaves) and
``HW_VARIABLE=tmin`` builds ``heatwaves-tmin-chirts-era5-monthly`` (warm nights,
warm-night spells). Use a separate output folder (and ``.env``) for each.

Run from the repo root: uv run --env-file .env recipes/heatwave.py
A bare run does the whole build and can be stopped and started again: every
tile is recorded in ``tiles.json`` when it is finished. Individual steps:

    uv run recipes/heatwave.py inspect        # pin the CHIRTS revision, find the months
    uv run recipes/heatwave.py heatwaves      # thresholds and indicators, tile by tile
    uv run recipes/heatwave.py verify
    uv run recipes/heatwave.py update         # new and recent months (never in a bare run)
    uv run recipes/heatwave.py publish_plan   # what publish would send (never in a bare run)
    uv run recipes/heatwave.py publish

Method: see :mod:`cdh_data_pipeline.heatwave`. Per cell one whole-year
threshold per percentile (R type 7 quantile of the 1991-2020 daily values);
days strictly above it are warm; spells of at least 3 warm days are counted
within each calendar month.

Settings come from environment variables:

``HW_VARIABLE``     ``tmax`` or ``tmin`` (required).
``HW_OUTPUT``       folder for the store and its sidecars.
``HW_BBOX``         ``W,S,E,N`` to build only part of the grid (pilots).
``HW_PERCENTILES``  comma-separated percentiles, default ``80,85,90``.
                    Percentiles already in the store are always kept.
``HW_THROUGH``      ``YYYY-MM``: last month to build (default: the latest month
                    complete in CHIRTS-ERA5).
``HW_CHIRTS_REVISION``  CHIRTS repo revision for ``inspect`` (default: the
                    current one). ``update`` always moves to the current one.
``HW_WORKERS``      parallel reads (default 8).
``HW_HF_REPO``      Hugging Face dataset repo (default ``CGIAR-CDH/<dataset>``).
"""

import json
import os
import subprocess
import textwrap
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np
import zarr

from cdh_data_pipeline import GridSpec, hf, log, run, write_json
from cdh_data_pipeline import heatwave as H
from cdh_data_pipeline import heatwave_cube as Q
from cdh_data_pipeline import spei_cube as C
from cdh_data_pipeline.spei import complete_months, days_in_month

#: Per variable: CHIRTS array, what is counted, wording for the card.
VARIABLES = {
    "tmax": {
        "array": "Tmax",
        "what": "days",
        "one": "day",
        "temperature": "daily maximum temperature",
        "spell": "heatwave",
        "spells": "heatwaves",
        #: Hottest-month exceedance in the MOSAIC pilot (card caveat).
        "saturation": "21 of 31 May days",
        #: Implausible CHIRTS-ERA5 values in CHC's own GeoTIFFs (card caveat).
        "bad_cells": "In 96 cells in Fiji (16-21 S, just east of 180 degrees) and "
        "single coastal cells in southeast Alaska (56.0 N, 134.1 W), Gujarat "
        "(22.2 N, 72.5 E) and the Sulu Archipelago (6.0 N, 121.5 E) the 90th "
        "percentile is above 50 degC (up to 81.5 degC)",
        "title": "Heatwaves (daily maximum temperature) monthly from CHIRTS-ERA5",
        "keywords": ["heatwave", "warm days", "extreme heat", "Tmax"],
    },
    "tmin": {
        "array": "Tmin",
        "what": "nights",
        "one": "night",
        "temperature": "daily minimum temperature",
        "spell": "warm-night spell",
        "spells": "warm-night spells",
        "saturation": "18 of 30 June nights",
        "bad_cells": "In the 102 cells of Fiji just east of 180 degrees (16-21 S) the "
        "90th percentile is 47-64 degC, and in single coastal cells in southeast "
        "Alaska (56.0 N, 134.1 W), Gujarat (22.2 N, 72.5 E) and the Sulu "
        "Archipelago (6.0 N, 121.5 E) 71-78 degC",
        "title": "Warm nights (daily minimum temperature) monthly from CHIRTS-ERA5",
        "keywords": ["heatwave", "warm nights", "extreme heat", "Tmin"],
    },
}

VAR = os.environ.get("HW_VARIABLE", "").strip().lower()
if VAR not in VARIABLES:
    raise SystemExit("set HW_VARIABLE to tmax or tmin")
V = VARIABLES[VAR]
DATASET = f"heatwaves-{VAR}-chirts-era5-monthly"
OUTPUT = os.environ.get("HW_OUTPUT", f"output/{DATASET}")
STORE_NAME = f"{DATASET}.zarr"
URL = f"{OUTPUT}/{STORE_NAME}"
INPUTS = f"{OUTPUT}/inputs.json"
TILE_LOG = f"{OUTPUT}/tiles.json"

BBOX = (
    tuple(float(v) for v in os.environ["HW_BBOX"].split(","))
    if os.environ.get("HW_BBOX")
    else None
)
#: Percentiles asked for in this run; ``_percentiles()`` adds those in the store.
REQUESTED_PERCENTILES = tuple(
    int(p)
    for p in os.environ.get("HW_PERCENTILES", ",".join(map(str, H.PERCENTILES))).split(
        ","
    )
)
THROUGH = os.environ.get("HW_THROUGH")
CHIRTS_REVISION = os.environ.get("HW_CHIRTS_REVISION")
WORKERS = int(os.environ.get("HW_WORKERS", "8"))

BASELINE = H.BASELINE
MIN_SPELL = H.MIN_SPELL
#: Months recomputed by ``update`` behind the last one: CHIRTS-ERA5 follows
#: ERA5, whose preliminary days are replaced by final ones a few months later.
RECOMPUTE_MONTHS = 3

CHIRTS_REPO = "CGIAR-CDH/chirts-era5-daily"
CHIRTS_STORE = "chirts-era5-daily.zarr"
CHIRPS_GRID = GridSpec(height=2400, width=7200, res=0.05, north=60.0, nodata=-9999.0)

HF_REPO = os.environ.get("HW_HF_REPO", f"CGIAR-CDH/{DATASET}")
HF_SIDECARS = ("README.md", "sources.json", "inputs.json", f"{DATASET}.yaml")

THRESHOLD_METHOD = (
    "one threshold per cell for the whole year: R type 7 quantile (linear "
    f"interpolation) of all daily values of {BASELINE[0]}-{BASELINE[1]}"
)
EXCEEDANCE = "strictly above the threshold (>)"
SPELL_RULE = (
    f"at least {MIN_SPELL} consecutive {V['what']} above the threshold within the "
    "calendar month; a spell is cut at the month's end"
)

#: Credit and terms of CHIRTS-ERA5 for the card's Attribution section and the
#: CDH record (CHC page https://www.chc.ucsb.edu/data/chirts-era5).
CHIRTS_ATTRIBUTION = (
    "CHIRTS-ERA5 temperature by the Climate Hazards Center, UC Santa Barbara, "
    "licensed under CC BY 4.0 (https://www.chc.ucsb.edu/data/chirts-era5)"
)

#: (use, reason) shown under "Not suitable for" in the card and written to
#: ``cdh.usage.not_recommended_for`` in the CDH record.
NOT_SUITABLE = [
    (
        "Attributing trends in heat extremes",
        (
            "CHIRTS-ERA5 follows ERA5 day to day around a fixed CHIRTS 1983-2016 "
            "climatology, so exceedance after 2010 may include ERA5 drift"
        ),
    ),
    (
        "Sub-daily heat or heat stress",
        (
            f"the indicators use the {V['temperature']} only, without the hour of "
            "the day or humidity"
        ),
    ),
    (
        "Plot-scale or field-scale analysis",
        "cells are 0.05 degree (about 5.5 km)",
    ),
]
CHIRTS_CITATION = """\
* CHIRTS-ERA5 Data Repository (2025). doi:10.15780/G2F08J. Data accessed on
  {accessed}.
* Verdin, A., Funk, C., Peterson, P., Landsfeld, M., Tuholske, C. & Grace, K.
  (2020). Development and validation of the CHIRTS-daily quasi-global
  high-resolution daily temperature data set. Sci. Data 7, 303.
  doi:10.1038/s41597-020-00643-7
* Funk, C., Peterson, P., Peterson, S., Shukla, S., Davenport, F., Michaelsen,
  J., et al. (2019). A high-resolution 1983-2016 Tmax climate data record based
  on infrared temperatures and stations by the Climate Hazard Center. J.
  Climate 32, 5639-5658. doi:10.1175/JCLI-D-18-0698.1
* Copernicus Climate Change Service (C3S) (2017). ERA5: Fifth generation of
  ECMWF atmospheric reanalyses of the global climate. Copernicus Climate Change
  Service Climate Data Store (CDS).
"""
METHOD_CITATION = """\
* Perkins, S. E. & Alexander, L. V. (2013). On the measurement of heat waves.
  J. Climate 26, 4500-4517. doi:10.1175/JCLI-D-12-00383.1
* Nissan, H., Burkart, K., Coughlan de Perez, E., Van Aalst, M. & Mason, S.
  (2017). Defining and predicting heat waves in Bangladesh. J. Appl. Meteor.
  Climatol. 56, 2653-2670. doi:10.1175/JAMC-D-17-0035.1
* Barrios-Perez, C., Okada, K., Garces Varon, G., Ramirez-Villegas, J.,
  Rebolledo, M. C. & Prager, S. D. (2021). How does El Nino Southern
  Oscillation affect rice-producing environments in central Colombia? Agric.
  For. Meteorol. 306, 108443. doi:10.1016/j.agrformet.2021.108443
* Zhang, X., Hegerl, G., Zwiers, F. W. & Kenyon, J. (2005). Avoiding
  inhomogeneity in percentile-based indices of temperature extremes. J.
  Climate 18, 1641-1651. doi:10.1175/JCLI3366.1
"""
#: Organisation that produces, licenses and maintains the dataset.
PRODUCER = "Alliance of Bioversity International and CIAT"
#: CDH record ``version``: a counter, since the dataset has no source version.
RECORD_VERSION = "1"
CDH_STANDARD = "v0.4.1"
CDH_BASE = (
    f"https://cgiar-climate-data-hub.github.io/cdh-metadata-standard/{CDH_STANDARD}"
)


# ------------------------------------------------------------- helpers


def _area():
    """Target grid of this run and its place in the global CHIRPS grid."""
    if BBOX is None:
        return CHIRPS_GRID, C.Window(0, CHIRPS_GRID.height, 0, CHIRPS_GRID.width)
    return C.subgrid(CHIRPS_GRID, BBOX)


def _store_attrs() -> dict:
    try:
        return dict(zarr.open_group(C.cube_store_url(URL), mode="r").attrs)
    except FileNotFoundError:
        return {}


def _check_variable(attrs: dict, where: str) -> None:
    got = attrs.get("variable")
    if got is not None and got != VAR:
        raise SystemExit(f"{where} is for {got}, but HW_VARIABLE is {VAR}")


@cache
def _percentiles() -> tuple[int, ...]:
    """``HW_PERCENTILES`` plus the percentiles already in the store, sorted."""
    attrs = _store_attrs()
    _check_variable(attrs, URL)
    stored = tuple(int(p) for p in attrs.get("percentiles", []))
    ps = tuple(sorted({*REQUESTED_PERCENTILES, *stored}))
    log.info(
        "percentiles %s (HW_PERCENTILES %s, in the store %s)",
        list(ps),
        list(REQUESTED_PERCENTILES),
        list(stored),
    )
    if dropped := sorted(set(stored) - set(REQUESTED_PERCENTILES)):
        log.warning(
            "HW_PERCENTILES leaves out percentile(s) %s that the store already has; "
            "keeping them",
            dropped,
        )
    return ps


def _inputs() -> dict:
    if not Path(INPUTS).exists():
        raise SystemExit(f"{INPUTS} missing: run the inspect step first")
    pins = json.loads(Path(INPUTS).read_text())
    _check_variable(pins, INPUTS)
    return pins


def _months(pins: dict) -> np.ndarray:
    first, last = pins["months"]
    return np.arange(
        np.datetime64(first, "M"), np.datetime64(last, "M") + np.timedelta64(1, "M")
    )


def _open(pins: dict) -> C.DailyCube:
    return C.DailyCube(
        C.open_http_group(pins["chirts"]["url"]), V["array"], CHIRPS_GRID
    )


def _resolve_inputs(revision: str | None = None) -> dict:
    """Pin CHIRTS-ERA5 to ``revision`` (default: the current one); find the months."""
    rev = revision or C.hf_revision(CHIRTS_REPO)
    url = C.hf_store_url(CHIRTS_REPO, rev, CHIRTS_STORE)
    t = C.DailyCube(C.open_http_group(url), V["array"], CHIRPS_GRID)
    months = complete_months(t.dates)
    if THROUGH:
        months = months[months <= np.datetime64(THROUGH, "M")]
    return {
        "resolved": _today(),
        "variable": VAR,
        "chirts": {
            "repo": CHIRTS_REPO,
            "revision": rev,
            "url": url,
            "array": V["array"],
            "time_coverage": [str(t.dates[0]), str(t.dates[-1])],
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
        "title": V["title"],
        "institution": PRODUCER,
        "source": f"CHIRTS-ERA5 daily {V['array']}",
        "references": "Perkins & Alexander (2013), J. Climate 26:4500-4517; "
        "Verdin et al. (2020), Sci. Data 7:303",
        "license": "CC-BY-4.0",
        "variable": VAR,
        "spatial_resolution_deg": grid.res,
        "geospatial_lat_min": grid.south,
        "geospatial_lat_max": grid.north,
        "geospatial_lon_min": grid.west,
        "geospatial_lon_max": grid.east,
        "time_coverage_start": str(months[0]),
        "time_coverage_end": str(months[-1]),
        "percentiles": list(_percentiles()),
        "baseline_period": f"{BASELINE[0]}-{BASELINE[1]}",
        "threshold_method": THRESHOLD_METHOD,
        "exceedance": EXCEEDANCE,
        "spell_rule": SPELL_RULE,
        "min_spell_length": MIN_SPELL,
        "build_complete": False,
    }


def _var_attrs() -> dict:
    out = {}
    for p in _percentiles():
        out[Q.name(VAR, "threshold", p)] = {
            "long_name": f"{p}th percentile of the {V['temperature']}, "
            f"{BASELINE[0]}-{BASELINE[1]}, whole year",
            "units": "degC",
            "comment": THRESHOLD_METHOD + ".",
        }
        for ind in H.INDICATORS:
            out[Q.name(VAR, ind, p)] = {
                "comment": f"{V['what'].capitalize()} {EXCEEDANCE} "
                f"{Q.name(VAR, 'threshold', p)}; spells: {SPELL_RULE}.",
            }
    return out


def _rows(tile: C.Window, area: C.Window) -> tuple[slice, slice]:
    """Slices of ``tile`` inside the store, whose origin is ``area``."""
    return (
        slice(tile.row0 - area.row0, tile.row1 - area.row0),
        slice(tile.col0 - area.col0, tile.col1 - area.col0),
    )


def _write_indices(root, ry, rx, res, th, percentiles, rows=slice(None)) -> None:
    """Write the indicators; cells without a threshold get no value."""
    res["valid"] = res["valid"] & np.isfinite(th[0])
    for i, p in enumerate(percentiles):
        for ind, a in Q.encode(res, i).items():
            root[Q.name(VAR, ind, p)][rows, ry, rx] = a


def _tile_heatwaves(root, tile, area, raw, dates, months, cube, percentiles) -> dict:
    """Thresholds from the baseline and indicators for every month of one tile."""
    ry, rx = _rows(tile, area)
    th = H.thresholds(raw, cube.fill, cube.scale, dates, BASELINE, percentiles)
    for p, t in zip(percentiles, th):
        root[Q.name(VAR, "threshold", p)][ry, rx] = t
    # Exceedance from the thresholds exactly as stored, so that ``update``,
    # which reads them back, reproduces these values bit for bit.
    res = H.monthly_indices(
        raw, cube.fill, dates, months, H.exceed_min(th, cube.scale), MIN_SPELL
    )
    _write_indices(root, ry, rx, res, th, percentiles)
    ok = np.isfinite(th[-1])
    return {
        f"p{p}": round(float(np.median(t[ok])), 2) if ok.any() else None
        for p, t in zip(percentiles, th)
    }


# --------------------------------------------------------------- steps


def inspect():
    """Pin the CHIRTS-ERA5 revision and the months to build, in ``inputs.json``.

    An existing ``inputs.json`` is always kept, so a resumed build reads exactly
    the same inputs. ``update`` is the only step that moves the pin.
    """
    Path(OUTPUT).mkdir(parents=True, exist_ok=True)
    if Path(INPUTS).exists():
        pins = _inputs()
        log.info("keeping the pinned inputs in %s: %s", INPUTS, pins["months"])
    else:
        pins = _resolve_inputs(CHIRTS_REVISION)
        write_json(INPUTS, pins)
    grid, area = _area()
    _open(pins)  # checks the cell centres against the CHIRPS grid
    log.info(
        "%s: grid %dx%d (%s..%s N, %s..%s E), %d tile(s); months %s..%s; CHIRTS %s",
        VAR,
        grid.height,
        grid.width,
        grid.south,
        grid.north,
        grid.west,
        grid.east,
        len(C.tiles(area)),
        *pins["months"],
        pins["chirts"]["revision"][:12],
    )


def create_store():
    """Create the empty cube (or add the arrays of a new percentile)."""
    pins = _inputs()
    months = _months(pins)
    grid, _ = _area()
    root = Q.create_store(
        C.cube_store_url(URL),
        grid,
        months,
        VAR,
        _percentiles(),
        _root_attrs(grid, months),
        _var_attrs(),
        what=V["what"],
        min_spell=MIN_SPELL,
    )
    if root["time"].shape[0] != len(months):
        raise SystemExit(
            f"store has {root['time'].shape[0]} months, inputs.json {len(months)}: "
            "run update instead"
        )


def heatwaves():
    """Thresholds and indicators, tile by tile; finished tiles are skipped.

    Each tile reads the daily record once, for all percentiles not yet done.
    """
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    cube = _open(pins)
    t0, t1 = Q.day_range(cube, months)
    dates = cube.dates[t0:t1]
    steps = {p: f"p{p}" for p in _percentiles()}
    tiles = C.tiles(area)
    todo = [t for t in tiles if any(t.key not in tl.done(s) for s in steps.values())]
    log.info(
        "heatwaves: %d tile(s) to do of %d; %d days (%s..%s)",
        len(todo),
        len(tiles),
        t1 - t0,
        dates[0],
        dates[-1],
    )
    for n, tile in enumerate(todo, 1):
        ps = tuple(p for p, s in steps.items() if tile.key not in tl.done(s))
        raw = Q.read_days(cube, t0, t1, tile, WORKERS)
        land = int((raw != cube.fill).any(0).sum())
        info = {"land_cells": land}
        if land:
            info["median_threshold"] = _tile_heatwaves(
                root, tile, area, raw, dates, months, cube, ps
            )
        del raw
        for p in ps:
            tl.mark(steps[p], tile.key, info)
        log.info("  tile %s (%d/%d): %s", tile.key, n, len(todo), info)
    C.consolidate(URL)


def verify():
    """Check the indicators against each other, the thresholds and the land mask.

    Sets ``build_complete`` when nothing is wrong.
    """
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    ps = _percentiles()
    all_tiles = C.tiles(area)
    report, problems = {}, []
    for p in ps:
        missing = [t.key for t in all_tiles if t.key not in tl.done(f"p{p}")]
        if missing:
            problems.append(f"p{p}: {len(missing)} tile(s) not done")
    years = months.astype("datetime64[Y]").astype(int) + 1970
    base = (years >= BASELINE[0]) & (years <= BASELINE[1])
    recent = years >= 2011
    ndays = days_in_month(months)[:, None, None]
    checks = (
        "values_without_threshold",
        "threshold_without_values",
        "exceed_days_above_month_length",
        "spells_longer_than_warm_days",
        "spell_count_inconsistent",
        "spell_mean_out_of_range",
        "threshold_not_increasing",
        "exceed_days_not_decreasing",
    )
    stats = {
        p: {
            "land": 0,
            "cell_months": 0,
            "cell_months_without_value": 0,
            "warm_days_baseline": 0,
            "days_baseline": 0,
            "warm_days_2011_on": 0,
            "days_2011_on": 0,
            "cell_months_with_spell": 0,
            "longest_spell": 0,
            "threshold_min": np.inf,
            "threshold_max": -np.inf,
            **{k: 0 for k in checks},
        }
        for p in ps
    }
    for tile in all_tiles:
        ry, rx = _rows(tile, area)
        prev = None
        for p in ps:
            s = stats[p]
            th = root[Q.name(VAR, "threshold", p)][ry, rx]
            land = np.isfinite(th)
            a = {ind: root[Q.name(VAR, ind, p)][:, ry, rx] for ind in H.INDICATORS}
            has = a["exceed_days"] != Q.U8_FILL
            if not (land.any() or has.any()):
                continue
            e = a["exceed_days"].astype("i4")
            c = a["spell_count"].astype("i4")
            mx = a["spell_max"].astype("i4")
            mean = a["spell_mean"].astype("i4")
            s["land"] += int(land.sum())
            s["cell_months"] += int(land.sum()) * len(months)
            s["cell_months_without_value"] += int((~has & land).sum())
            s["values_without_threshold"] += int((has & ~land).sum())
            s["threshold_without_values"] += int((land & ~has.any(0)).sum())
            s["exceed_days_above_month_length"] += int((has & (e > ndays)).sum())
            s["spells_longer_than_warm_days"] += int(
                (has & ((mx > e) | (c * MIN_SPELL > e))).sum()
            )
            s["spell_count_inconsistent"] += int(
                (
                    has & (((c > 0) & (mx < MIN_SPELL)) | ((c == 0) & (mx + mean > 0)))
                ).sum()
            )
            s["spell_mean_out_of_range"] += int(
                (has & (c > 0) & ((mean < 10 * MIN_SPELL) | (mean > 10 * mx))).sum()
            )
            nd = np.broadcast_to(ndays, e.shape)
            s["warm_days_baseline"] += int(np.where(has, e, 0)[base].sum())
            s["days_baseline"] += int(np.where(has, nd, 0)[base].sum())
            s["warm_days_2011_on"] += int(np.where(has, e, 0)[recent].sum())
            s["days_2011_on"] += int(np.where(has, nd, 0)[recent].sum())
            s["cell_months_with_spell"] += int((has & (c > 0)).sum())
            s["longest_spell"] = max(
                s["longest_spell"], int(np.where(has, mx, 0).max())
            )
            if land.any():
                s["threshold_min"] = min(s["threshold_min"], float(th[land].min()))
                s["threshold_max"] = max(s["threshold_max"], float(th[land].max()))
            if prev is not None:
                pth, pe = prev
                both = land & np.isfinite(pth)
                s["threshold_not_increasing"] += int((both & (th < pth)).sum())
                s["exceed_days_not_decreasing"] += int((has & (e > pe)).sum())
            prev = (th, np.where(has, e, -1))
    for p in ps:
        s = stats[p]
        s["exceed_share_baseline"] = round(
            s["warm_days_baseline"] / max(s["days_baseline"], 1), 5
        )
        s["exceed_share_2011_on"] = round(
            s["warm_days_2011_on"] / max(s["days_2011_on"], 1), 5
        )
        for k in ("threshold_min", "threshold_max"):
            s[k] = round(s[k], 2) if np.isfinite(s[k]) else None
        report[f"p{p}"] = s
        problems += [f"p{p}: {k} = {s[k]}" for k in checks if s[k]]
    report["problems"] = problems
    write_json(f"{OUTPUT}/verify.json", report)
    log.info("verify: %s", json.dumps(report))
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
            "variable": VAR,
            "inputs": {k: v for k, v in pins.items() if isinstance(v, dict)},
            "attribution": CHIRTS_ATTRIBUTION,
            "months": pins["months"],
            "percentiles": list(_percentiles()),
            "baseline_period": list(BASELINE),
            "threshold_method": THRESHOLD_METHOD,
            "exceedance": EXCEEDANCE,
            "spell_rule": SPELL_RULE,
            "bbox": list(BBOX) if BBOX else None,
            "code": {
                "repo": "https://github.com/CGIAR-Climate-Data-Hub/cdh-data-pipeline",
                "commit": _git_commit(),
            },
            "tiles": "tiles.json",
        },
    )


def _lat_label(v: float) -> str:
    return f"{abs(v):g} {'S' if v < 0 else 'N'}"


def _caveats() -> list[str]:
    w, one = V["what"], V["one"]
    out = [
        (
            f"Spells are cut at the month's end, as in the reference method: a spell\n"
            f"  from 29 June to 4 July counts as 2 warm {w} in June (too short for a\n"
            f"  spell) and a 4-{one} spell in July. Long spells that cross a month\n"
            "  boundary are therefore split, and `spell_count`, `spell_mean` and\n"
            "  `spell_max` describe the part inside each month."
        ),
        (
            f"A {one} is warm only when it is strictly above the threshold. CHIRTS-ERA5\n"
            f"  is stored in steps of 0.1 degC, so many {w} equal the threshold exactly\n"
            "  (0.3-1.8% of the days in the pilot regions); they are not counted. The\n"
            f"  share of warm {w} in {BASELINE[0]}-{BASELINE[1]} is therefore slightly "
            "below 1 - p/100."
        ),
        (
            f"Thresholds come from {BASELINE[0]}-{BASELINE[1]}. Inside that period the "
            "share of warm\n"
            f"  {w} is close to 1 - p/100 by construction; outside it, the sampling "
            "error\n"
            "  of the threshold slightly inflates the exceedance (Zhang et al. 2005). No\n"
            "  bootstrap correction is applied."
        ),
        (
            "There is one threshold per cell for the whole year. In the tropics warm\n"
            f"  {w} can occur in any month; at mid-latitudes they occur mainly in "
            "summer,\n"
            "  and a mild winter does not register. In the hottest month of a "
            "strongly\n"
            f"  seasonal climate most {w} are above the threshold (central India "
            "pilot:\n"
            f"  {V['saturation']} above the 90th percentile on average in "
            f"{BASELINE[0]}-{BASELINE[1]}),\n"
            "  so the counts saturate there and differ little between years. "
            "Thresholds\n"
            "  differ between cells (each cell is compared with its own climate)."
        ),
        (
            "`spell_mean` and `spell_max` are 0 in months without a spell; use\n"
            "  `spell_count` to tell them apart from short spells."
        ),
        (
            f"A missing {one} is not warm and ends a spell; a cell-month without any "
            "valid\n"
            "  day has no value. CHIRTS-ERA5 had no missing days at the time of the "
            "build.\n"
            f"  Updates recompute the latest {RECOMPUTE_MONTHS} months, because recent "
            "ERA5 days are\n  revised."
        ),
        textwrap.fill(
            f"The {MIN_SPELL}-{one} minimum follows Perkins & Alexander (2013), who "
            "measure heat waves as at least 3 consecutive days above a percentile "
            "threshold. Nissan et al. (2017) define heat waves in Bangladesh as 3 "
            "consecutive days with both minimum and maximum temperature above their "
            "95th percentiles. Barrios-Perez et al. (2021), following Nissan et al., "
            "count day-heat (night-heat) waves of three or more consecutive heat "
            "days (nights) for rice in central Colombia, with fixed thresholds "
            "(Tmax above 33 degC, Tmin above 23 degC, upper limits for rice); these "
            "datasets use a percentile threshold per cell instead.",
            78,
            subsequent_indent="  ",
            break_on_hyphens=False,
        ),
        (
            f"Chunks are ({C.TIME_CHUNK} months, {C.TILE}, {C.TILE} cells), as the "
            "CDH SPEI and SPI\n  cubes: regional time series are fast, global maps "
            "of a single month are\n  slower."
        ),
    ]
    bad = (
        f"A few cells have physically implausible {V['array']} values in CHIRTS-ERA5, "
        f"which give unrealistic thresholds. {V['bad_cells']}. The values are in the "
        "CHC CHIRTS-ERA5 GeoTIFFs themselves (in Fiji every day, about -55 degC in "
        "January and +55 degC in August; at the coastal cells on a few dozen days "
        "only). They are kept as they are; treat values in these cells with caution."
    )
    out.insert(
        4, textwrap.fill(bad, 78, subsequent_indent="  ", break_on_hyphens=False)
    )
    if VAR == "tmin":
        out.insert(
            4,
            "Coastal cells on the Gulf of Fonseca (about 13.2 N, 87.7 W; Honduras,\n"
            "  El Salvador, Nicaragua) have implausibly high Tmin in CHIRTS-ERA5: up "
            "to\n"
            "  39 degC on some days, a 99th percentile of about 36 degC, and many more "
            "days\n"
            "  above 33 degC in 2026 than in any earlier year. Treat warm nights there,\n"
            "  and in 2026 in particular, with caution.",
        )
    return out


def write_card():
    """Hugging Face dataset card (README.md)."""
    pins = _inputs()
    grid, _ = _area()
    ps = _percentiles()
    first, last = pins["months"]
    w, one = V["what"], V["one"]
    pl = ", ".join(map(str, ps[:-1])) + f" and {ps[-1]}" if len(ps) > 1 else str(ps[0])
    hi = ps[-1]
    url = f"https://huggingface.co/datasets/{HF_REPO}"
    region = "global " if BBOX is None else ""
    lats = f"{_lat_label(grid.south)} to {_lat_label(grid.north)}"
    caveat_lines = "\n".join(f"* {c}" for c in _caveats())
    unsuitable_lines = "\n".join(f"* {u}: {r}." for u, r in NOT_SUITABLE)
    nm = f"{VAR}_<indicator>_pNN"
    text = f"""---
license: cc-by-4.0
pretty_name: {V["title"]}
tags: [heatwave, extreme-heat, temperature, climate, monthly, gridded, zarr]
---

# {V["title"]}

Monthly counts of warm {w} and of {V["spells"]} for every month from
{first[:4]} to {last}, on the {region}CHIRPS v3 grid (0.05 degree, {lats}),
stored as a chunked Zarr v3 datacube. They are computed from CHIRTS-ERA5
{V["temperature"]}. A warm {one} is one above the cell's {pl}th percentile of
{BASELINE[0]}-{BASELINE[1]}; a {V["spell"]} is at least {MIN_SPELL} consecutive warm
{w}. Only land cells have values.

## Coverage

| | |
|---|---|
| Time | {first} to {last} (monthly) |
| Bounding box | {grid.west}, {grid.south}, {grid.east}, {grid.north} (W, S, E, N) |
| Resolution | 0.05 degree (about 5.5 km at the equator) |
| CRS | EPSG:4326 |
| Baseline period | {BASELINE[0]}-{BASELINE[1]} |
| Percentiles | {pl} (`pNN` in the names) |

## Variables

One set per percentile NN ({", ".join(f"`p{p}`" for p in ps)}):

| Name | Unit | Type | Description |
|---|---|---|---|
| `{VAR}_exceed_days_pNN` | 1 | uint8 | Number of warm {w} in the month: {V["temperature"]} strictly above `{VAR}_threshold_pNN`. |
| `{VAR}_spell_count_pNN` | 1 | uint8 | Number of {V["spells"]} ({MIN_SPELL} or more consecutive warm {w}) within the month. |
| `{VAR}_spell_mean_pNN` | days | uint16 (scale 0.1) | Mean length of those spells, one decimal; 0 without a spell. |
| `{VAR}_spell_max_pNN` | 1 | uint8 | Length of the longest spell, in {w}; 0 without a spell. |
| `{VAR}_threshold_pNN` | degC | float32 | The cell's NNth percentile of the daily values of {BASELINE[0]}-{BASELINE[1]} (dims `lat`, `lon`). |
| `time`, `lat`, `lon` | {C.TIME_UNITS}, degree | int32, float64 | Coordinates; `time` is the first day of the month. |
| `time_bnds` | days | int32 | First and last day of each month. |
| `spatial_ref` | - | int32 | CRS information (EPSG:4326). |

The names follow `{nm}`; the companion dataset for
{"night-time (Tmin)" if VAR == "tmax" else "daytime (Tmax)"} uses the same names with
`{"tmin" if VAR == "tmax" else "tmax"}_`, on the same grid, months and chunks.
Missing values: 255 (uint8) and 65535 (uint16), decoded to NaN by xarray. The
counts (`exceed_days`, `spell_count`, `spell_max`) have units `1`, so that xarray
reads them as numbers and not as time durations.

## Usage

```python
import xarray as xr

url = "{url}/resolve/main/{STORE_NAME}"
ds = xr.open_zarr(url, consolidated=True, chunks={{}})

# warm {w} per month at one location (Niamey, Niger)
ts = ds.{VAR}_exceed_days_p{hi}.sel(lat=13.5, lon=2.1, method="nearest").load()

# longest {V["spell"]} of August 2003 over France (lat runs north to south)
m = ds.{VAR}_spell_max_p{hi}.sel(time="2003-08-01", lat=slice(51, 42), lon=slice(-5, 8)).load()

# the threshold behind it
t = ds.{VAR}_threshold_p{hi}.sel(lat=slice(51, 42), lon=slice(-5, 8)).load()
```

Only the chunks needed for the selection are downloaded. The counts open as
float32 with NaN outside land; `spell_mean` is decoded to days automatically
(`scale_factor` 0.1).

## Caveats

{caveat_lines}

### Not suitable for

{unsuitable_lines}

## Provenance

* Temperature: CHIRTS-ERA5 daily {V["array"]}, from
  [{CHIRTS_REPO}](https://huggingface.co/datasets/{CHIRTS_REPO})
  (revision `{pins["chirts"]["revision"][:12]}`), read on the CHIRPS v3 grid (the
  same 0.05 degree cells; CHIRTS-ERA5 also covers 60-70 N, which is left out).
* Method: per cell, one threshold per percentile for the whole year, the R type 7
  quantile (linear interpolation) of all daily values of {BASELINE[0]}-{BASELINE[1]};
  a {one} is warm when it is strictly above the threshold; per calendar month,
  the warm {w} and the runs of at least {MIN_SPELL} consecutive warm {w} inside the
  month (the 3-day minimum of Perkins & Alexander 2013, Nissan et al. 2017 and
  Barrios-Perez et al. 2021), their number, mean and maximum length.
* Storage: Zarr v3, Zstandard level 5, chunks ({C.TIME_CHUNK}, {C.TILE}, {C.TILE}).
* Code: https://github.com/CGIAR-Climate-Data-Hub/cdh-data-pipeline

## Attribution

{CHIRTS_ATTRIBUTION}
"""
    accessed = pins["chirts"].get("accessed", pins["resolved"])
    text += f"""
## Citation

{CHIRTS_CITATION.format(accessed=accessed)}{METHOD_CITATION}
---

Metadata follows the [CGIAR CDH metadata standard](https://github.com/CGIAR-Climate-Data-Hub/cdh-metadata-standard)
{CDH_STANDARD}. The full record ships beside the data as
[`{DATASET}.yaml`]({url}/blob/main/{DATASET}.yaml).
"""
    Path(OUTPUT, "README.md").write_text(text, encoding="utf-8")
    log.info("wrote %s/README.md", OUTPUT)


def write_cdh():
    """CDH metadata record (``<dataset>.yaml``), in the structure of the SPI record."""
    import yaml

    pins = _inputs()
    grid, _ = _area()
    today = _today()
    w = V["what"]
    variables = []
    for p in _percentiles():
        th = Q.name(VAR, "threshold", p)
        variables += [
            {
                "name": Q.name(VAR, "exceed_days", p),
                "description": f"Number of warm {w} in the month: {V['temperature']} "
                f"strictly above {th}.",
                "data_type": "uint8",
                "unit": "1",
                "nodata": Q.U8_FILL,
            },
            {
                "name": Q.name(VAR, "spell_count", p),
                "description": f"Number of spells of at least {MIN_SPELL} consecutive "
                f"warm {w} within the month (cut at the month's end).",
                "data_type": "uint8",
                "unit": "1",
                "nodata": Q.U8_FILL,
            },
            {
                "name": Q.name(VAR, "spell_mean", p),
                "description": "Mean spell length within the month; uint16, "
                "scale_factor 0.1; 0 without a spell.",
                "data_type": "uint16",
                "unit": "days",
                "nodata": Q.U16_FILL,
            },
            {
                "name": Q.name(VAR, "spell_max", p),
                "description": f"Length of the longest spell within the month, in {w}; "
                "0 without a spell.",
                "data_type": "uint8",
                "unit": "1",
                "nodata": Q.U8_FILL,
            },
            {
                "name": th,
                "description": f"{p}th percentile (R type 7) of the {V['temperature']} "
                f"over all days of {BASELINE[0]}-{BASELINE[1]}; dimensions (lat, lon).",
                "data_type": "float32",
                "unit": "degC",
            },
        ]
    variables.append(
        {
            "name": "time_bnds",
            "description": f"First and last day of each month, as {C.TIME_UNITS}; "
            "dimensions (time, bnds).",
            "data_type": "int32",
            "unit": C.TIME_UNITS,
        }
    )
    title = V["title"]
    rec = {
        "cdh_schema_version": CDH_STANDARD,
        "extensions": [f"{CDH_BASE}/extensions/cdh/schema.json"],
        "id": DATASET,
        "title": title,
        "version": RECORD_VERSION,
        "description": (
            f"Monthly warm {w} and {V['spells']} from CHIRTS-ERA5 {V['temperature']}. "
            f"Per cell, one threshold per percentile ({', '.join(map(str, _percentiles()))}) "
            f"for the whole year: the R type 7 quantile of the daily values of "
            f"{BASELINE[0]}-{BASELINE[1]}. Warm {w} are strictly above it; spells are "
            f"at least {MIN_SPELL} consecutive warm {w} within the calendar month."
        ),
        "license": "CC-BY-4.0",
        "attribution": CHIRTS_ATTRIBUTION,
        "resource_type": "dataset",
        "keywords": [*V["keywords"], "temperature", "monthly", "gridded"],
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
            {"doi": "10.15780/G2F08J"},  # CHIRTS-ERA5 data repository
            {"doi": "10.1038/s41597-020-00643-7"},  # Verdin et al. 2020
            {"doi": "10.1175/JCLI-D-18-0698.1"},  # Funk et al. 2019
            {"doi": "10.1175/JCLI-D-12-00383.1"},  # Perkins & Alexander 2013
            {"doi": "10.1175/JAMC-D-17-0035.1"},  # Nissan et al. 2017
            {"doi": "10.1016/j.agrformet.2021.108443"},  # Barrios-Perez et al. 2021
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
                        "description": "Calendar month.",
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
                        "url": f"https://huggingface.co/datasets/{CHIRTS_REPO}",
                        "title": f"CHIRTS-ERA5 daily Zarr ({V['array']})",
                    }
                ],
            },
            {
                "id": "heatwaves",
                "description": "Whole-year percentile thresholds over the baseline, "
                "strict exceedance, spells within each calendar month.",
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
                "processing_steps": ["heatwaves"],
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


def refresh_metadata():
    """Bring the indicator attributes (units, long names) of an existing store to
    the current definitions and re-consolidate. Rewrites ``zarr.json`` files
    only, never a chunk; run ``write_card`` and ``write_cdh`` after it.
    """
    _inputs()
    root = C.open_store_rw(URL)
    changed = Q.refresh_indicator_attrs(
        root, VAR, _percentiles(), _var_attrs(), what=V["what"], min_spell=MIN_SPELL
    )
    C.consolidate(URL)
    log.info(
        "refresh_metadata: %d array(s) changed%s",
        len(changed),
        f": {', '.join(changed)}" if changed else "",
    )


def update():
    """Add new months and recompute the last ``RECOMPUTE_MONTHS`` with the stored
    thresholds.

    Spells are cut at month ends, so a month depends only on its own days: no
    look-back is needed. Re-pins CHIRTS-ERA5 to its current revision.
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
    C.extend_time(root, months, ())
    tl = C.TileLog(TILE_LOG)
    done = tl.done(step)
    cube = _open(pins)
    t0, t1 = Q.day_range(cube, months[rows])
    dates = cube.dates[t0:t1]
    ps = _percentiles()
    log.info(
        "update: months %s..%s (recompute from %s)", *pins["months"], months[start]
    )
    for tile in C.tiles(area):
        if tile.key in done:
            continue
        if not tl.done(f"p{ps[0]}").get(tile.key, {}).get("land_cells"):
            tl.mark(step, tile.key, {})
            continue
        ry, rx = _rows(tile, area)
        th = np.stack([root[Q.name(VAR, "threshold", p)][ry, rx] for p in ps])
        raw = Q.read_days(cube, t0, t1, tile, WORKERS)
        res = H.monthly_indices(
            raw, cube.fill, dates, months[rows], H.exceed_min(th, cube.scale), MIN_SPELL
        )
        _write_indices(root, ry, rx, res, th, ps, rows)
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
        heatwaves,
        verify,
        write_sources,
        write_card,
        write_cdh,
        on_request=(update, refresh_metadata, publish_plan, publish),
    )
