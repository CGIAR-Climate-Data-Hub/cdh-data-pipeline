"""Monthly cold and frost indicators from CHIRTS-ERA5 Tmin on the CHIRPS v3 grid -> Zarr cube.

Builds ``cold-extremes-chirts-era5-monthly``: cold days and cold spells below
whole-year percentile thresholds of the daily minimum temperature, frost days
and frost spells (below 0 degC) and the month's lowest Tmin (TNn). The method
and the code are those of the Tmin heatwave recipe (``recipes/heatwave.py``),
on the lower tail.

Run from the repo root: uv run --env-file .env recipes/cold_extremes.py
A bare run does the whole build and can be stopped and started again: every
tile is recorded in ``tiles.json`` when it is finished. Individual steps:

    uv run recipes/cold_extremes.py inspect        # pin the CHIRTS revision, find the months
    uv run recipes/cold_extremes.py cold           # thresholds and indicators, tile by tile
    uv run recipes/cold_extremes.py verify
    uv run recipes/cold_extremes.py update         # new and recent months (never in a bare run)
    uv run recipes/cold_extremes.py publish_plan   # what publish would send (never in a bare run)
    uv run recipes/cold_extremes.py publish

Method: see :mod:`cdh_data_pipeline.cold_cube` and
:mod:`cdh_data_pipeline.heatwave`. Per cell one whole-year threshold per
percentile (R type 7 quantile of the 1991-2020 daily Tmin); days strictly below
it are cold, days strictly below 0 degC are frost days; spells of at least 3
days are counted within each calendar month.

Settings come from environment variables:

``CE_OUTPUT``       folder for the store and its sidecars.
``CE_BBOX``         ``W,S,E,N`` to build only part of the grid (pilots).
``CE_PERCENTILES``  comma-separated percentiles, default ``10,15,20``.
                    Percentiles already in the store are always kept.
``CE_THROUGH``      ``YYYY-MM``: last month to build (default: the latest month
                    complete in CHIRTS-ERA5).
``CE_CHIRTS_REVISION``  CHIRTS repo revision for ``inspect`` (default: the
                    current one). ``update`` always moves to the current one.
``CE_WORKERS``      parallel reads (default 8).
``CE_HF_REPO``      Hugging Face dataset repo (default ``CGIAR-CDH/<dataset>``).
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
from cdh_data_pipeline import cold_cube as K
from cdh_data_pipeline import heatwave as H
from cdh_data_pipeline import heatwave_cube as Q
from cdh_data_pipeline import spei_cube as C
from cdh_data_pipeline.spei import complete_months, days_in_month

VAR = K.VAR
ARRAY = "Tmin"
TEMPERATURE = "daily minimum temperature"
TITLE = "Cold extremes (daily minimum temperature) monthly from CHIRTS-ERA5"
KEYWORDS = ["cold extremes", "cold days", "frost days", "cold spells", "TNn", "Tmin"]

DATASET = "cold-extremes-chirts-era5-monthly"
OUTPUT = os.environ.get("CE_OUTPUT", f"output/{DATASET}")
STORE_NAME = f"{DATASET}.zarr"
URL = f"{OUTPUT}/{STORE_NAME}"
INPUTS = f"{OUTPUT}/inputs.json"
TILE_LOG = f"{OUTPUT}/tiles.json"

BBOX = (
    tuple(float(v) for v in os.environ["CE_BBOX"].split(","))
    if os.environ.get("CE_BBOX")
    else None
)
#: Percentiles asked for in this run; ``_percentiles()`` adds those in the store.
REQUESTED_PERCENTILES = tuple(
    int(p)
    for p in os.environ.get("CE_PERCENTILES", ",".join(map(str, K.PERCENTILES))).split(
        ","
    )
)
THROUGH = os.environ.get("CE_THROUGH")
CHIRTS_REVISION = os.environ.get("CE_CHIRTS_REVISION")
WORKERS = int(os.environ.get("CE_WORKERS", "8"))

BASELINE = H.BASELINE
MIN_SPELL = H.MIN_SPELL
#: Months recomputed by ``update`` behind the last one: CHIRTS-ERA5 follows
#: ERA5, whose preliminary days are replaced by final ones a few months later.
RECOMPUTE_MONTHS = 3
#: ``verify`` reports cell-months whose TNn is below this (degC); values are
#: kept as published.
IMPLAUSIBLE_TNN = -90.0
#: ``verify`` also reports tropical cells (|lat| below ``TROPICAL_LAT``) whose
#: TNn is below ``TROPICAL_TNN`` (degC), such as the Fiji defect; report only.
TROPICAL_LAT = 25.0
TROPICAL_TNN = -40.0
#: Most cells listed in ``verify.json`` per low-TNn report (the count is complete).
MAX_LISTED = 1000

CHIRTS_REPO = "CGIAR-CDH/chirts-era5-daily"
CHIRTS_STORE = "chirts-era5-daily.zarr"
CHIRPS_GRID = GridSpec(height=2400, width=7200, res=0.05, north=60.0, nodata=-9999.0)

HF_REPO = os.environ.get("CE_HF_REPO", f"CGIAR-CDH/{DATASET}")
HF_SIDECARS = ("README.md", "sources.json", "inputs.json", f"{DATASET}.yaml")

THRESHOLD_METHOD = (
    "one threshold per cell for the whole year: R type 7 quantile (linear "
    f"interpolation) of all daily values of {BASELINE[0]}-{BASELINE[1]}"
)
EXCEEDANCE = "strictly below the threshold (<)"
FROST_RULE = "Tmin strictly below 0 degC (<), as the ETCCDI frost days (FD)"
SPELL_RULE = (
    f"at least {MIN_SPELL} consecutive days below the threshold within the "
    "calendar month; a spell is cut at the month's end"
)

#: CHC's description of CHIRTS-ERA5 (https://www.chc.ucsb.edu/data/chirts-era5).
CHIRTS_DESCRIPTION = (
    "CHIRTS-ERA5 is a high resolution temperature monitoring dataset that corrects "
    "for monthly biases in low latency daily ECMWF ERA5 reanalysis data, relative "
    "to the validated station-and-satellite blended CHIRTSmax Climate Data Record."
)
#: Credit and terms of CHIRTS-ERA5 for the card's Attribution section and the
#: CDH record (as in the heatwave recipe).
CHIRTS_ATTRIBUTION = (
    "CHIRTS-ERA5 temperature by the Climate Hazards Center, UC Santa Barbara, "
    "licensed under CC BY 4.0 (https://www.chc.ucsb.edu/data/chirts-era5)"
)

#: Known CHIRTS-ERA5 Tmin defects (card caveat); figures from verify.json of the
#: global build (1981-01 to 2026-10).
BAD_CELLS = (
    "CHIRTS-ERA5 has physically implausible Tmin values in a few cells: 102 land "
    "cells in Fiji (16-21 S, around 180 degrees) have impossible Tmin every "
    "January-March, with TNn as low as about -68 degC; single coastal cells in "
    "Gujarat (22.225 N, 72.475 E; 31 months, lowest TNn -99.8 degC), on the Sulu "
    "Sea coast (5.975 N, 121.525 E; 5 months, lowest TNn -91.2 degC) and in "
    "southeast Alaska (56.0 N, 134.1 W) are also affected (the same cells are "
    "flagged in the CDH warm-night dataset). The values are in the CHC CHIRTS-ERA5 "
    "GeoTIFFs themselves and are kept as they are; thresholds, cold days, frost "
    "days and TNn in these cells are not meaningful."
)

#: (use, reason) shown under "Not suitable for" in the card and written to
#: ``cdh.usage.not_recommended_for`` in the CDH record.
NOT_SUITABLE = [
    (
        "Frost damage to a crop without a crop calendar",
        (
            "frost matters only while the crop is in the field and sensitive; the "
            "indicators count all days of the calendar month"
        ),
    ),
    (
        "Ground or canopy frost",
        (
            "Tmin is 2 m air temperature; surfaces and crop canopies can be several "
            "degrees colder on clear, calm nights"
        ),
    ),
    (
        "Attributing trends in cold extremes",
        (
            "CHIRTS-ERA5 follows ERA5 day to day around a fixed CHIRTS climatology, "
            "so changes after 2010 may include ERA5 drift"
        ),
    ),
    (
        "Plot-scale or field-scale analysis",
        "cells are 0.05 degree (about 5.5 km)",
    ),
]
CHIRTS_CITATION = """\
* Climate Hazards Center, University of California, Santa Barbara (2025).
  CHIRTS-ERA5 Data Repository. https://doi.org/10.15780/G2F08J. Data accessed
  on {accessed}.
* Verdin, A., Funk, C., Peterson, P., Landsfeld, M., Tuholske, C. & Grace, K.
  (2020). Development and validation of the CHIRTS-daily quasi-global
  high-resolution daily temperature data set. Sci. Data 7, 303.
  https://doi.org/10.1038/s41597-020-00643-7
* Funk, C., Peterson, P., Peterson, S., Shukla, S., Davenport, F., Michaelsen,
  J., et al. (2019). A high-resolution 1983-2016 Tmax climate data record based
  on infrared temperatures and stations by the Climate Hazard Center. J.
  Climate 32, 5639-5658. https://doi.org/10.1175/JCLI-D-18-0698.1
* Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Horanyi, A.,
  Munoz-Sabater, J., et al. (2020). The ERA5 global reanalysis. Q. J. R.
  Meteorol. Soc. 146, 1999-2049. https://doi.org/10.1002/qj.3803
"""
METHOD_CITATION = """\
* IPCC (2021). Annex VI: Climatic Impact-driver and Extreme Indices. In Climate
  Change 2021: The Physical Science Basis. Contribution of Working Group I to
  the Sixth Assessment Report of the Intergovernmental Panel on Climate Change.
  Cambridge University Press, 2205-2214.
  https://doi.org/10.1017/9781009157896.020
* Lavaysse, C., Cammalleri, C., Dosio, A., van der Schrier, G., Toreti, A. &
  Vogt, J. (2018). Towards a monitoring system of temperature extremes in
  Europe. Nat. Hazards Earth Syst. Sci. 18, 91-104.
  https://doi.org/10.5194/nhess-18-91-2018
* Jackson, N. D., Konar, M., Debaere, P. & Sheffield, J. (2021). Crop-specific
  exposure to extreme temperature and moisture for the globe for the last half
  century. Environ. Res. Lett. 16, 064006.
  https://doi.org/10.1088/1748-9326/abf8e0
* Zhang, X., Hegerl, G., Zwiers, F. W. & Kenyon, J. (2005). Avoiding
  inhomogeneity in percentile-based indices of temperature extremes. J.
  Climate 18, 1641-1651. https://doi.org/10.1175/JCLI3366.1
"""
METHOD_DOIS = [
    "10.1017/9781009157896.020",  # IPCC AR6 WGI Annex VI
    "10.5194/nhess-18-91-2018",  # Lavaysse et al. 2018
    "10.1088/1748-9326/abf8e0",  # Jackson et al. 2021
    "10.1175/JCLI3366.1",  # Zhang et al. 2005
]
#: Organisation that produces, licenses and maintains the dataset.
PRODUCER = "Alliance of Bioversity International and CIAT"
#: CDH record ``version``: a counter, since the dataset has no source version.
RECORD_VERSION = "1"
CDH_STANDARD = "v0.5.0"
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


def _check_dataset(attrs: dict, where: str) -> None:
    got = attrs.get("id", attrs.get("dataset"))
    if got is not None and got != DATASET:
        raise SystemExit(f"{where} is for {got}, not {DATASET}")


@cache
def _percentiles() -> tuple[int, ...]:
    """``CE_PERCENTILES`` plus the percentiles already in the store, sorted."""
    attrs = _store_attrs()
    _check_dataset(attrs, URL)
    stored = tuple(int(p) for p in attrs.get("percentiles", []))
    ps = tuple(sorted({*REQUESTED_PERCENTILES, *stored}))
    log.info(
        "percentiles %s (CE_PERCENTILES %s, in the store %s)",
        list(ps),
        list(REQUESTED_PERCENTILES),
        list(stored),
    )
    if dropped := sorted(set(stored) - set(REQUESTED_PERCENTILES)):
        log.warning(
            "CE_PERCENTILES leaves out percentile(s) %s that the store already has; "
            "keeping them",
            dropped,
        )
    return ps


def _inputs() -> dict:
    if not Path(INPUTS).exists():
        raise SystemExit(f"{INPUTS} missing: run the inspect step first")
    pins = json.loads(Path(INPUTS).read_text())
    _check_dataset(pins, INPUTS)
    return pins


def _months(pins: dict) -> np.ndarray:
    first, last = pins["months"]
    return np.arange(
        np.datetime64(first, "M"), np.datetime64(last, "M") + np.timedelta64(1, "M")
    )


def _open(pins: dict) -> C.DailyCube:
    return C.DailyCube(C.open_http_group(pins["chirts"]["url"]), ARRAY, CHIRPS_GRID)


def _resolve_inputs(revision: str | None = None) -> dict:
    """Pin CHIRTS-ERA5 to ``revision`` (default: the current one); find the months."""
    rev = revision or C.hf_revision(CHIRTS_REPO)
    url = C.hf_store_url(CHIRTS_REPO, rev, CHIRTS_STORE)
    t = C.DailyCube(C.open_http_group(url), ARRAY, CHIRPS_GRID)
    months = complete_months(t.dates)
    if THROUGH:
        months = months[months <= np.datetime64(THROUGH, "M")]
    return {
        "resolved": _today(),
        "dataset": DATASET,
        "variable": VAR,
        "chirts": {
            "repo": CHIRTS_REPO,
            "revision": rev,
            "url": url,
            "array": ARRAY,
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
        "title": TITLE,
        "institution": PRODUCER,
        "source": f"CHIRTS-ERA5 daily {ARRAY}",
        "references": "IPCC AR6 WGI Annex VI (2021); Lavaysse et al. (2018), Nat. "
        "Hazards Earth Syst. Sci. 18:91-104; Verdin et al. (2020), Sci. Data 7:303",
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
        "frost_rule": FROST_RULE,
        "spell_rule": SPELL_RULE,
        "min_spell_length": MIN_SPELL,
        "build_complete": False,
    }


def _var_attrs() -> dict:
    out = {}
    for p in _percentiles():
        th = K.name("threshold", p)
        out[th] = {
            "long_name": f"{p}th percentile of the {TEMPERATURE}, "
            f"{BASELINE[0]}-{BASELINE[1]}, whole year",
            "units": "degC",
            "comment": THRESHOLD_METHOD + ".",
        }
        for ind in H.INDICATORS:
            out[K.name(ind, p)] = {
                "comment": f"Days with Tmin {EXCEEDANCE} {th}; spells: {SPELL_RULE}.",
            }
    for ind in H.INDICATORS:
        out[K.name(ind)] = {
            "comment": f"Frost days: {FROST_RULE}; spells: {SPELL_RULE}."
        }
    out["tnn"] = {
        "comment": "Lowest daily Tmin of the month over its valid days (monthly "
        "ETCCDI TNn)."
    }
    return out


def _rows(tile: C.Window, area: C.Window) -> tuple[slice, slice]:
    """Slices of ``tile`` inside the store, whose origin is ``area``."""
    return (
        slice(tile.row0 - area.row0, tile.row1 - area.row0),
        slice(tile.col0 - area.col0, tile.col1 - area.col0),
    )


def _cold(raw, fill, scale, dates, months, th):
    """Cold, frost and TNn indicators from the raw record, negated in place."""
    np.negative(raw, out=raw)  # tmin < t  <=>  -tmin > -t: the heatwave code
    return K.monthly_cold(raw, K.neg_fill(fill), dates, months, th, scale, MIN_SPELL)


def _write(root, ry, rx, res, th, percentiles, rows=slice(None)) -> None:
    """Write the indicators; cold indicators need a threshold."""
    for nm, a in K.encode(res, th, percentiles).items():
        root[nm][rows, ry, rx] = a


def _tile_cold(root, tile, area, raw, dates, months, cube, percentiles) -> dict:
    """Thresholds from the baseline and indicators for every month of one tile."""
    ry, rx = _rows(tile, area)
    th = H.thresholds(raw, cube.fill, cube.scale, dates, BASELINE, percentiles)
    for p, t in zip(percentiles, th):
        root[K.name("threshold", p)][ry, rx] = t
    # Cold days from the thresholds exactly as stored, so that ``update``, which
    # reads them back, reproduces these values bit for bit.
    res = _cold(raw, cube.fill, cube.scale, dates, months, th)
    _write(root, ry, rx, res, th, percentiles)
    ok = np.isfinite(th[0])
    info = {
        f"p{p}": round(float(np.median(t[ok])), 2) if ok.any() else None
        for p, t in zip(percentiles, th)
    }
    has = res["tnn"] != K.TNN_FILL
    info["lowest_tnn"] = (
        round(float(res["tnn"][has].min()) * K.TNN_SCALE, 1) if has.any() else None
    )
    return info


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
        DATASET,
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
    root = K.create_store(
        C.cube_store_url(URL),
        grid,
        months,
        _percentiles(),
        _root_attrs(grid, months),
        _var_attrs(),
        min_spell=MIN_SPELL,
    )
    if root["time"].shape[0] != len(months):
        raise SystemExit(
            f"store has {root['time'].shape[0]} months, inputs.json {len(months)}: "
            "run update instead"
        )


def cold():
    """Thresholds and indicators, tile by tile; finished tiles are skipped.

    Each tile reads the daily record once. A tile is redone whole (all
    percentiles, frost and TNn) when a percentile is missing from it.
    """
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    cube = _open(pins)
    t0, t1 = Q.day_range(cube, months)
    dates = cube.dates[t0:t1]
    ps = _percentiles()
    steps = [f"p{p}" for p in ps]
    tiles = C.tiles(area)
    todo = [t for t in tiles if any(t.key not in tl.done(s) for s in steps)]
    log.info(
        "cold: %d tile(s) to do of %d; %d days (%s..%s)",
        len(todo),
        len(tiles),
        t1 - t0,
        dates[0],
        dates[-1],
    )
    for n, tile in enumerate(todo, 1):
        raw = Q.read_days(cube, t0, t1, tile, WORKERS)
        land = int((raw != cube.fill).any(0).sum())
        info = {"land_cells": land}
        if land:
            info.update(_tile_cold(root, tile, area, raw, dates, months, cube, ps))
        del raw
        for s in steps:
            tl.mark(s, tile.key, info)
        log.info("  tile %s (%d/%d): %s", tile.key, n, len(todo), info)
    C.consolidate(URL)


CHECKS = (
    "values_without_threshold",
    "threshold_without_values",
    "days_above_month_length",
    "spells_longer_than_days",
    "spell_count_inconsistent",
    "spell_mean_out_of_range",
    "threshold_not_increasing",
    "cold_days_not_increasing",
)
FROST_CHECKS = (
    "frost_or_tnn_partly_filled",
    "cold_value_without_frost_value",
    "days_above_month_length",
    "spells_longer_than_days",
    "spell_count_inconsistent",
    "spell_mean_out_of_range",
    "frost_days_without_negative_tnn",
    "negative_tnn_without_frost_days",
)


def _spell_checks(s, has, e, c, mx, mean, ndays) -> None:
    """The checks shared by the cold and frost families, added to ``s``."""
    s["days_above_month_length"] += int((has & (e > ndays)).sum())
    s["spells_longer_than_days"] += int((has & ((mx > e) | (c * MIN_SPELL > e))).sum())
    s["spell_count_inconsistent"] += int(
        (has & (((c > 0) & (mx < MIN_SPELL)) | ((c == 0) & (mx + mean > 0)))).sum()
    )
    s["spell_mean_out_of_range"] += int(
        (has & (c > 0) & ((mean < 10 * MIN_SPELL) | (mean > 10 * mx))).sum()
    )


def _tally(s, has, e, nd, base, recent) -> None:
    """Cold (frost) days and days with a value, in the baseline and from 2011."""
    s["cold_days_baseline"] += int(np.where(has, e, 0)[base].sum())
    s["days_baseline"] += int(np.where(has, nd, 0)[base].sum())
    s["cold_days_2011_on"] += int(np.where(has, e, 0)[recent].sum())
    s["days_2011_on"] += int(np.where(has, nd, 0)[recent].sum())


def _low_cells(rep, bad, tnn, lat, lon, months) -> None:
    """Add the cells (and their months) where ``bad`` (M, y, x) to ``rep``."""
    if not bad.any():
        return
    rep["cell_months"] += int(bad.sum())
    for y, x in zip(*np.nonzero(bad.any(0))):
        b = bad[:, y, x]
        rep["cells"].append(
            {
                "lat": round(float(lat[y]), 3),
                "lon": round(float(lon[x]), 3),
                "lowest_tnn": round(float(tnn[b, y, x].min()) * K.TNN_SCALE, 1),
                "months": [str(m) for m in months[b]],
            }
        )


def _listed(rep: dict) -> dict:
    """``rep`` with the cell count, and the coldest ``MAX_LISTED`` cells listed."""
    cells = sorted(rep["cells"], key=lambda c: c["lowest_tnn"])
    return {
        **rep,
        "cells_count": len(cells),
        "cells_listed": min(len(cells), MAX_LISTED),
        "cells": cells[:MAX_LISTED],
    }


def _read(root, ind, p, ry, rx) -> np.ndarray:
    return root[K.name(ind, p)][:, ry, rx].astype("i4")


def verify():
    """Check the indicators against each other, the thresholds and the land mask;
    report implausibly low TNn (kept as published).

    Sets ``build_complete`` when nothing is wrong.
    """
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    ps = _percentiles()
    all_tiles = C.tiles(area)
    lat, lon = root["lat"][:], root["lon"][:]
    report, problems = {}, []
    for p in ps:
        missing = [t.key for t in all_tiles if t.key not in tl.done(f"p{p}")]
        if missing:
            problems.append(f"p{p}: {len(missing)} tile(s) not done")
    years = months.astype("datetime64[Y]").astype(int) + 1970
    base = (years >= BASELINE[0]) & (years <= BASELINE[1])
    recent = years >= 2011
    ndays = days_in_month(months)[:, None, None]

    def new(checks):
        return {
            "land": 0,
            "cell_months_without_value": 0,
            "cold_days_baseline": 0,
            "days_baseline": 0,
            "cold_days_2011_on": 0,
            "days_2011_on": 0,
            "cell_months_with_spell": 0,
            "longest_spell": 0,
            **{k: 0 for k in checks},
        }

    stats = {
        p: {**new(CHECKS), "threshold_min": np.inf, "threshold_max": -np.inf}
        for p in ps
    }
    frost = {**new(FROST_CHECKS), "cells_with_frost": 0}
    low = {"cell_months": 0, "cells": [], "lowest_tnn": None, "lowest_at": None}
    tropical = {"cell_months": 0, "cells": []}
    for tile in all_tiles:
        ry, rx = _rows(tile, area)
        tnn = root["tnn"][:, ry, rx].astype("i4")
        fa = {ind: _read(root, ind, None, ry, rx) for ind in H.INDICATORS}
        fhas = fa["exceed_days"] != K.U8_FILL
        thas = tnn != K.TNN_FILL
        if (
            not (fhas.any() or thas.any())
            and not np.isfinite(root[K.name("threshold", ps[0])][ry, rx]).any()
        ):
            continue
        nd = np.broadcast_to(ndays, tnn.shape)

        # frost and TNn
        fe = fa["exceed_days"]
        frost["land"] += int(thas.any(0).sum())
        frost["cells_with_frost"] += int((fhas & (fe > 0)).any(0).sum())
        frost["frost_or_tnn_partly_filled"] += int(
            np.logical_or.reduce(
                [(a != Q.INDICATOR_ARRAYS[ind][1]) != thas for ind, a in fa.items()]
            ).sum()
        )
        _spell_checks(
            frost, fhas, fe, fa["spell_count"], fa["spell_max"], fa["spell_mean"], ndays
        )
        frost["frost_days_without_negative_tnn"] += int(
            (fhas & (fe > 0) & (tnn >= 0)).sum()
        )
        frost["negative_tnn_without_frost_days"] += int(
            (fhas & (fe == 0) & (tnn < 0)).sum()
        )
        frost["cell_months_with_spell"] += int((fhas & (fa["spell_count"] > 0)).sum())
        frost["longest_spell"] = max(
            frost["longest_spell"], int(np.where(fhas, fa["spell_max"], 0).max())
        )
        _tally(frost, fhas, fe, nd, base, recent)
        if thas.any():
            lo = int(tnn[thas].min())
            if low["lowest_tnn"] is None or lo * K.TNN_SCALE < low["lowest_tnn"]:
                t, y, x = np.unravel_index(
                    np.argmin(np.where(thas, tnn, 1 << 20)), tnn.shape
                )
                low["lowest_tnn"] = round(lo * K.TNN_SCALE, 1)
                low["lowest_at"] = {
                    "lat": round(float(lat[ry][y]), 3),
                    "lon": round(float(lon[rx][x]), 3),
                    "month": str(months[t]),
                }
        cold_tnn = thas & (tnn * K.TNN_SCALE < IMPLAUSIBLE_TNN)
        _low_cells(low, cold_tnn, tnn, lat[ry], lon[rx], months)
        in_tropics = (np.abs(lat[ry]) < TROPICAL_LAT)[None, :, None]
        trop = thas & in_tropics & (tnn * K.TNN_SCALE < TROPICAL_TNN)
        _low_cells(tropical, trop, tnn, lat[ry], lon[rx], months)
        # cold days, per percentile
        prev = None
        for p in ps:
            s = stats[p]
            th = root[K.name("threshold", p)][ry, rx]
            land = np.isfinite(th)
            a = {ind: _read(root, ind, p, ry, rx) for ind in H.INDICATORS}
            e = a["exceed_days"]
            has = e != K.U8_FILL
            s["land"] += int(land.sum())
            s["cell_months_without_value"] += int((~has & land).sum())
            s["values_without_threshold"] += int((has & ~land).sum())
            s["threshold_without_values"] += int((land & ~has.any(0)).sum())
            frost["cold_value_without_frost_value"] += int((has & ~fhas).sum())
            _spell_checks(
                s, has, e, a["spell_count"], a["spell_max"], a["spell_mean"], ndays
            )
            _tally(s, has, e, nd, base, recent)
            s["cell_months_with_spell"] += int((has & (a["spell_count"] > 0)).sum())
            s["longest_spell"] = max(
                s["longest_spell"], int(np.where(has, a["spell_max"], 0).max())
            )
            if land.any():
                s["threshold_min"] = min(s["threshold_min"], float(th[land].min()))
                s["threshold_max"] = max(s["threshold_max"], float(th[land].max()))
            if prev is not None:
                pth, pe = prev
                both = land & np.isfinite(pth)
                s["threshold_not_increasing"] += int((both & (th < pth)).sum())
                s["cold_days_not_increasing"] += int((has & (pe >= 0) & (e < pe)).sum())
            prev = (th, np.where(has, e, -1))

    def share(s):
        s["cold_share_baseline"] = round(
            s.pop("cold_days_baseline") / max(s["days_baseline"], 1), 5
        )
        s["cold_share_2011_on"] = round(
            s.pop("cold_days_2011_on") / max(s["days_2011_on"], 1), 5
        )

    for p in ps:
        s = stats[p]
        share(s)
        for k in ("threshold_min", "threshold_max"):
            s[k] = round(s[k], 2) if np.isfinite(s[k]) else None
        report[f"p{p}"] = s
        problems += [f"p{p}: {k} = {s[k]}" for k in CHECKS if s[k]]
    share(frost)
    frost["frost_share_baseline"] = frost.pop("cold_share_baseline")
    frost["frost_share_2011_on"] = frost.pop("cold_share_2011_on")
    report["frost"] = frost
    problems += [f"frost: {k} = {frost[k]}" for k in FROST_CHECKS if frost[k]]
    note = "reported only; values are kept as published in CHIRTS-ERA5"
    report[f"tnn_below_{abs(IMPLAUSIBLE_TNN):g}_degC"] = {
        "note": note,
        **_listed(low),
    }
    report[f"tropics_tnn_below_{abs(TROPICAL_TNN):g}_degC"] = {
        "note": f"cells with |lat| < {TROPICAL_LAT:g}; {note}",
        **_listed(tropical),
    }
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
            "frost_rule": FROST_RULE,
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


def _fill(text: str) -> str:
    return textwrap.fill(text, 78, subsequent_indent="  ", break_on_hyphens=False)


def _caveats() -> list[str]:
    lo = _percentiles()[0]
    return [
        _fill(
            "Tmin is the 2 m air temperature. On clear, calm nights the ground and "
            "crop canopies can be several degrees colder than the air at 2 m, so "
            "`frost_days` misses part of the ground and canopy frost that damages "
            "crops."
        ),
        _fill(
            "The percentile thresholds are whole-year: one threshold per cell for all "
            "days of the year. At mid- and high latitudes the cold days therefore "
            "fall in the coldest season. In the tropics, where the year has little "
            f"temperature range, p{lo} cold days are cold relative to the cell's own "
            "climate and are not frost: in the Congo basin the "
            f"p{lo} threshold is about 21 degC. Thresholds differ between cells."
        ),
        _fill(
            "CHIRTS-ERA5 Tmin depends on the ERA5 diurnal temperature range, so "
            "errors in that range go into Tmin and into these indicators. The "
            "published validation of CHIRTS covers only the hottest months, not the "
            "cold tail used here."
        ),
        _fill(
            "Frost matters for crops only while a sensitive crop is in the field. "
            "The indicators count every day of the calendar month; combine them "
            "with a crop calendar (Jackson et al. 2021 count cold days below the "
            "lower of 0 degC and a crop-specific minimum temperature, over the crop's "
            "growing season)."
        ),
        _fill(
            "Spells are cut at the month's end, as in the CDH heatwave datasets: a "
            "spell from 30 January to 3 February counts as 2 cold days in January "
            "(too short for a spell) and a 3-day spell in February. Long spells that "
            "cross a month boundary are therefore split, and `spell_count`, "
            "`spell_mean` and `spell_max` describe the part inside each month."
        ),
        _fill(
            "A day is cold only when Tmin is strictly below the threshold, and a "
            "frost day only when Tmin is strictly below 0 degC (as the ETCCDI FD). "
            "CHIRTS-ERA5 is stored in steps of 0.1 degC, so many days equal the "
            "threshold exactly and are not counted, and the share of cold days in "
            f"{BASELINE[0]}-{BASELINE[1]} is slightly below p/100. A Tmin of exactly "
            "0.0 degC is not a frost day."
        ),
        _fill(
            f"Thresholds come from {BASELINE[0]}-{BASELINE[1]}. Inside that period "
            "the share of cold days is close to p/100 by construction; outside it, "
            "the sampling error of the threshold slightly inflates the counts "
            "(Zhang et al. 2005). No bootstrap correction is applied."
        ),
        _fill(
            f"The {MIN_SPELL}-day minimum follows the cold waves of Lavaysse et al. "
            "(2018): at least 3 consecutive days with both Tmin and Tmax below their "
            "calendar-day 10th percentiles (1995-2015, October-March). Here only Tmin "
            "is used, with whole-year thresholds and in all months."
        ),
        _fill(
            'IPCC AR6 WGI Annex VI (Table AVI.1) defines FD as "Number of frost days: '
            'annual count of days when TN (daily minimum temperature) <0°C", TNn '
            'as "Monthly minimum value of daily minimum temperature" and CSDI as '
            '"Cold spell duration index: annual count of days with at least six '
            'consecutive days when TN <10th percentile". `frost_days` is a monthly '
            "count of FD days, not an annual one; `tnn` is TNn. The cold and frost "
            f"spells here need {MIN_SPELL} consecutive days, not CSDI's six, use "
            "whole-year thresholds and are counted per month, so they are not CSDI."
        ),
        _fill(
            "`spell_mean` and `spell_max` are 0 in months without a spell; use "
            "`spell_count` to tell them apart from short spells."
        ),
        _fill(BAD_CELLS),
        _fill(
            "Coastal cells on the Gulf of Fonseca (about 13.2 N, 87.7 W; Honduras, "
            "El Salvador, Nicaragua) have implausibly high Tmin in CHIRTS-ERA5 in "
            "2026 (see the CDH warm-night dataset). They raise TNn there and lower "
            "the cold-day counts; treat 2026 there with caution."
        ),
        _fill(
            "A missing day is neither cold nor a frost day and ends a spell; a "
            "cell-month without any valid day has no value. CHIRTS-ERA5 had no "
            f"missing days at the time of the build. Updates recompute the latest "
            f"{RECOMPUTE_MONTHS} months, because recent ERA5 days are revised."
        ),
        (
            f"Chunks are ({C.TIME_CHUNK} months, {C.TILE}, {C.TILE} cells), as the "
            "CDH SPEI, SPI and\n  heatwave cubes: regional time series are fast, "
            "global maps of a single month\n  are slower."
        ),
    ]


def write_card():
    """Hugging Face dataset card (README.md)."""
    pins = _inputs()
    grid, _ = _area()
    ps = _percentiles()
    first, last = pins["months"]
    pl = ", ".join(map(str, ps[:-1])) + f" and {ps[-1]}" if len(ps) > 1 else str(ps[0])
    nth = [f"{p}th" for p in ps]
    pct = (
        ", ".join(nth[:-1]) + f" and {nth[-1]} percentiles"
        if len(ps) > 1
        else f"{nth[0]} percentile"
    )
    lo = ps[0]
    url = f"https://huggingface.co/datasets/{HF_REPO}"
    region = "global " if BBOX is None else ""
    lats = f"{_lat_label(grid.south)} to {_lat_label(grid.north)}"
    caveat_lines = "\n".join(f"* {c}" for c in _caveats())
    unsuitable_lines = "\n".join(f"* {u}: {r}." for u, r in NOT_SUITABLE)
    text = f"""---
license: cc-by-4.0
pretty_name: {TITLE}
tags: [cold-extremes, frost, temperature, climate, monthly, gridded, zarr]
viewer: false
---

# {TITLE}

Monthly counts of cold days, frost days and their spells, and the month's
lowest minimum temperature, for every month from {first[:4]} to {last}, on the
{region}CHIRPS v3 grid (0.05 degree, {lats}), stored as a chunked Zarr v3
datacube. They are computed from CHIRTS-ERA5 {TEMPERATURE}. A cold day is one
with Tmin below the cell's {pct} of {BASELINE[0]}-{BASELINE[1]}; a
frost day one with Tmin below 0 degC; a spell is at least {MIN_SPELL}
consecutive such days within the month. Only land cells have values.

{CHIRTS_DESCRIPTION} (Climate Hazards Center)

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
| `tmin_cold_days_pNN` | 1 | uint8 | Number of cold days in the month: {TEMPERATURE} strictly below `tmin_threshold_pNN`. |
| `tmin_cold_spell_count_pNN` | 1 | uint8 | Number of cold spells ({MIN_SPELL} or more consecutive cold days) within the month. |
| `tmin_cold_spell_mean_pNN` | days | uint16 (scale 0.1) | Mean length of those spells, one decimal; 0 without a spell. |
| `tmin_cold_spell_max_pNN` | 1 | uint8 | Length of the longest cold spell, in days; 0 without a spell. |
| `tmin_threshold_pNN` | degC | float32 | The cell's NNth percentile of the daily Tmin of {BASELINE[0]}-{BASELINE[1]} (dims `lat`, `lon`). |

Frost (Tmin below 0 degC) and the lowest Tmin:

| Name | Unit | Type | Description |
|---|---|---|---|
| `frost_days` | 1 | uint8 | Number of frost days in the month: Tmin strictly below 0 degC (monthly ETCCDI FD). |
| `frost_spell_count` | 1 | uint8 | Number of frost spells ({MIN_SPELL} or more consecutive frost days) within the month. |
| `frost_spell_mean` | days | uint16 (scale 0.1) | Mean length of those spells, one decimal; 0 without a spell. |
| `frost_spell_max` | 1 | uint8 | Length of the longest frost spell, in days; 0 without a spell. |
| `tnn` | degC | int16 (scale 0.1) | Lowest daily Tmin of the month (monthly ETCCDI TNn). |
| `time`, `lat`, `lon` | {C.TIME_UNITS}, degree | int32, float64 | Coordinates; `time` is the first day of the month. |
| `time_bnds` | days | int32 | First and last day of each month. |
| `spatial_ref` | - | int32 | CRS information (EPSG:4326). |

The names contain `cold` and `frost` so that they cannot be confused with the
warm-night variables of the CDH dataset `heatwaves-tmin-chirts-era5-monthly`
(`tmin_exceed_days_pNN`, ...), which shares the grid, months and chunks.
Missing values: 255 (uint8), 65535 (uint16) and -32768 (`tnn`), decoded to NaN
by xarray. The counts have units `1`, so that xarray reads them as numbers and
not as time durations.

## Usage

```python
import xarray as xr

url = "{url}/resolve/main/{STORE_NAME}"
ds = xr.open_zarr(url, consolidated=True, chunks={{}})

# frost days per month at one location (El Alto, Bolivia)
ts = ds.frost_days.sel(lat=-16.5, lon=-68.2, method="nearest").load()

# cold days below p{lo} in January 2024 over Ukraine (lat runs north to south)
m = ds.tmin_cold_days_p{lo}.sel(time="2024-01-01", lat=slice(52, 45), lon=slice(22, 40)).load()

# the threshold behind it, and the lowest Tmin of the month
t = ds.tmin_threshold_p{lo}.sel(lat=slice(52, 45), lon=slice(22, 40)).load()
tnn = ds.tnn.sel(time="2024-01-01", lat=slice(52, 45), lon=slice(22, 40)).load()
```

Only the chunks needed for the selection are downloaded. The counts open as
float32 with NaN outside land; `*_spell_mean*` and `tnn` are decoded to days
and degC automatically (`scale_factor` 0.1).

## Caveats

{caveat_lines}

### Not suitable for

{unsuitable_lines}

## Provenance

* Temperature: CHIRTS-ERA5 daily {ARRAY}, from
  [{CHIRTS_REPO}](https://huggingface.co/datasets/{CHIRTS_REPO})
  (revision `{pins["chirts"]["revision"][:12]}`), read on the CHIRPS v3 grid (the
  same 0.05 degree cells; CHIRTS-ERA5 also covers 60-70 N, which is left out).
* Method: per cell, one threshold per percentile for the whole year, the R type 7
  quantile (linear interpolation) of all daily values of {BASELINE[0]}-{BASELINE[1]};
  a day is cold when Tmin is strictly below the threshold and a frost day when it
  is strictly below 0 degC; per calendar month, the cold (frost) days and the runs
  of at least {MIN_SPELL} consecutive cold (frost) days inside the month, their
  number, mean and maximum length; and the lowest Tmin of the month. The code is
  that of the CDH heatwave datasets, on the lower tail.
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


def _spell_variables(prefix: str, what: str) -> list[dict]:
    return [
        {
            "name": f"{prefix}spell_count",
            "description": f"Number of spells of at least {MIN_SPELL} consecutive "
            f"{what} within the month (cut at the month's end).",
            "data_type": "uint8",
            "unit": "1",
            "nodata": K.U8_FILL,
        },
        {
            "name": f"{prefix}spell_mean",
            "description": "Mean spell length within the month; uint16, "
            "scale_factor 0.1; 0 without a spell.",
            "data_type": "uint16",
            "unit": "days",
            "nodata": K.U16_FILL,
        },
        {
            "name": f"{prefix}spell_max",
            "description": "Length of the longest spell within the month, in days; "
            "0 without a spell.",
            "data_type": "uint8",
            "unit": "1",
            "nodata": K.U8_FILL,
        },
    ]


def write_cdh():
    """CDH metadata record (``<dataset>.yaml``), in the structure of the heatwave
    record."""
    import yaml

    pins = _inputs()
    grid, _ = _area()
    today = _today()
    ps = _percentiles()
    variables = []
    for p in ps:
        th = K.name("threshold", p)
        variables.append(
            {
                "name": K.name("exceed_days", p),
                "description": f"Number of cold days in the month: {TEMPERATURE} "
                f"strictly below {th}.",
                "data_type": "uint8",
                "unit": "1",
                "nodata": K.U8_FILL,
            }
        )
        for v in _spell_variables("tmin_cold_", "cold days"):
            variables.append({**v, "name": f"{v['name']}_p{p:02d}"})
        variables.append(
            {
                "name": th,
                "description": f"{p}th percentile (R type 7) of the {TEMPERATURE} "
                f"over all days of {BASELINE[0]}-{BASELINE[1]}; dimensions (lat, lon).",
                "data_type": "float32",
                "unit": "degC",
            }
        )
    variables.append(
        {
            "name": "frost_days",
            "description": "Number of frost days in the month: Tmin strictly below "
            "0 degC (monthly ETCCDI FD).",
            "data_type": "uint8",
            "unit": "1",
            "nodata": K.U8_FILL,
        }
    )
    variables += _spell_variables("frost_", "frost days")
    variables += [
        {
            "name": "tnn",
            "description": "Lowest daily Tmin of the month (monthly ETCCDI TNn); "
            "int16, scale_factor 0.1.",
            "data_type": "int16",
            "unit": "degC",
            "nodata": K.TNN_FILL,
        },
        {
            "name": "time_bnds",
            "description": f"First and last day of each month, as {C.TIME_UNITS}; "
            "dimensions (time, bnds).",
            "data_type": "int32",
            "unit": C.TIME_UNITS,
        },
    ]
    rec = {
        "cdh_schema_version": CDH_STANDARD,
        "extensions": [f"{CDH_BASE}/extensions/cdh/schema.json"],
        "id": DATASET,
        "title": TITLE,
        "version": RECORD_VERSION,
        "description": (
            f"Monthly cold days, frost days, their spells and the lowest Tmin from "
            f"CHIRTS-ERA5 {TEMPERATURE}. Per cell, one threshold per percentile "
            f"({', '.join(map(str, ps))}) for the whole year: the R type 7 quantile "
            f"of the daily values of {BASELINE[0]}-{BASELINE[1]}. Cold days are "
            f"strictly below it, frost days strictly below 0 degC; spells are at "
            f"least {MIN_SPELL} consecutive such days within the calendar month. "
            + CHIRTS_DESCRIPTION
        ),
        "license": "CC-BY-4.0",
        "attribution": CHIRTS_ATTRIBUTION,
        "resource_type": "dataset",
        "keywords": [*KEYWORDS, "temperature", "monthly", "gridded"],
        "contact": [
            {
                "organization": PRODUCER,
                "roles": ["licensor", "producer", "processor", "maintainer"],
                "url": "https://alliancebioversityciat.org/",
            }
        ],
        "citation": {
            "title": TITLE,
            "authors": [{"organization": PRODUCER}],
            "date": today[:4],
            "publisher": "Hugging Face",
            "url": f"https://huggingface.co/datasets/{HF_REPO}",
        },
        "related_publications": [
            {"doi": "10.15780/G2F08J"},  # CHIRTS-ERA5 data repository
            {"doi": "10.1038/s41597-020-00643-7"},  # Verdin et al. 2020
            {"doi": "10.1175/JCLI-D-18-0698.1"},  # Funk et al. 2019
            *({"doi": d} for d in METHOD_DOIS),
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
                        "title": f"CHIRTS-ERA5 daily Zarr ({ARRAY})",
                    }
                ],
            },
            {
                "id": "cold",
                "description": "Whole-year percentile thresholds over the baseline, "
                "strictly below; frost below 0 degC; spells within each calendar "
                "month; monthly minimum.",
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
                "processing_steps": ["cold"],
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
    """Bring the array attributes of an existing store to the current definitions
    and re-consolidate. Rewrites ``zarr.json`` files only, never a chunk; run
    ``write_card`` and ``write_cdh`` after it.
    """
    _inputs()
    root = C.open_store_rw(URL)
    changed = K.refresh_indicator_attrs(
        root, _percentiles(), _var_attrs(), min_spell=MIN_SPELL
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
        th = np.stack([root[K.name("threshold", p)][ry, rx] for p in ps])
        raw = Q.read_days(cube, t0, t1, tile, WORKERS)
        res = _cold(raw, cube.fill, cube.scale, dates, months[rows], th)
        _write(root, ry, rx, res, th, ps, rows)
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
        cold,
        verify,
        write_sources,
        write_card,
        write_cdh,
        on_request=(update, refresh_metadata, publish_plan, publish),
    )
