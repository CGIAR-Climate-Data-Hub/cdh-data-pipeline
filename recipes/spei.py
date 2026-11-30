"""Monthly SPEI on the CHIRPS v3 0.05 deg grid (60 N - 60 S) -> Zarr cube.

Run from the repo root: uv run --env-file .env recipes/spei.py
A bare run does the whole build and can be stopped and started again: every
tile is recorded in ``tiles.json`` when it is finished. Individual steps:

    uv run recipes/spei.py inspect          # pin the input revisions, find the months
    uv run recipes/spei.py monthly_inputs   # daily inputs -> monthly precip and PET
    uv run recipes/spei.py spei             # fit and transform, per window
    uv run recipes/spei.py verify
    uv run recipes/spei.py update           # new and recent months (never in a bare run)
    uv run recipes/spei.py publish_plan     # what publish would send (never in a bare run)
    uv run recipes/spei.py publish

Method: see :mod:`cdh_data_pipeline.spei` (ported from MOSAIC 27_spei.py).
SPEI = standard normal quantile of a generalized logistic distribution fitted per
cell and calendar month to the window sums of P - PET over 1991-2020.

Settings come from environment variables:

``SPEI_PET``      ``hargreaves`` (default; CHIRTS-ERA5 Tmax/Tmin) or ``agera5``
                  (AgERA5 FAO-56 Penman-Monteith ET0). The PET source is part
                  of the dataset id, so the two never share a store.
``SPEI_OUTPUT``   folder for the store and its sidecars.
``SPEI_BBOX``     ``W,S,E,N`` to build only part of the grid (pilots).
``SPEI_WINDOWS``  comma-separated windows in months, default ``3``. Windows
                  already in the store are always kept (see ``_windows``).
``SPEI_THROUGH``  ``YYYY-MM``: last month to build (default: the latest month
                  complete in every input).
``SPEI_WORKERS``  parallel reads per input (default 8).
``CDSAPI_KEY``    CDS key for AgERA5 (or ``~/.cdsapirc``).

Adding a window later (e.g. ``SPEI_WINDOWS=3,6,12``) adds its arrays and runs
only the ``spei`` step for it; the monthly inputs are reused from the store.
A run never drops a window: one left out of ``SPEI_WINDOWS`` is still built,
updated, verified and described.
"""

import json
import os
import re
import subprocess
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import numpy as np
import zarr

from cdh_data_pipeline import GridSpec, hf, log, run, write_json
from cdh_data_pipeline import spei as S
from cdh_data_pipeline import spei_cube as C

if "PET_SOURCE" in os.environ:
    raise SystemExit("set SPEI_PET (hargreaves or agera5), not PET_SOURCE")
PET = os.environ.get("SPEI_PET", "hargreaves")
if PET not in S.PET_METHODS:
    raise SystemExit(f"SPEI_PET must be one of {S.PET_METHODS}, not {PET!r}")

DATASET = f"spei-chirps-v3-{PET}-monthly"
OUTPUT = os.environ.get("SPEI_OUTPUT", f"output/{DATASET}")
STORE_NAME = f"{DATASET}.zarr"
URL = f"{OUTPUT}/{STORE_NAME}"
INPUTS = f"{OUTPUT}/inputs.json"
TILE_LOG = f"{OUTPUT}/tiles.json"

BBOX = (
    tuple(float(v) for v in os.environ["SPEI_BBOX"].split(","))
    if os.environ.get("SPEI_BBOX")
    else None
)
#: Windows asked for in this run; ``_windows()`` adds those already in the store.
REQUESTED_WINDOWS = tuple(
    int(w) for w in os.environ.get("SPEI_WINDOWS", "3").split(",")
)
THROUGH = os.environ.get("SPEI_THROUGH")
WORKERS = int(os.environ.get("SPEI_WORKERS", "8"))

#: WMO climatological standard normal; same as MOSAIC.
CALIBRATION = (1991, 2020)
#: Months recomputed by ``update`` behind the last one, because CHIRPS revises
#: its latest months after first release.
RECOMPUTE_MONTHS = 6

CHIRPS_REPO = "aaguilar90/chirps-v3-daily-rnl"
CHIRPS_STORE = "chirps-v3-daily-rnl.zarr"
CHIRTS_REPO = "aaguilar90/chirts-era5-daily"
CHIRTS_STORE = "chirts-era5-daily.zarr"

#: The target grid is the CHIRPS grid.
CHIRPS_GRID = GridSpec(height=2400, width=7200, res=0.05, north=60.0, nodata=-9999.0)

HF_REPO = os.environ.get("SPEI_HF_REPO", f"aaguilar90/{DATASET}")
HF_SIDECARS = ("README.md", "sources.json", "inputs.json", f"{DATASET}.yaml")

PET_TEXT = {
    "hargreaves": "Hargreaves-Samani reference evapotranspiration (FAO-56 eq. 52) "
    "from CHIRTS-ERA5 daily Tmax and Tmin",
    "agera5": "AgERA5 FAO-56 Penman-Monteith reference evapotranspiration, "
    "summed to months on its 0.1 deg grid and regridded bilinearly to 0.05 deg",
}
#: PET source as written in titles.
PET_LABEL = {"hargreaves": "Hargreaves", "agera5": "AgERA5"}
DISTRIBUTION = (
    "generalized logistic (the three-parameter log-logistic of the SPEI papers)"
)
FITTING = "unbiased probability-weighted moments (L-moments), Hosking 1990"

#: Dataset-card text per PET source.
PET_CARD = {
    "hargreaves": {
        # README intro: "... daily precipitation (RNL) minus <balance>."
        "balance": "Hargreaves-Samani reference evapotranspiration (FAO-56 eq. 52)\n"
        "from CHIRTS-ERA5 daily Tmax and Tmin",
        "pet_var": "Monthly Hargreaves-Samani reference evapotranspiration (FAO-56 "
        "eq. 52) from CHIRTS-ERA5 daily Tmax and Tmin.",
        "caveats": [
            (
                "Hargreaves-Samani PET uses only temperature and extraterrestrial\n"
                "  radiation. It ignores wind and humidity, so it can underestimate PET in\n"
                "  dry, windy regions, where the SPEI can differ from one based on FAO-56\n"
                "  Penman-Monteith PET. In dry seasons with rainfall near zero the SPEI\n"
                "  mostly follows PET."
            ),
        ],
        "caveats_after": [],
        "not_suitable": [],
    },
    "agera5": {
        "balance": "AgERA5 FAO-56 Penman-Monteith reference\nevapotranspiration (ET0)",
        "pet_var": "Monthly AgERA5 FAO-56 Penman-Monteith ET0, summed on its 0.1 "
        "degree grid and regridded bilinearly to 0.05 degree.",
        "caveats": [
            (
                "AgERA5 ET0 has a resolution of 0.1 degree. Its monthly sums are interpolated\n"
                "  bilinearly to the 0.05 degree cells, so variation of PET finer than 0.1 degree\n"
                "  is not represented; finer detail comes from CHIRPS rainfall only."
            ),
            (
                "A cell with no valid AgERA5 point among its four neighbours has no PET and so\n"
                "  no SPEI. This affects coasts, small islands and large lakes (for example the\n"
                "  Great Lakes and Lake Victoria)."
            ),
        ],
        "caveats_after": [
            (
                "The AgERA5 store on ECMWF's ARCO service is not versioned. `sources.json`\n"
                "  records its processing history; a later reprocessing by ECMWF cannot be\n"
                "  pinned to a revision."
            ),
        ],
        "not_suitable": [
            (
                "Cells without AgERA5 ET0 (coasts, small islands, large lakes)",
                "these cells have no PET and so no SPEI",
            ),
        ],
    },
}
#: (use, reason) shown under "Not suitable for" in the card and written to
#: ``cdh.usage.not_recommended_for`` in the CDH record.
NOT_SUITABLE = [
    (
        "Sub-monthly drought analysis",
        "the index is built from monthly sums over windows of several months",
    ),
    (
        "Field-level or station-level analysis",
        "cells are 0.05 degree (about 5.5 km) and PET comes from coarser grids",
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
#: Raise it for a new release (e.g. a refit or another calibration period), not
#: for monthly updates.
RECORD_VERSION = "1"
CDH_STANDARD = "v0.4.1"
CDH_BASE = (
    f"https://cgiar-climate-data-hub.github.io/cdh-metadata-standard/{CDH_STANDARD}"
)
MONTH_ABBR = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]

#: Credit line required by the Copernicus licence for modified C3S products.
#: The year is that of the access to AgERA5 (``resolved`` in ``inputs.json``).
COPERNICUS_ATTRIBUTION = (
    "Contains modified Copernicus Climate Change Service information {year}"
)


def agera5_version(history: str | None) -> dict:
    """Processor and version from the AgERA5 ARCO ``history`` attribute.

    ``Generated by `pragera5 run_daily_processing 2026-04-03` version 1.3.1,
    executed on 2026-04-10 08:14:27.9`` -> processor ``pragera5``, version
    ``1.3.1``, command and execution time. The string is kept verbatim as well;
    an unexpected form gives only ``history``.
    """
    out = {"history": history}
    m = re.fullmatch(
        r"Generated by `((\S+)[^`]*)` version (\S+), executed on (.+)", history or ""
    )
    if m:
        out.update(
            processor=m[2],
            version=m[3],
            command=m[1],
            executed=m[4].split(".")[0],
        )
    return out


def _attribution(pins: dict) -> str | None:
    if PET != "agera5":
        return None
    return COPERNICUS_ATTRIBUTION.format(year=pins["resolved"][:4])


# ------------------------------------------------------------- helpers


def _area():
    """Target grid of this run and its place in the global CHIRPS grid."""
    if BBOX is None:
        return CHIRPS_GRID, C.Window(0, CHIRPS_GRID.height, 0, CHIRPS_GRID.width)
    return C.subgrid(CHIRPS_GRID, BBOX)


@cache
def _windows() -> tuple[int, ...]:
    """``SPEI_WINDOWS`` plus the windows already in the store, sorted.

    A window once built is never dropped by leaving it out of ``SPEI_WINDOWS``:
    otherwise ``update`` would leave it stale and the card would omit it.
    """
    try:
        stored = zarr.open_group(C.cube_store_url(URL), mode="r").attrs.get(
            "spei_windows", []
        )
    except FileNotFoundError:
        stored = []
    stored = tuple(int(w) for w in stored)
    windows = tuple(sorted({*REQUESTED_WINDOWS, *stored}))
    from_store = sorted(set(stored) - set(REQUESTED_WINDOWS))
    log.info(
        "windows %s (SPEI_WINDOWS %s, in the store %s)",
        list(windows),
        list(REQUESTED_WINDOWS),
        list(stored),
    )
    if from_store:
        log.warning(
            "SPEI_WINDOWS leaves out window(s) %s that the store already has; "
            "keeping them",
            from_store,
        )
    return windows


def _inputs() -> dict:
    """The pinned inputs; every step refuses a folder made for the other PET source."""
    if not Path(INPUTS).exists():
        raise SystemExit(f"{INPUTS} missing: run the inspect step first")
    pins = json.loads(Path(INPUTS).read_text())
    if pins.get("pet_method") != PET:
        raise SystemExit(f"{INPUTS} is for PET {pins.get('pet_method')!r}, not {PET!r}")
    return pins


def _months(pins: dict) -> np.ndarray:
    first, last = pins["months"]
    return np.arange(
        np.datetime64(first, "M"), np.datetime64(last, "M") + np.timedelta64(1, "M")
    )


def _open(pins: dict) -> dict:
    """Open the pinned inputs."""
    out = {}
    g = C.open_http_group(pins["chirps"]["url"])
    out["precip"] = C.DailyCube(g, "precip", CHIRPS_GRID)
    if PET == "hargreaves":
        g = C.open_http_group(pins["chirts"]["url"])
        out["tmax"] = C.DailyCube(g, "Tmax", CHIRPS_GRID)
        out["tmin"] = C.DailyCube(g, "Tmin", CHIRPS_GRID)
    else:
        out["et0"] = C.Agera5ET0(
            pins["agera5"]["url"], {"Authorization": f"Bearer {C.cds_key()}"}
        )
        if out["et0"].attrs.get("history") != pins["agera5"].get("history"):
            log.warning(
                "AgERA5 history changed since inputs.json was written: %r (now %r)",
                pins["agera5"].get("history"),
                out["et0"].attrs.get("history"),
            )
    return out


def _resolve_inputs() -> dict:
    """Pin each input to its current revision and find the common months."""
    pins = {"pet_method": PET, "resolved": _today()}
    rev = C.hf_revision(CHIRPS_REPO)
    url = C.hf_store_url(CHIRPS_REPO, rev, CHIRPS_STORE)
    p = C.DailyCube(C.open_http_group(url), "precip", CHIRPS_GRID)
    pins["chirps"] = {
        "repo": CHIRPS_REPO,
        "revision": rev,
        "url": url,
        "time_coverage": [str(p.dates[0]), str(p.dates[-1])],
    }
    sets = [S.complete_months(p.dates)]
    if PET == "hargreaves":
        rev = C.hf_revision(CHIRTS_REPO)
        url = C.hf_store_url(CHIRTS_REPO, rev, CHIRTS_STORE)
        t = C.DailyCube(C.open_http_group(url), "Tmax", CHIRPS_GRID)
        pins["chirts"] = {
            "repo": CHIRTS_REPO,
            "revision": rev,
            "url": url,
            "time_coverage": [str(t.dates[0]), str(t.dates[-1])],
        }
        sets.append(S.complete_months(t.dates))
    else:
        e = C.Agera5ET0(C.AGERA5_ARCO, {"Authorization": f"Bearer {C.cds_key()}"})
        pins["agera5"] = {
            "url": C.AGERA5_ARCO,
            "variable": C.AGERA5_ET0,
            "time_coverage": [str(e.dates[0]), str(e.dates[-1])],
            **agera5_version(e.attrs.get("history")),
            "title": e.attrs.get("title"),
            "institution": e.attrs.get("institution"),
            "source": e.attrs.get("source"),
            "references": e.attrs.get("references"),
        }
        sets.append(S.complete_months(e.dates))
    months = S.common_months(*sets)
    if THROUGH:
        months = months[months <= np.datetime64(THROUGH, "M")]
    pins["months"] = [str(months[0]), str(months[-1])]
    return pins


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _agera5_store_attrs(pins: dict) -> dict:
    a = pins["agera5"]
    return {
        "agera5_version": f"{a.get('processor')} {a.get('version')}"
        if a.get("version")
        else None,
        "agera5_history": a.get("history"),
    }


def _root_attrs(grid: GridSpec, months, pins: dict) -> dict:
    extra = {}
    if PET == "agera5":
        extra = {
            "acknowledgement": _attribution(pins),
            **_agera5_store_attrs(pins),
        }
    return {
        "Conventions": "CF-1.10",
        "id": DATASET,
        "title": f"SPEI monthly on the CHIRPS v3 0.05 deg grid ({PET_LABEL[PET]} PET)",
        "institution": "Alliance of Bioversity International and CIAT",
        "source": f"CHIRPS v3.0 daily precipitation (RNL) minus {PET_TEXT[PET]}",
        "references": "Vicente-Serrano, Begueria & Lopez-Moreno (2010), J. Climate "
        "23:1696-1718; Begueria et al. (2014), Int. J. Climatol. 34:3001-3023"
        + ("; AgERA5 doi:10.24381/cds.6c68c9bb" if PET == "agera5" else ""),
        "license": "CC-BY-4.0",
        "spatial_resolution_deg": grid.res,
        "geospatial_lat_min": grid.south,
        "geospatial_lat_max": grid.north,
        "geospatial_lon_min": grid.west,
        "geospatial_lon_max": grid.east,
        "time_coverage_start": str(months[0]),
        "time_coverage_end": str(months[-1]),
        "spei_windows": list(_windows()),
        "calibration_period": f"{CALIBRATION[0]}-{CALIBRATION[1]}",
        "distribution": DISTRIBUTION,
        "fitting_method": FITTING,
        "pet_method": PET_TEXT[PET],
        **extra,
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
        },
        "pet": {
            "long_name": f"monthly reference evapotranspiration: {PET_TEXT[PET]}",
            "standard_name": "water_potential_evaporation_amount",
            "units": "mm",
            "cell_methods": "time: sum",
            "pet_method": PET_TEXT[PET],
        },
    }
    for w in _windows():
        out[C.spei_name(w)] = {
            "long_name": f"Standardized Precipitation Evapotranspiration Index, {w}-month",
            "cell_methods": f"time: sum (interval: {w} months) of precip - pet",
            "calibration_period": f"{CALIBRATION[0]}-{CALIBRATION[1]}",
            "distribution": DISTRIBUTION,
            "fitting_method": FITTING,
            "pet_method": PET_TEXT[PET],
            "comment": "Labelled by the last month of the window (bounds in "
            f"time_bnds_{w:02d}). Clipped to [-3, 3]. Missing where any month of "
            "the window is missing or the distribution could not be fitted.",
        }
    return out


def _rows(tile: C.Window, area: C.Window) -> tuple[slice, slice]:
    """Slices of ``tile`` inside the store, whose origin is ``area``."""
    return (
        slice(tile.row0 - area.row0, tile.row1 - area.row0),
        slice(tile.col0 - area.col0, tile.col1 - area.col0),
    )


def _monthly(src: dict, months, tile: C.Window, lat) -> tuple:
    """Monthly precip and PET for one tile, plus diagnostics."""
    precip = C.monthly_from_daily(src["precip"], months, tile, WORKERS)
    diag = {}
    if not np.isfinite(precip).any():
        return precip, None, diag
    if PET == "hargreaves":
        pet, diag = C.monthly_hargreaves(
            src["tmax"], src["tmin"], months, tile, lat, WORKERS
        )
    else:
        glat, glon = CHIRPS_GRID.coords()
        pet = src["et0"].monthly_on(
            months, glat[tile.row0 : tile.row1], glon[tile.col0 : tile.col1]
        )
    return precip, pet, diag


def _save_diag(key: str, diag: dict) -> dict:
    """Write the Tmin > Tmax counts of a tile; return a small summary."""
    if not diag:
        return {}
    d = Path(OUTPUT) / "diagnostics"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        d / f"tmin_gt_tmax_{key}.npz",
        days=diag["tmin_gt_tmax_days"],
        max_excess=diag["tmin_gt_tmax_max_excess"],
        years=np.array(sorted(diag["by_year"])),
        by_year=np.array([diag["by_year"][y] for y in sorted(diag["by_year"])]),
    )
    return {"tmin_gt_tmax_days": int(diag["tmin_gt_tmax_days"].sum())}


def _tile_spei(root, tile, area, months, w, rows=None):
    """SPEI for one tile and window, fitted on the full record.

    With ``rows`` (a slice of months), only those months are transformed, with
    the stored parameters: that is how ``update`` adds months without refitting.
    """
    ry, rx = _rows(tile, area)
    name = C.spei_name(w)
    if rows is None:
        d = root["precip"][:, ry, rx].astype("f8") - root["pet"][:, ry, rx]
        tot = S.rolling_sum(d, w)
        # Transform with the parameters exactly as stored (float32), so a later
        # update, which reads them back, reproduces these values bit for bit.
        params = S.fit_params(tot, months, CALIBRATION).astype("f4")
        values = S.spei_from_params(tot, months, params.astype("f8"))
        root[name][:, ry, rx] = C.encode_spei(values)
        for i, p in enumerate(("xi", "alpha", "k")):
            root[f"{name}_{p}"][:, ry, rx] = params[:, i]
        return int(np.isfinite(params[:, 0]).any(0).sum())
    start = max(rows.start - (w - 1), 0)
    d = root["precip"][start : rows.stop, ry, rx].astype("f8")
    d -= root["pet"][start : rows.stop, ry, rx]
    tot = S.rolling_sum(d, w)[rows.start - start :]
    params = np.stack(
        [root[f"{name}_{p}"][:, ry, rx] for p in ("xi", "alpha", "k")], axis=1
    ).astype("f8")
    values = S.spei_from_params(tot, months[rows], params)
    root[name][rows, ry, rx] = C.encode_spei(values)
    return None


# --------------------------------------------------------------- steps


def inspect():
    """Pin the input revisions and the months to build, in ``inputs.json``.

    An existing ``inputs.json`` is always kept, so a resumed build reads exactly
    the same inputs, and a build can be reproduced elsewhere by copying the file
    into an empty output folder. ``update`` is the only step that moves the pins.
    """
    Path(OUTPUT).mkdir(parents=True, exist_ok=True)
    if Path(INPUTS).exists():
        pins = _inputs()
        log.info("keeping the pinned inputs in %s: %s", INPUTS, pins["months"])
    else:
        pins = _resolve_inputs()
        write_json(INPUTS, pins)
    grid, area = _area()
    src = _open(pins)  # checks that every input is on the CHIRPS cell centres
    log.info(
        "grid %dx%d (%s..%s N, %s..%s E), %d tile(s); months %s..%s; PET %s; inputs %s",
        grid.height,
        grid.width,
        grid.south,
        grid.north,
        grid.west,
        grid.east,
        len(C.tiles(area)),
        *pins["months"],
        PET,
        {
            k: v.get("revision", "")[:12] or f"{v.get('processor')} {v.get('version')}"
            for k, v in pins.items()
            if isinstance(v, dict)
        },
    )
    del src


def create_store():
    """Create the empty cube (or add the arrays of a new window)."""
    pins = _inputs()
    months = _months(pins)
    grid, _ = _area()
    root = C.create_store(
        C.cube_store_url(URL),
        grid,
        months,
        _windows(),
        _root_attrs(grid, months, pins),
        _var_attrs(),
    )
    if root["time"].shape[0] != len(months):
        raise SystemExit(
            f"store has {root['time'].shape[0]} months, inputs.json {len(months)}: "
            "run update instead"
        )


def monthly_inputs():
    """Monthly precip and PET, tile by tile; finished tiles are skipped."""
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    done = tl.done("monthly_inputs")
    src = _open(pins)
    glat, _ = CHIRPS_GRID.coords()
    todo = [t for t in C.tiles(area) if t.key not in done]
    log.info("monthly_inputs: %d tile(s) to do, %d done", len(todo), len(done))
    for n, tile in enumerate(todo, 1):
        precip, pet, diag = _monthly(src, months, tile, glat[tile.row0 : tile.row1])
        ry, rx = _rows(tile, area)
        land = int(np.isfinite(precip).any(0).sum())
        info = {"land_cells": land}
        if land:
            root["precip"][:, ry, rx] = precip.astype("f4")
            root["pet"][:, ry, rx] = pet.astype("f4")
            both = np.isfinite(precip) & np.isfinite(pet)
            info["cells_with_both"] = int(both.any(0).sum())
            info.update(_save_diag(tile.key, diag))
        tl.mark("monthly_inputs", tile.key, info)
        log.info("  tile %s (%d/%d): %s", tile.key, n, len(todo), info)


def spei():
    """Fit and transform each window, tile by tile; finished tiles are skipped."""
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    ready = tl.done("monthly_inputs")
    for w in _windows():
        step = C.spei_name(w)
        done = tl.done(step)
        todo = [t for t in C.tiles(area) if t.key in ready and t.key not in done]
        log.info("%s: %d tile(s) to do, %d done", step, len(todo), len(done))
        for tile in todo:
            fitted = 0
            if ready[tile.key]["land_cells"]:
                fitted = _tile_spei(root, tile, area, months, w)
            tl.mark(step, tile.key, {"fitted_cells": fitted})
    C.consolidate(URL)


def verify():
    """Check range, land mask and empty months; set ``build_complete`` if all pass."""
    pins = _inputs()
    months = _months(pins)
    _, area = _area()
    root = C.open_store_rw(URL)
    tl = C.TileLog(TILE_LOG)
    report, problems = {}, []
    all_tiles = C.tiles(area)
    for step in ["monthly_inputs"] + [C.spei_name(w) for w in _windows()]:
        missing = [t.key for t in all_tiles if t.key not in tl.done(step)]
        if missing:
            problems.append(f"{step}: {len(missing)} tile(s) not done")
    for w in _windows():
        name = C.spei_name(w)
        per_month = np.zeros(len(months), np.int64)
        stats = {
            k: 0
            for k in (
                "land",
                "spei",
                "land_without_spei",
                "spei_without_land",
                "out_of_range",
                "negative_precip",
                "negative_pet",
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
            stats["land"] += int(land.sum())
            stats["spei"] += int(has.sum())
            stats["land_without_spei"] += int((land & ~has).sum())
            stats["spei_without_land"] += int((has & ~land).sum())
            stats["out_of_range"] += int((ok & (np.abs(raw) > 300)).sum())
            stats["negative_precip"] += int((precip < 0).sum())
            stats["negative_pet"] += int((root["pet"][:, ry, rx] < 0).sum())
            per_month += ok.reshape(len(months), -1).sum(1)
        empty = [str(m) for m, c in zip(months[w - 1 :], per_month[w - 1 :]) if c == 0]
        stats["empty_months"] = empty
        report[name] = stats
        for k in (
            "spei_without_land",
            "out_of_range",
            "negative_precip",
            "negative_pet",
        ):
            if stats[k]:
                problems.append(f"{name}: {k} = {stats[k]}")
        if empty:
            problems.append(
                f"{name}: {len(empty)} month(s) without any value: {empty[:5]}"
            )
    report["problems"] = problems
    write_json(f"{OUTPUT}/verify.json", report)
    log.info("verify: %s", json.dumps(report))
    if problems:
        raise RuntimeError("verify failed: " + "; ".join(problems))
    root.attrs["build_complete"] = True
    C.consolidate(URL)


def write_sources():
    """``sources.json``: input revisions and spans, method, code version."""
    pins = _inputs()
    write_json(
        f"{OUTPUT}/sources.json",
        {
            "dataset": DATASET,
            "inputs": {k: v for k, v in pins.items() if isinstance(v, dict)},
            "pet_method": PET_TEXT[PET],
            "attribution": _attribution(pins),
            "months": pins["months"],
            "windows": list(_windows()),
            "calibration_period": list(CALIBRATION),
            "distribution": DISTRIBUTION,
            "fitting_method": FITTING,
            "bbox": list(BBOX) if BBOX else None,
            "code": {
                "repo": "https://github.com/CGIAR-Climate-Data-Hub/cdh-data-pipeline",
                "commit": _git_commit(),
            },
            "tiles": "tiles.json",
        },
    )


def _agera5_text(pins: dict) -> str:
    a = pins["agera5"]
    if a.get("version"):
        return (
            f"processed with {a['processor']} {a['version']}, "
            f"executed {a['executed'][:10]}"
        )
    return f'history: "{a.get("history")}"'


def _window_names(ws) -> str:
    """`spei_03`, `spei_04`, ..., `spei_12` (all names when three or fewer)."""
    names = [f"`{C.spei_name(w)}`" for w in ws]
    if len(names) <= 3:
        return ", ".join(names)
    return f"{names[0]}, {names[1]}, ..., {names[-1]}"


def _window_months(ws) -> str:
    """3 months / 3 to 12 months / 3, 6 and 12 months."""
    if len(ws) == 1:
        return f"{ws[0]} months"
    if list(ws) == list(range(ws[0], ws[-1] + 1)):
        return f"{ws[0]} to {ws[-1]} months"
    return ", ".join(map(str, ws[:-1])) + f" and {ws[-1]} months"


def _span(end, w: int) -> str:
    """Months covered by a ``w``-month window ending in ``end``: Oct-Dec 2015."""
    start = end - np.timedelta64(w - 1, "M")
    (sy, sm), (ey, em) = (divmod(int(m.astype(int)), 12) for m in (start, end))
    sy, ey = sy + 1970, ey + 1970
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
    card = PET_CARD[PET]
    first, last = pins["months"]
    ends = tuple(dict.fromkeys((ws[0], ws[-1])))  # first and last window
    lo, hi = C.spei_name(ws[0]), C.spei_name(ws[-1])
    windows = (
        f"windows of {_window_months(ws)}"
        if len(ws) > 1
        else f"a window of {_window_months(ws)}"
    )
    m0 = np.datetime64(first, "M")
    if first.endswith("-01"):
        rule = f"`spei_NN` starts in month NN of {first[:4]}"
    else:
        rule = f"`spei_NN` starts NN - 1 months after {first}"
    starts = ", ".join(
        f"`{C.spei_name(w)}` {m0 + np.timedelta64(w - 1, 'M')}" for w in ends
    )
    covers = " and ".join(
        f"`{C.spei_name(w)}` covers {_span(np.datetime64('2015-12', 'M'), w)}"
        for w in ends
    )
    others = [w for w in ws[1:] if w in (6, 12)] or list(ws[1:3])
    more = ", ..." if len(ws) - 1 > len(others) else ""
    other_windows = (
        "# use "
        + ", ".join(f"ds.{C.spei_name(w)}" for w in others)
        + f"{more} for other windows\n"
        if others
        else ""
    )
    caveats = [
        *card["caveats"],
        (
            f"SPEI values are relative to {CALIBRATION[0]}-{CALIBRATION[1]}. Products "
            "calibrated on another period\n  (for example the whole record) give "
            "somewhat different values for the same\n  water balance."
        ),
        (
            "A month is missing for a cell when any of its days is missing in an input.\n"
            f"  Updates recompute the latest {RECOMPUTE_MONTHS} months, because CHIRPS "
            "revises recent data."
        ),
        *card["caveats_after"],
        (
            f"Chunks are ({C.TIME_CHUNK} months, {C.TILE}, {C.TILE} cells): regional "
            "time series are fast,\n  global maps of a single month are slower."
        ),
    ]
    not_suitable = [use for use, _ in NOT_SUITABLE + card["not_suitable"]]
    if PET == "hargreaves":
        pet_source = f"""* Evapotranspiration: Hargreaves-Samani (FAO-56 eq. 52) from CHIRTS-ERA5 daily
  Tmax and Tmin, from
  [{CHIRTS_REPO}](https://huggingface.co/datasets/{CHIRTS_REPO})
  (revision `{pins["chirts"]["revision"][:12]}`).
"""
    else:
        pet_source = f"""* Evapotranspiration: AgERA5 `{C.AGERA5_ET0}`
  (doi:10.24381/cds.6c68c9bb), from the ECMWF ARCO store
  {C.AGERA5_ARCO}
  ({_agera5_text(pins)}).
"""
    attribution = _attribution(pins)
    url = f"https://huggingface.co/datasets/{HF_REPO}"
    region = "global " if BBOX is None else ""
    lats = f"{_lat_label(grid.south)} to {_lat_label(grid.north)}"
    caveat_lines = "\n".join(f"* {c}" for c in caveats)
    unsuitable_lines = "\n".join(f"* {u}." for u in not_suitable)
    spei_rows = f"`{lo}` ... `{hi}`" if len(ws) > 1 else f"`{lo}`"
    text = f"""---
license: cc-by-4.0
pretty_name: SPEI monthly, CHIRPS v3 grid ({PET_LABEL[PET]} PET)
tags: [drought, spei, climate, precipitation, evapotranspiration, monthly, gridded, zarr]
---

# SPEI monthly on the CHIRPS v3 0.05 degree grid ({PET_LABEL[PET]} PET)

The Standardized Precipitation Evapotranspiration Index (SPEI) for every month
from {first[:4]} to {last}, on the {region}CHIRPS v3 grid (0.05 degree, {lats}),
stored as a chunked Zarr v3 datacube. The water balance is CHIRPS v3.0 daily
precipitation (RNL) minus {card["balance"]}. The release contains SPEI for {windows}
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
| {spei_rows} | - | int16 (scale 0.01) | SPEI for {windows} (`spei_NN` = NN-month window), clipped to [-3, 3]. Each value is labelled by the last month of its window: for `time` = 2015-12-01, {covers}. |
| `precip` | mm | float32 | Monthly CHIRPS v3.0 precipitation. |
| `pet` | mm | float32 | {card["pet_var"]} |
| `spei_NN_xi`, `spei_NN_alpha`, `spei_NN_k` | mm, mm, 1 | float32 | Generalized logistic parameters for each window NN, per cell and calendar month (dims `month`, `lat`, `lon`). |
| `time_bnds_NN` | days | int32 | Start and end of each NN-month window. |
| `time`, `lat`, `lon` | {C.TIME_UNITS}, degree | int32, float64 | Coordinates; `time` is the first day of the month. |
| `month` | - | int8 | Calendar month of the fitted parameters (1 = January). |
| `spatial_ref` | - | int32 | CRS information (EPSG:4326). |

## Usage

```python
import xarray as xr

url = "{url}/resolve/main/{STORE_NAME}"
ds = xr.open_zarr(url, consolidated=True, chunks={{}})

# SPEI-{ws[0]} time series at one location (Bogota, Colombia)
{other_windows}ts = (
    ds.{lo}.sel(lat=4.6, lon=-74.1, method="nearest")
    .sel(time=slice("2015-01", "2016-12"))
    .load()
)

# SPEI-{ws[-1]} map for one month over southern Africa (lat runs north to south)
m = ds.{hi}.sel(time="2016-03-01", lat=slice(-10, -35), lon=slice(10, 41)).load()
```

Only the chunks needed for the selection are downloaded. The int16 values are
decoded to SPEI automatically (`scale_factor` 0.01, `_FillValue` {C.SPEI_FILL}).

## Caveats

{caveat_lines}

### Not suitable for

{unsuitable_lines}

## Provenance

* Precipitation: CHIRPS v3.0 daily RNL, from
  [{CHIRPS_REPO}](https://huggingface.co/datasets/{CHIRPS_REPO})
  (revision `{pins["chirps"]["revision"][:12]}`).
{pet_source}* Method: daily data summed to months; water balance P - PET; window sums
  of {_window_months(ws)}; generalized logistic distribution (the three-parameter
  log-logistic of the SPEI papers) fitted per cell and calendar month over
  {CALIBRATION[0]}-{CALIBRATION[1]} by unbiased probability-weighted moments (L-moments,
  Hosking 1990); SPEI is the standard normal quantile of the fitted probability.
* Storage: Zarr v3, Zstandard level 5, chunks ({C.TIME_CHUNK}, {C.TILE}, {C.TILE}).
* Code: https://github.com/CGIAR-Climate-Data-Hub/cdh-data-pipeline
"""
    if attribution:
        text += f"""
## Attribution

{attribution}.
"""
    accessed = pins["chirps"].get("accessed", pins["resolved"])
    text += f"""
## Citation

* Vicente-Serrano, S. M., Begueria, S. & Lopez-Moreno, J. I. (2010). A
  multiscalar drought index sensitive to global warming: the Standardized
  Precipitation Evapotranspiration Index. J. Climate 23, 1696-1718.
  doi:10.1175/2009JCLI2909.1
* Begueria, S., Vicente-Serrano, S. M., Reig, F. & Latorre, B. (2014).
  Standardized precipitation evapotranspiration index (SPEI) revisited.
  Int. J. Climatol. 34, 3001-3023. doi:10.1002/joc.3887
{CHIRPS_CITATION.format(accessed=accessed)}"""
    if PET == "agera5":
        text += """\
* Boogaard, H. et al. (2020). Agrometeorological indicators from 1979 to
  present derived from reanalysis. Copernicus Climate Change Service (C3S)
  Climate Data Store. doi:10.24381/cds.6c68c9bb
"""
    text += f"""
---

Metadata follows the [CGIAR CDH metadata standard](https://github.com/CGIAR-Climate-Data-Hub/cdh-metadata-standard)
{CDH_STANDARD}. The full record ships beside the data as
[`{DATASET}.yaml`]({url}/blob/main/{DATASET}.yaml).
"""
    Path(OUTPUT, "README.md").write_text(text, encoding="utf-8")
    log.info("wrote %s/README.md", OUTPUT)


def write_cdh():
    """CDH v0.4.1 metadata record (``<dataset>.yaml``), in the style of the other cubes."""
    import yaml

    pins = _inputs()
    grid, _ = _area()
    today = _today()
    derived = [
        {
            "url": f"https://huggingface.co/datasets/{CHIRPS_REPO}",
            "title": "CHIRPS v3.0 daily RNL Zarr",
        }
    ]
    if PET == "hargreaves":
        derived.append(
            {
                "url": f"https://huggingface.co/datasets/{CHIRTS_REPO}",
                "title": "CHIRTS-ERA5 daily Zarr",
            }
        )
    else:
        derived.append({"url": C.AGERA5_ARCO, "title": "AgERA5 ARCO Zarr (ECMWF)"})
    variables = [
        {
            "name": C.spei_name(w),
            "description": f"{w}-month SPEI, clipped to [-3, 3]. int16, scale_factor 0.01.",
            "data_type": "int16",
            "unit": "1",
            "nodata": C.SPEI_FILL,
        }
        for w in _windows()
    ]
    for w in _windows():
        name = C.spei_name(w)
        variables += [
            {
                "name": f"{name}_{p}",
                "description": f"Generalized logistic {desc} parameter of the "
                f"{w}-month water balance, fitted over "
                f"{CALIBRATION[0]}-{CALIBRATION[1]}; dimensions (month, lat, lon), "
                "month 1-12 = January-December.",
                "data_type": "float32",
                "unit": unit,
            }
            for p, desc, unit in (
                ("xi", "location", "mm"),
                ("alpha", "scale", "mm"),
                ("k", "shape", "1"),
            )
        ] + [
            {
                "name": f"time_bnds_{w:02d}",
                "description": f"First and last day of the {w}-month window of "
                f"{name}, as {C.TIME_UNITS}; dimensions (time, bnds).",
                "data_type": "int32",
                "unit": C.TIME_UNITS,
            }
        ]
    variables += [
        {
            "name": "time_bnds",
            "description": f"First and last day of each calendar month of precip and "
            f"pet, as {C.TIME_UNITS}; dimensions (time, bnds).",
            "data_type": "int32",
            "unit": C.TIME_UNITS,
        },
        {
            "name": "precip",
            "description": "Monthly CHIRPS v3.0 precipitation.",
            "data_type": "float32",
            "unit": "mm",
        },
        {
            "name": "pet",
            "description": f"Monthly {PET_TEXT[PET]}.",
            "data_type": "float32",
            "unit": "mm",
        },
    ]
    title = f"SPEI monthly on the CHIRPS v3 0.05 degree grid ({PET_LABEL[PET]} PET)"
    rec = {
        "cdh_schema_version": CDH_STANDARD,
        "extensions": [f"{CDH_BASE}/extensions/cdh/schema.json"],
        "id": DATASET,
        "title": title,
        "version": RECORD_VERSION,
        "description": (
            "Standardized Precipitation Evapotranspiration Index from CHIRPS v3.0 "
            f"precipitation minus {PET_TEXT[PET]}. {DISTRIBUTION[0].upper() + DISTRIBUTION[1:]} fitted "
            f"per cell and calendar month over {CALIBRATION[0]}-{CALIBRATION[1]} by "
            f"{FITTING}."
        ),
        "license": "CC-BY-4.0",
        **({"attribution": a} if (a := _attribution(pins)) else {}),
        "resource_type": "dataset",
        "keywords": ["drought", "SPEI", "water balance", "monthly", "gridded"],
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
            {"doi": "10.1175/2009JCLI2909.1"},
            {"doi": "10.1002/joc.3887"},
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
                        "description": "Month; for SPEI, the last month of the window.",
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
            {"id": "source", "description": "Daily inputs.", "derived_from": derived},
            {
                "id": "spei",
                "description": "Daily to monthly sums, water balance, window sums, "
                "distribution fit and standardisation.",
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
                "processing_steps": ["spei"],
                "media_type": "application/vnd.zarr; version=3",
            }
        ],
        "cdh": {
            "domain": ["climate"],
            "usage": {
                "not_recommended_for": [
                    {"use": use, "reason": reason}
                    for use, reason in NOT_SUITABLE + PET_CARD[PET]["not_suitable"]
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

    Re-pins the inputs to their current revisions. Revisions inside the
    calibration period are not picked up here: rebuild ``spei`` with a fresh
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
    glat, _ = CHIRPS_GRID.coords()
    log.info(
        "update: months %s..%s (recompute from %s)", *pins["months"], months[start]
    )
    for tile in C.tiles(area):
        if tile.key in done:
            continue
        if not tl.done("monthly_inputs").get(tile.key, {}).get("land_cells"):
            tl.mark(step, tile.key, {})
            continue
        precip, pet, _ = _monthly(src, months[rows], tile, glat[tile.row0 : tile.row1])
        ry, rx = _rows(tile, area)
        root["precip"][rows, ry, rx] = precip.astype("f4")
        root["pet"][rows, ry, rx] = (
            pet if pet is not None else precip * np.nan
        ).astype("f4")
        for w in _windows():
            _tile_spei(root, tile, area, months, w, rows=rows)
        tl.mark(step, tile.key, {})
    root.attrs.update(
        time_coverage_end=str(months[-1]),
        last_updated=_today(),
    )
    if PET == "agera5":
        root.attrs.update(
            acknowledgement=_attribution(pins), **_agera5_store_attrs(pins)
        )
    history = old.get("history", []) + [{k: old[k] for k in ("resolved", "months")}]
    write_json(INPUTS, {**pins, "history": history})
    C.consolidate(URL)
    log.info("update done; run verify, then write_sources and write_card")


def refresh_agera5_version():
    """Re-derive the AgERA5 version fields from the pinned history string.

    Metadata only: rewrites the ``agera5`` entry of ``inputs.json`` and the
    store attributes ``agera5_version`` / ``agera5_history``; no data is read
    or written. Follow with ``write_sources write_card write_cdh``.
    """
    if PET != "agera5":
        raise SystemExit("refresh_agera5_version is for SPEI_PET=agera5")
    pins = _inputs()
    a = {k: v for k, v in pins["agera5"].items() if k not in ("version", "processor")}
    pins["agera5"] = {**a, **agera5_version(a.get("history"))}
    write_json(INPUTS, pins)
    root = C.open_store_rw(URL)
    root.attrs.update(_agera5_store_attrs(pins))
    C.consolidate(URL)
    log.info("AgERA5 version: %s", _agera5_store_attrs(pins))


def publish_plan():
    """Report what ``publish`` would send to Hugging Face. Sends nothing."""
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
        spei,
        verify,
        write_sources,
        write_card,
        write_cdh,
        on_request=(update, refresh_agera5_version, publish_plan, publish),
    )
