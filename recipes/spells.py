"""Monthly dry and wet spells from CHIRPS v3 daily precipitation -> two Zarr cubes.

Two datasets from one engine and one read of CHIRPS per tile:
``dry-spells-chirps-v3-monthly`` and ``wet-spells-chirps-v3-monthly``, each in
its own folder under ``SP_OUTPUT`` with its own ``inputs.json``, ``tiles.json``,
``verify.json``, card and CDH record. ``SP_KINDS=dry`` (or ``wet``) builds,
updates or publishes only one of them.

Run from the repo root: uv run --env-file .env recipes/spells.py
A bare run does the whole build and can be stopped and started again: every
tile is recorded in ``tiles.json`` when it is finished. Individual steps:

    uv run recipes/spells.py inspect        # pin the CHIRPS revision, find the months
    uv run recipes/spells.py spells         # indicators, tile by tile
    uv run recipes/spells.py verify         # each store, and dry + wet together
    uv run recipes/spells.py update         # new and recent months (never in a bare run)
    uv run recipes/spells.py publish_plan   # what publish would send (never in a bare run)
    uv run recipes/spells.py publish

Method: see :mod:`cdh_data_pipeline.spells`. ETCCDI day definitions (dry
below 1 mm, wet 1 mm or more); spells of at least 5 days counted within each
calendar month; a cell-month with any missing day has no value.

Settings come from environment variables:

``SP_OUTPUT``        parent folder; each dataset goes to ``<SP_OUTPUT>/<dataset>``.
``SP_KINDS``         ``dry,wet`` (default), ``dry`` or ``wet``.
``SP_BBOX``          ``W,S,E,N`` to build only part of the grid (pilots).
``SP_SPELL_LENGTHS`` comma-separated minimum spell lengths, default ``5``.
                     Lengths already in a store are always kept.
``SP_THROUGH``       ``YYYY-MM``: last month to build (default: the latest month
                     complete in CHIRPS).
``SP_CHIRPS_REVISION``  CHIRPS repo revision for ``inspect`` (default: the
                     current one). ``update`` always moves to the current one.
``SP_WORKERS``       parallel reads (default 8).
``SP_DRY_HF_REPO``, ``SP_WET_HF_REPO``  Hugging Face dataset repos (default
                     ``CGIAR-CDH/<dataset>``).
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
from cdh_data_pipeline import heatwave_cube as Q
from cdh_data_pipeline import spei_cube as C
from cdh_data_pipeline import spells as S
from cdh_data_pipeline import spells_cube as K
from cdh_data_pipeline.spei import complete_months, days_in_month

#: Per kind: wording for the card and the record.
KINDS = {
    "dry": {
        "day": "dry day",
        "days": "dry days",
        "rule": "precipitation below 1 mm",
        "title": "Dry spells monthly from CHIRPS v3",
        "etccdi": "CDD (consecutive dry days)",
        "keywords": ["dry spells", "dry days", "consecutive dry days", "drought"],
        "other": "wet",
    },
    "wet": {
        "day": "wet day",
        "days": "wet days",
        "rule": "precipitation of 1 mm or more",
        "title": "Wet spells monthly from CHIRPS v3",
        "etccdi": "CWD (consecutive wet days)",
        "keywords": ["wet spells", "wet days", "consecutive wet days", "rainy days"],
        "other": "dry",
    },
}

OUTPUT_ROOT = os.environ.get("SP_OUTPUT", "output")
SELECTED = tuple(
    k.strip().lower() for k in os.environ.get("SP_KINDS", "dry,wet").split(",") if k
)
if not SELECTED or set(SELECTED) - set(KINDS) or len(set(SELECTED)) < len(SELECTED):
    raise SystemExit("set SP_KINDS to dry,wet or dry or wet")


def _dataset(kind: str) -> str:
    return f"{kind}-spells-chirps-v3-monthly"


def _paths(kind: str) -> dict:
    ds = _dataset(kind)
    out = f"{OUTPUT_ROOT}/{ds}"
    return {
        "dataset": ds,
        "output": out,
        "store_name": f"{ds}.zarr",
        "url": f"{out}/{ds}.zarr",
        "inputs": f"{out}/inputs.json",
        "tile_log": f"{out}/tiles.json",
        "hf_repo": os.environ.get(f"SP_{kind.upper()}_HF_REPO", f"CGIAR-CDH/{ds}"),
    }


P = {k: _paths(k) for k in KINDS}

BBOX = (
    tuple(float(v) for v in os.environ["SP_BBOX"].split(","))
    if os.environ.get("SP_BBOX")
    else None
)
#: Lengths asked for in this run; ``_lengths()`` adds those in the store.
REQUESTED_LENGTHS = tuple(
    int(n)
    for n in os.environ.get(
        "SP_SPELL_LENGTHS", ",".join(map(str, S.SPELL_LENGTHS))
    ).split(",")
)
THROUGH = os.environ.get("SP_THROUGH")
CHIRPS_REVISION = os.environ.get("SP_CHIRPS_REVISION")
WORKERS = int(os.environ.get("SP_WORKERS", "8"))

#: Months recomputed by ``update`` behind the last one: CHIRPS can revise its
#: latest months after first release (as in the SPI recipe).
RECOMPUTE_MONTHS = 6

CHIRPS_REPO = "CGIAR-CDH/chirps-v3-daily-rnl"
CHIRPS_STORE = "chirps-v3-daily-rnl.zarr"
CHIRPS_GRID = GridSpec(height=2400, width=7200, res=0.05, north=60.0, nodata=-9999.0)

HF_SIDECARS = {
    k: ("README.md", "sources.json", "inputs.json", f"{_dataset(k)}.yaml")
    for k in KINDS
}

DAY_RULE = (
    "ETCCDI day definitions: a dry day has precipitation below 1 mm, a wet day "
    "1 mm or more, decided on the stored 0.1 mm values"
)
SPELL_RULE = (
    "consecutive days of the kind within the calendar month; a spell is cut at "
    "the month's end"
)
MISSING_RULE = "a cell-month with any missing day has no value"

#: Credit and terms of CHIRPS for the card's Attribution section and the CDH
#: record (as in the SPI recipe).
CHIRPS_ATTRIBUTION = (
    "CHIRPS v3 precipitation by the Climate Hazards Center, UC Santa Barbara, "
    "licensed under CC BY 4.0 (https://chc.ucsb.edu/data/chirps3)"
)

#: Pilot results quoted in the cards (docs/spells_validation.md, 1981-2026):
#: share of the spells of at least 5 days that cross a month end, over the six
#: pilot regions (Huila, Dry Corridor, Andes, Congo, Sahel, central India).
MONTH_CUT_SHARE = {"dry": "16-50%", "wet": "18-42%"}

#: (use, reason) shown under "Not suitable for" in the card and written to
#: ``cdh.usage.not_recommended_for`` in the CDH record.
NOT_SUITABLE = {
    "dry": [
        (
            "Counting long dry spells that cross a month end",
            (
                "spells are cut at month ends and cannot be joined from the monthly "
                "values; use the daily CHIRPS cube (CGIAR-CDH/chirps-v3-daily-rnl)"
            ),
        ),
        (
            "Agricultural drought without a crop calendar",
            (
                "a dry spell harms a crop only in sensitive stages; the indicators "
                "are calendar-month counts"
            ),
        ),
        (
            "Field-level or station-level analysis",
            (
                "cells are 0.05 degree (about 5.5 km) and CHIRPS blends satellite "
                "and station data"
            ),
        ),
    ],
    "wet": [
        (
            "Counting long wet spells that cross a month end",
            (
                "spells are cut at month ends and cannot be joined from the monthly "
                "values; use the daily CHIRPS cube (CGIAR-CDH/chirps-v3-daily-rnl)"
            ),
        ),
        (
            "Flood or waterlogging assessment",
            (
                "the indicators count days of 1 mm or more, not amounts, intensity "
                "or runoff"
            ),
        ),
        (
            "Field-level or station-level analysis",
            (
                "cells are 0.05 degree (about 5.5 km) and CHIRPS blends satellite "
                "and station data"
            ),
        ),
    ],
}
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
#: References of the method and of the caveats, per kind.
METHOD_CITATION = {
    "dry": """\
* Zhang, X., Alexander, L., Hegerl, G. C., Jones, P., Klein Tank, A., Peterson,
  T. C., Trewin, B. & Zwiers, F. W. (2011). Indices for monitoring changes in
  extremes based on daily temperature and precipitation data. WIREs Clim.
  Change 2, 851-870. doi:10.1002/wcc.147
* Barrios-Perez, C., Okada, K., Garces Varon, G., Ramirez-Villegas, J.,
  Rebolledo, M. C. & Prager, S. D. (2021). How does El Nino Southern
  Oscillation affect rice-producing environments in central Colombia? Agric.
  For. Meteorol. 306, 108443. doi:10.1016/j.agrformet.2021.108443
* Chaudhary, S., Dhanya, C. T. & Vinnarasi, R. (2017). Dry and wet spell
  variability during monsoon in gauge-based gridded daily precipitation datasets
  over India. J. Hydrol. 546, 204-218. doi:10.1016/j.jhydrol.2017.01.023
* dos Santos, J. C. N., de Andrade, E. M., Guerreiro, M. J. S., Medeiros, P. H.
  A., de Queiroz Palacio, H. A. & de Araujo Neto, J. R. (2016). Effect of dry
  spells and soil cracking on runoff generation in a semiarid micro watershed
  under land use change. J. Hydrol. 541, 1057-1066.
  doi:10.1016/j.jhydrol.2016.08.016
* Lovino, M. A., Muller, O. V., Berbery, E. H. & Muller, G. V. (2018). How have
  daily climate extremes changed in the recent past over northeastern
  Argentina? Glob. Planet. Change 168, 78-97.
  doi:10.1016/j.gloplacha.2018.06.008
* Sushama, L., Khaliq, N. & Laprise, R. (2010). Dry spell characteristics over
  Canada in a changing climate as simulated by the Canadian RCM. Glob. Planet.
  Change 74, 1-14. doi:10.1016/j.gloplacha.2010.07.004
* Salack, S., Giannini, A., Diakhate, M., Gaye, A. T. & Muller, B. (2014).
  Oceanic influence on the sub-seasonal to interannual timing and frequency of
  extreme dry spells over the West African Sahel. Clim. Dyn. 42, 189-201.
  doi:10.1007/s00382-013-1673-4
* Barron, J., Rockstrom, J., Gichuki, F. & Hatibu, N. (2003). Dry spell
  analysis and maize yields for two semi-arid locations in east Africa. Agric.
  For. Meteorol. 117, 23-37. doi:10.1016/S0168-1923(03)00037-6
* Chimimba, E. G., Ngongondo, C., Li, C., Minoungou, B., Monjerezi, M. &
  Eneya, L. (2023). Characterisation of dry spells for agricultural
  applications in Malawi. SN Appl. Sci. 5, 199. doi:10.1007/s42452-023-05413-9
""",
    "wet": """\
* Zhang, X., Alexander, L., Hegerl, G. C., Jones, P., Klein Tank, A., Peterson,
  T. C., Trewin, B. & Zwiers, F. W. (2011). Indices for monitoring changes in
  extremes based on daily temperature and precipitation data. WIREs Clim.
  Change 2, 851-870. doi:10.1002/wcc.147
* Barrios-Perez, C., Okada, K., Garces Varon, G., Ramirez-Villegas, J.,
  Rebolledo, M. C. & Prager, S. D. (2021). How does El Nino Southern
  Oscillation affect rice-producing environments in central Colombia? Agric.
  For. Meteorol. 306, 108443. doi:10.1016/j.agrformet.2021.108443
* Chaudhary, S., Dhanya, C. T. & Vinnarasi, R. (2017). Dry and wet spell
  variability during monsoon in gauge-based gridded daily precipitation datasets
  over India. J. Hydrol. 546, 204-218. doi:10.1016/j.jhydrol.2017.01.023
* dos Santos, J. C. N., de Andrade, E. M., Guerreiro, M. J. S., Medeiros, P. H.
  A., de Queiroz Palacio, H. A. & de Araujo Neto, J. R. (2016). Effect of dry
  spells and soil cracking on runoff generation in a semiarid micro watershed
  under land use change. J. Hydrol. 541, 1057-1066.
  doi:10.1016/j.jhydrol.2016.08.016
* Lovino, M. A., Muller, O. V., Berbery, E. H. & Muller, G. V. (2018). How have
  daily climate extremes changed in the recent past over northeastern
  Argentina? Glob. Planet. Change 168, 78-97.
  doi:10.1016/j.gloplacha.2018.06.008
""",
}
METHOD_DOIS = {
    "dry": [
        "10.1002/wcc.147",
        "10.1016/j.agrformet.2021.108443",
        "10.1016/j.jhydrol.2017.01.023",
        "10.1016/j.jhydrol.2016.08.016",
        "10.1016/j.gloplacha.2018.06.008",
        "10.1016/j.gloplacha.2010.07.004",
        "10.1007/s00382-013-1673-4",
        "10.1016/S0168-1923(03)00037-6",
        "10.1007/s42452-023-05413-9",
    ],
    "wet": [
        "10.1002/wcc.147",
        "10.1016/j.agrformet.2021.108443",
        "10.1016/j.jhydrol.2017.01.023",
        "10.1016/j.jhydrol.2016.08.016",
        "10.1016/j.gloplacha.2018.06.008",
    ],
}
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


def _store_attrs(kind: str) -> dict:
    try:
        return dict(zarr.open_group(C.cube_store_url(P[kind]["url"]), mode="r").attrs)
    except FileNotFoundError:
        return {}


def _check_kind(attrs: dict, where: str, kind: str) -> None:
    got = attrs.get("kind")
    if got is not None and got != kind:
        raise SystemExit(f"{where} is for {got} spells, not {kind}")


@cache
def _lengths(kind: str) -> tuple[int, ...]:
    """``SP_SPELL_LENGTHS`` plus the lengths already in the store, sorted."""
    attrs = _store_attrs(kind)
    _check_kind(attrs, P[kind]["url"], kind)
    stored = tuple(int(n) for n in attrs.get("spell_lengths", []))
    ns = tuple(sorted({*REQUESTED_LENGTHS, *stored}))
    if dropped := sorted(set(stored) - set(REQUESTED_LENGTHS)):
        log.warning(
            "%s: SP_SPELL_LENGTHS leaves out length(s) %s that the store already "
            "has; keeping them",
            kind,
            dropped,
        )
    return ns


def _inputs(kind: str) -> dict:
    path = Path(P[kind]["inputs"])
    if not path.exists():
        raise SystemExit(f"{path} missing: run the inspect step first")
    pins = json.loads(path.read_text())
    _check_kind(pins, str(path), kind)
    return pins


def _pins() -> dict:
    """The pinned inputs of the selected kinds, which must agree (one read)."""
    pins = {k: _inputs(k) for k in SELECTED}
    first = pins[SELECTED[0]]
    for k, p in pins.items():
        if (p["chirps"]["revision"], p["months"]) != (
            first["chirps"]["revision"],
            first["months"],
        ):
            raise SystemExit(
                f"inputs.json of {SELECTED[0]} and {k} pin different inputs "
                f"({first['chirps']['revision'][:12]} {first['months']} vs "
                f"{p['chirps']['revision'][:12]} {p['months']}): run them "
                "separately with SP_KINDS"
            )
    return first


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
            "array": "precip",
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


def _root_attrs(kind: str, grid: GridSpec, months) -> dict:
    return {
        "Conventions": "CF-1.10",
        "id": P[kind]["dataset"],
        "title": KINDS[kind]["title"],
        "institution": PRODUCER,
        "source": "CHIRPS v3.0 daily precipitation (RNL)",
        "references": "Zhang et al. (2011), WIREs Clim. Change 2:851-870; "
        "Funk et al. (2026), Sci. Data 13:718",
        "license": "CC-BY-4.0",
        "kind": kind,
        "spatial_resolution_deg": grid.res,
        "geospatial_lat_min": grid.south,
        "geospatial_lat_max": grid.north,
        "geospatial_lon_min": grid.west,
        "geospatial_lon_max": grid.east,
        "time_coverage_start": str(months[0]),
        "time_coverage_end": str(months[-1]),
        "spell_lengths": list(_lengths(kind)),
        "day_rule": DAY_RULE,
        "wet_day_threshold_mm": S.WET_DAY_MM,
        "spell_rule": SPELL_RULE,
        "missing_rule": MISSING_RULE,
        "build_complete": False,
    }


def _var_attrs(kind: str) -> dict:
    comment = f"{DAY_RULE}; spells: {SPELL_RULE}; {MISSING_RULE}."
    return {
        nm: {"comment": comment} for nm, _, _ in K.array_names(kind, _lengths(kind))
    }


def _rows(tile: C.Window, area: C.Window) -> tuple[slice, slice]:
    """Slices of ``tile`` inside the store, whose origin is ``area``."""
    return (
        slice(tile.row0 - area.row0, tile.row1 - area.row0),
        slice(tile.col0 - area.col0, tile.col1 - area.col0),
    )


def _all_lengths() -> tuple[int, ...]:
    return tuple(sorted({n for k in SELECTED for n in _lengths(k)}))


def _compute(raw, cube, dates, months) -> dict:
    return S.monthly_spells(
        raw,
        cube.fill,
        dates,
        months,
        S.wet_min_raw(cube.scale),
        _all_lengths(),
        SELECTED,
    )


def _write(root, kind, ry, rx, res, rows=slice(None)) -> None:
    for nm, a in K.encode(res, kind, _lengths(kind)).items():
        root[nm][rows, ry, rx] = a


def _tile_info(raw, fill, res) -> dict:
    ok = raw != fill
    land = ok.any(0)
    valid = res["valid"]
    return {
        "land_cells": int(land.sum()),
        "cells_with_values": int(valid.any(0).sum()),
        "partly_missing_cell_months": int((~valid & land).sum()),
    }


# --------------------------------------------------------------- steps


def inspect():
    """Pin the CHIRPS revision and the months to build, in each ``inputs.json``.

    An existing ``inputs.json`` is always kept, so a resumed build reads exactly
    the same inputs; a new one copies the pin of the other kind if it has one,
    so that both can be built from one read. ``update`` is the only step that
    moves the pin.
    """
    existing = {k: _inputs(k) for k in KINDS if Path(P[k]["inputs"]).exists()}
    base = None
    for k in SELECTED:
        if k in existing:
            log.info("%s: keeping the pinned inputs %s", k, existing[k]["months"])
            continue
        if base is None:
            other = next(iter(existing.values()), None)
            if other is not None:
                base = {
                    kk: v for kk, v in other.items() if kk not in ("kind", "history")
                }
            else:
                base = _resolve_inputs(CHIRPS_REVISION)
        Path(P[k]["output"]).mkdir(parents=True, exist_ok=True)
        write_json(P[k]["inputs"], {**base, "kind": k})
    pins = _pins()
    grid, area = _area()
    _open(pins)  # checks the cell centres against the CHIRPS grid
    log.info(
        "%s: grid %dx%d (%s..%s N, %s..%s E), %d tile(s); months %s..%s; CHIRPS %s",
        ",".join(SELECTED),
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
    """Create the empty cubes (or add the arrays of a new spell length)."""
    pins = _pins()
    months = _months(pins)
    grid, _ = _area()
    for k in SELECTED:
        root = K.create_store(
            C.cube_store_url(P[k]["url"]),
            grid,
            months,
            k,
            _lengths(k),
            _root_attrs(k, grid, months),
            _var_attrs(k),
        )
        if root["time"].shape[0] != len(months):
            raise SystemExit(
                f"{k}: store has {root['time'].shape[0]} months, inputs.json "
                f"{len(months)}: run update instead"
            )


def spells():
    """Indicators, tile by tile; finished tiles are skipped.

    Each tile reads the daily record once, for both kinds and every length not
    yet done.
    """
    pins = _pins()
    months = _months(pins)
    _, area = _area()
    roots = {k: C.open_store_rw(P[k]["url"]) for k in SELECTED}
    logs = {k: C.TileLog(P[k]["tile_log"]) for k in SELECTED}
    steps = {k: [f"d{n}" for n in _lengths(k)] for k in SELECTED}
    cube = _open(pins)
    t0, t1 = Q.day_range(cube, months)
    dates = cube.dates[t0:t1]
    tiles = C.tiles(area)

    def todo(tile):
        return [
            k
            for k in SELECTED
            if any(tile.key not in logs[k].done(s) for s in steps[k])
        ]

    pending = [t for t in tiles if todo(t)]
    log.info(
        "spells (%s): %d tile(s) to do of %d; %d days (%s..%s)",
        ",".join(SELECTED),
        len(pending),
        len(tiles),
        t1 - t0,
        dates[0],
        dates[-1],
    )
    for n, tile in enumerate(pending, 1):
        kinds = todo(tile)
        raw = Q.read_days(cube, t0, t1, tile, WORKERS)
        info = {"land_cells": int((raw != cube.fill).any(0).sum())}
        if info["land_cells"]:
            res = _compute(raw, cube, dates, months)
            info = _tile_info(raw, cube.fill, res)
            ry, rx = _rows(tile, area)
            for k in kinds:
                _write(roots[k], k, ry, rx, res)
            del res
        del raw
        for k in kinds:
            for s in steps[k]:
                logs[k].mark(s, tile.key, info)
        log.info("  tile %s (%d/%d) %s: %s", tile.key, n, len(pending), kinds, info)
    for k in SELECTED:
        C.consolidate(P[k]["url"])


def _check_store(kind, root, ry, rx, nd, s, lengths) -> dict:
    """Checks of one store over one tile; adds to the stats ``s``; returns arrays."""
    a = {
        nm: root[nm][:, ry, rx].astype("i4")
        for nm, _, _ in K.array_names(kind, lengths)
    }
    days = a[K.name(kind, "days")]
    mx = a[K.name(kind, "spell_max")]
    has = days != K.U8_FILL
    fills = [
        (v == (K.U16_FILL if "_mean_" in nm else K.U8_FILL)) for nm, v in a.items()
    ]
    s["partly_filled_cell_months"] += int(
        np.logical_or.reduce([f != ~has for f in fills]).sum()
    )
    s["cell_months_with_value"] += int(has.sum())
    s["cells_with_values"] += int(has.any(0).sum())
    s["days_above_month_length"] += int((has & (days > nd)).sum())
    s["max_above_days"] += int((has & (mx > days)).sum())
    s["max_without_days"] += int((has & ((days > 0) != (mx > 0))).sum())
    ndays = np.broadcast_to(nd, days.shape)
    s["kind_days"] += int(np.where(has, days, 0).sum())
    s["days"] += int(np.where(has, ndays, 0).sum())
    s["longest_run"] = max(s["longest_run"], int(np.where(has, mx, 0).max(initial=0)))
    prev = None
    for n in lengths:
        c = a[K.name(kind, "spell_count", n)]
        m = a[K.name(kind, "spell_mean", n)]
        s["spells_longer_than_days"] += int((has & (c * n > days)).sum())
        s["spell_count_inconsistent"] += int(
            (has & (((c > 0) & (mx < n)) | ((c == 0) & ((m > 0) | (mx >= n))))).sum()
        )
        s["spell_mean_out_of_range"] += int(
            (has & (c > 0) & ((m < 10 * n) | (m > 10 * mx))).sum()
        )
        s[f"cell_months_with_spell_d{n}"] = s.get(
            f"cell_months_with_spell_d{n}", 0
        ) + int((has & (c > 0)).sum())
        if prev is not None:
            s["counts_not_decreasing_with_length"] += int((has & (c > prev)).sum())
        prev = c
    return {"has": has, "days": days}


CHECKS = (
    "partly_filled_cell_months",
    "days_above_month_length",
    "max_above_days",
    "max_without_days",
    "spells_longer_than_days",
    "spell_count_inconsistent",
    "spell_mean_out_of_range",
    "counts_not_decreasing_with_length",
    "cells_with_values_not_as_built",
)
CROSS_CHECKS = (
    "value_in_one_store_only",
    "dry_plus_wet_not_month_length",
)


def verify():
    """Check each store, and the dry and wet stores against each other.

    The cross-store checks run whenever both stores exist with the same months.
    Sets ``build_complete`` on each checked store when nothing is wrong.
    """
    pins = _pins()
    months = _months(pins)
    _, area = _area()
    all_tiles = C.tiles(area)
    nd = days_in_month(months)[:, None, None]
    both = all(Path(P[k]["url"]).exists() for k in KINDS)
    if both:
        n = {
            k: zarr.open_group(C.cube_store_url(P[k]["url"]), mode="r")["time"].shape[0]
            for k in KINDS
        }
        both = n["dry"] == n["wet"] == len(months)
    kinds = KINDS if both else SELECTED
    roots = {k: zarr.open_group(C.cube_store_url(P[k]["url"]), mode="r") for k in kinds}
    lengths = {k: tuple(int(x) for x in roots[k].attrs["spell_lengths"]) for k in kinds}
    logs = {k: C.TileLog(P[k]["tile_log"]) for k in kinds}
    stats, problems = {}, {k: [] for k in kinds}
    for k in kinds:
        for n in lengths[k]:
            missing = [t.key for t in all_tiles if t.key not in logs[k].done(f"d{n}")]
            if missing:
                problems[k].append(f"d{n}: {len(missing)} tile(s) not done")
        stats[k] = {
            "land_cells": 0,
            "partly_missing_cell_months": 0,
            "cell_months_with_value": 0,
            "cells_with_values": 0,
            "kind_days": 0,
            "days": 0,
            "longest_run": 0,
            **{c: 0 for c in CHECKS},
        }
    cross = {c: 0 for c in CROSS_CHECKS}
    for tile in all_tiles:
        ry, rx = _rows(tile, area)
        got = {}
        for k in kinds:
            info = logs[k].done(f"d{lengths[k][0]}").get(tile.key, {})
            if not info.get("land_cells"):
                continue
            s = stats[k]
            s["land_cells"] += info["land_cells"]
            s["partly_missing_cell_months"] += info.get("partly_missing_cell_months", 0)
            before = s["cells_with_values"]
            got[k] = _check_store(k, roots[k], ry, rx, nd, s, lengths[k])
            if s["cells_with_values"] - before != info.get("cells_with_values"):
                s["cells_with_values_not_as_built"] += 1
        if both and len(got) == 2:
            d, w = got["dry"], got["wet"]
            ok = d["has"] & w["has"]
            cross["value_in_one_store_only"] += int((d["has"] != w["has"]).sum())
            cross["dry_plus_wet_not_month_length"] += int(
                (ok & (d["days"] + w["days"] != nd)).sum()
            )
    cross_problems = [f"{c} = {v}" for c, v in cross.items() if v]
    for k in kinds:
        s = stats[k]
        s["share_of_days"] = round(s["kind_days"] / max(s["days"], 1), 5)
        problems[k] += [f"{c} = {s[c]}" for c in CHECKS if s[c]]
        if both:
            problems[k] += [f"dry vs wet: {p}" for p in cross_problems]
        report = {
            "kind": k,
            "months": pins["months"],
            "spell_lengths": list(lengths[k]),
            **s,
            "cross_store": cross
            if both
            else "skipped: the other store is missing or has other months",
            "problems": problems[k],
        }
        write_json(f"{P[k]['output']}/verify.json", report)
        log.info("verify %s: %s", k, json.dumps(report))
    bad = {k: v for k, v in problems.items() if v}
    for k in SELECTED:
        if k not in bad:
            root = C.open_store_rw(P[k]["url"])
            root.attrs["build_complete"] = True
            C.consolidate(P[k]["url"])
    if bad:
        raise RuntimeError(
            "verify failed: "
            + "; ".join(f"{k}: {', '.join(v)}" for k, v in bad.items())
        )


def write_sources():
    """``sources.json`` of each store: input revision and span, method, code version."""
    for k in SELECTED:
        pins = _inputs(k)
        write_json(
            f"{P[k]['output']}/sources.json",
            {
                "dataset": P[k]["dataset"],
                "kind": k,
                "inputs": {kk: v for kk, v in pins.items() if isinstance(v, dict)},
                "attribution": CHIRPS_ATTRIBUTION,
                "months": pins["months"],
                "spell_lengths": list(_lengths(k)),
                "day_rule": DAY_RULE,
                "spell_rule": SPELL_RULE,
                "missing_rule": MISSING_RULE,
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


def _caveats(kind: str) -> list[str]:
    k = kind
    n = min(_lengths(k))
    other = KINDS[k]["other"]
    out = [
        _fill(
            "Day definitions are those of the ETCCDI indices: a dry day has less "
            "than 1 mm of precipitation, a wet day 1 mm or more. CHIRPS is stored in "
            "steps of 0.1 mm, and the test is made on the stored values, so the "
            "effective cut-off is 0.95 mm of the original CHIRPS value: days with "
            "0.95-1.0 mm count as wet. In the pilot regions 0.6-1.5% of all days "
            "are stored as exactly 1.0 mm."
        ),
        _fill(
            f"Spells are counted within each calendar month: a run of {k} days is cut "
            f"at the month's end, and each month uses only its own days. A {k} spell "
            f"from 28 June to 4 July counts as a 3-day run in June (too short for a "
            f"{n}-day spell) and a 4-day run in July. In the pilot regions "
            f"{MONTH_CUT_SHARE[k]} of the {k} spells of {n} days or more cross a "
            f"month end. The cut can raise the count (a 60-day dry season gives two "
            f"or three spells) or lower it (a 6-day spell split 3 + 3 is lost). A "
            f"spell split by a month end cannot be joined from the monthly values; "
            f"for full spell lengths across months use the daily CHIRPS cube "
            f"({CHIRPS_REPO}). `{k}_spell_max` of a month is at most the number of "
            f"days in it."
        ),
        _fill(
            "The month cut keeps these datasets consistent with the CDH heatwave "
            "datasets and with the reference R scripts of these indices, and makes "
            "each monthly value self-contained and reproducible from that month's "
            "days alone. Barrios-Perez et al. (2021) also computed these indices "
            "within fixed periods (rice growing seasons). The values are identical "
            f"to xclim's {k}_spell_frequency, {k}_spell_total_length and "
            f"maximum_consecutive_{k}_days applied to each calendar month "
            "separately. Applied to the whole daily series, xclim finds the spells "
            "before splitting them into months, so its monthly counts differ."
        ),
        _fill(
            f"`{k}_spell_max` is the longest run of any length within the month, the "
            f"monthly analogue of the ETCCDI index {KINDS[k]['etccdi']}. "
            f"`{k}_spell_count_d{n}` and `{k}_spell_mean_d{n}` count only runs of "
            f"{n} days or more; both are 0 in months without one. `{k}_days` + "
            f"`{other}_days` (from the companion dataset) equals the number of days "
            f"in the month."
        ),
        _fill(
            f"A cell-month with any missing day has no value in any variable. CHIRPS "
            f"had no partly missing land cell-month in the pilot regions. Updates "
            f"recompute the latest {RECOMPUTE_MONTHS} months, because CHIRPS can "
            f"revise recent months."
        ),
        _fill(
            "The definitions follow Barrios-Perez et al. (2021), who used these "
            "indices per rice growing season at 26 IDEAM stations in Tolima and "
            "Huila, Colombia, 1984-2012, to assess ENSO: El Nino brought more dry "
            "days and longer dry spells, La Nina longer and more frequent wet "
            "spells. Their Supplementary Material B defines a dry (wet) day as one "
            "with precipitation below (above) 1 mm (Chaudhary et al., 2017); a dry "
            "(wet) spell as five or more consecutive dry (wet) days immediately "
            "followed by a wet (dry) day (dos Santos et al., 2016, cited there as "
            "Neves et al.); the average length of the spells (Lovino et al., 2018)"
            + (
                "; and the maximum dry spell length as the largest number of "
                "consecutive days with less than 1 mm (Sushama et al., 2010), which "
                "is `dry_spell_max`."
                if k == "dry"
                else ". They give a maximum length for dry spells only, and also "
                "use the intensity of wet spells, which is not included here."
            )
            + " The differences: here a day of exactly 1 mm is wet (ETCCDI); a run "
            "that reaches the month's last day also counts as a spell, while the "
            "2021 study requires a spell to be immediately followed by a day of the "
            "other kind; and the indices come from CHIRPS per calendar month, not "
            "from stations per growing season."
        ),
    ]
    if k == "dry":
        out.append(
            _fill(
                f"A {n}-day dry spell is a short one. Salack et al. (2014) class daily "
                f"dry spells in the West African Sahel as DS1 (1-4 days), DS2 (5-7), "
                f"DS3 (8-14) and DS4 (more than 14 days) and find the short classes "
                f"not detrimental to crop development. For a longer threshold use "
                f"`dry_spell_max`: `dry_spell_max` >= 7 (or 10) means the month had at "
                f"least one dry spell of 7 (10) days or more within it. Chimimba et al. "
                f"(2023) count dry spells of 7, 10, 15 and 20 days (days below 1 mm) "
                f"for agriculture in Malawi; Barron et al. (2003) use spells of 10 "
                f"days or more for maize in semi-arid east Africa. The number of such "
                f"longer spells cannot be derived from these variables."
            ),
        )
    else:
        out.append(
            _fill(
                "A wet spell here is only a run of days with 1 mm or more; no crop "
                "threshold is implied. `wet_spell_max` is the monthly analogue of "
                "CWD; `wet_spell_max` >= L tells whether the month had a wet spell of "
                "L days or more."
            ),
        )
    out.append(
        f"Chunks are ({C.TIME_CHUNK} months, {C.TILE}, {C.TILE} cells), as the CDH "
        "SPEI, SPI and\n  heatwave cubes: regional time series are fast, global "
        "maps of a single month\n  are slower."
    )
    return out


def write_card():
    """Hugging Face dataset card (README.md) of each store."""
    for k in SELECTED:
        _write_card(k)


def _write_card(k: str):
    pins = _inputs(k)
    grid, _ = _area()
    ns = _lengths(k)
    n = ns[0]
    first, last = pins["months"]
    kd = KINDS[k]
    other = kd["other"]
    repo = P[k]["hf_repo"]
    url = f"https://huggingface.co/datasets/{repo}"
    store = P[k]["store_name"]
    region = "global " if BBOX is None else ""
    lats = f"{_lat_label(grid.south)} to {_lat_label(grid.north)}"
    caveat_lines = "\n".join(f"* {c}" for c in _caveats(k))
    unsuitable_lines = "\n".join(f"* {u}: {r}." for u, r in NOT_SUITABLE[k])
    length_rows = "\n".join(
        f"| `{k}_spell_count_d{m}` | 1 | uint8 | Number of {k} spells ({m} or more "
        f"consecutive {kd['days']}) within the month. |\n"
        f"| `{k}_spell_mean_d{m}` | days | uint16 (scale 0.1) | Mean length of "
        f"those spells, one decimal; 0 without such a spell. |"
        for m in ns
    )
    text = f"""---
license: cc-by-4.0
pretty_name: {kd["title"]}
tags: [{k}-spells, precipitation, climate, monthly, gridded, zarr]
---

# {kd["title"]}

Monthly counts of {kd["days"]} and of {k} spells for every month from
{first[:4]} to {last}, on the {region}CHIRPS v3 grid (0.05 degree, {lats}),
stored as a chunked Zarr v3 datacube. They are computed from CHIRPS v3 daily
precipitation. A {kd["day"]} has {kd["rule"]} (the ETCCDI definition); a {k}
spell is at least {n} consecutive {kd["days"]} within the calendar month. Only
land cells have values. The companion dataset
[{_dataset(other)}](https://huggingface.co/datasets/{P[other]["hf_repo"]}) holds the
{other} spells on the same grid, months and chunks.

## Coverage

| | |
|---|---|
| Time | {first} to {last} (monthly) |
| Bounding box | {grid.west}, {grid.south}, {grid.east}, {grid.north} (W, S, E, N) |
| Resolution | 0.05 degree (about 5.5 km at the equator) |
| CRS | EPSG:4326 |
| {kd["day"].capitalize()} | {kd["rule"]} |
| Minimum spell length | {", ".join(map(str, ns))} days (`dN` in the names) |

## Variables

| Name | Unit | Type | Description |
|---|---|---|---|
| `{k}_days` | 1 | uint8 | Number of {kd["days"]} in the month ({kd["rule"]}). |
{length_rows}
| `{k}_spell_max` | 1 | uint8 | Length in days of the longest run of {kd["days"]} within the month, of any length; 0 without a {kd["day"]}. |
| `time`, `lat`, `lon` | {C.TIME_UNITS}, degree | int32, float64 | Coordinates; `time` is the first day of the month. |
| `time_bnds` | days | int32 | First and last day of each month. |
| `spatial_ref` | - | int32 | CRS information (EPSG:4326). |

Missing values: 255 (uint8) and 65535 (uint16), decoded to NaN by xarray. The
counts have units `1`, so that xarray reads them as numbers and not as time
durations.

## Usage

```python
import xarray as xr

url = "{url}/resolve/main/{store}"
ds = xr.open_zarr(url, consolidated=True, chunks={{}})

# {kd["days"]} per month at one location (Niamey, Niger)
ts = ds.{k}_days.sel(lat=13.5, lon=2.1, method="nearest").load()

# months with a {k} spell of 10 days or more, July 2015, Dry Corridor
m = (ds.{k}_spell_max.sel(time="2015-07-01", lat=slice(15, 12), lon=slice(-90, -86)) >= 10).load()
```

Only the chunks needed for the selection are downloaded. The counts open as
float32 with NaN outside land; `{k}_spell_mean_d{n}` is decoded to days
automatically (`scale_factor` 0.1).

## Caveats

{caveat_lines}

### Not suitable for

{unsuitable_lines}

## Provenance

* Precipitation: CHIRPS v3.0 daily (RNL, ERA5-disaggregated), from
  [{CHIRPS_REPO}](https://huggingface.co/datasets/{CHIRPS_REPO})
  (revision `{pins["chirps"]["revision"][:12]}`), stored in steps of 0.1 mm.
* Method: per cell and calendar month, the {kd["days"]} ({kd["rule"]}, decided
  on the stored values) and the runs of consecutive {kd["days"]} inside the
  month: the number and mean length of the runs of at least {n} days and the
  longest run. A cell-month with any missing day has no value.
* Storage: Zarr v3, Zstandard level 5, chunks ({C.TIME_CHUNK}, {C.TILE}, {C.TILE}).
* Code: https://github.com/CGIAR-Climate-Data-Hub/cdh-data-pipeline

## Attribution

{CHIRPS_ATTRIBUTION}
"""
    accessed = pins["chirps"].get("accessed", pins["resolved"])
    text += f"""
## Citation

{CHIRPS_CITATION.format(accessed=accessed)}{METHOD_CITATION[k]}
---

Metadata follows the [CGIAR CDH metadata standard](https://github.com/CGIAR-Climate-Data-Hub/cdh-metadata-standard)
{CDH_STANDARD}. The full record ships beside the data as
[`{P[k]["dataset"]}.yaml`]({url}/blob/main/{P[k]["dataset"]}.yaml).
"""
    Path(P[k]["output"], "README.md").write_text(text, encoding="utf-8")
    log.info("wrote %s/README.md", P[k]["output"])


def write_cdh():
    """CDH metadata record (``<dataset>.yaml``) of each store, v0.5.0."""
    for k in SELECTED:
        _write_cdh(k)


def _write_cdh(k: str):
    import yaml

    pins = _inputs(k)
    grid, _ = _area()
    today = _today()
    kd = KINDS[k]
    ns = _lengths(k)
    repo = P[k]["hf_repo"]
    variables = [
        {
            "name": K.name(k, "days"),
            "description": f"Number of {kd['days']} in the month ({kd['rule']}).",
            "data_type": "uint8",
            "unit": "1",
            "nodata": K.U8_FILL,
        }
    ]
    for n in ns:
        variables += [
            {
                "name": K.name(k, "spell_count", n),
                "description": f"Number of {k} spells of at least {n} consecutive "
                f"{kd['days']} within the month (cut at the month's end).",
                "data_type": "uint8",
                "unit": "1",
                "nodata": K.U8_FILL,
            },
            {
                "name": K.name(k, "spell_mean", n),
                "description": "Mean length of those spells within the month; uint16, "
                "scale_factor 0.1; 0 without such a spell.",
                "data_type": "uint16",
                "unit": "days",
                "nodata": K.U16_FILL,
            },
        ]
    variables += [
        {
            "name": K.name(k, "spell_max"),
            "description": f"Length in days of the longest run of {kd['days']} within "
            f"the month, any length (monthly analogue of {kd['etccdi']}); 0 without a "
            f"{kd['day']}.",
            "data_type": "uint8",
            "unit": "1",
            "nodata": K.U8_FILL,
        },
        {
            "name": "time_bnds",
            "description": f"First and last day of each month, as {C.TIME_UNITS}; "
            "dimensions (time, bnds).",
            "data_type": "int32",
            "unit": C.TIME_UNITS,
        },
    ]
    title = kd["title"]
    rec = {
        "cdh_schema_version": CDH_STANDARD,
        "extensions": [f"{CDH_BASE}/extensions/cdh/schema.json"],
        "id": P[k]["dataset"],
        "title": title,
        "version": RECORD_VERSION,
        "description": (
            f"Monthly {kd['days']} and {k} spells from CHIRPS v3 daily precipitation. "
            f"A {kd['day']} has {kd['rule']} (ETCCDI); spells are runs of "
            f"consecutive {kd['days']} within the calendar month: the number and mean "
            f"length of those of at least {', '.join(map(str, ns))} days and the "
            "longest run. Spells crossing a month end are split; the daily CHIRPS "
            f"cube ({CHIRPS_REPO}) gives full spell lengths."
        ),
        "license": "CC-BY-4.0",
        "attribution": CHIRPS_ATTRIBUTION,
        "resource_type": "dataset",
        "keywords": [*kd["keywords"], "precipitation", "monthly", "gridded"],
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
            "url": f"https://huggingface.co/datasets/{repo}",
        },
        "related_publications": [
            {"doi": "10.15780/G2JQ0P"},  # CHIRPS3 data repository
            {"doi": "10.1038/s41597-026-07096-4"},  # Funk et al. 2026
            *({"doi": d} for d in METHOD_DOIS[k]),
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
                        "url": f"https://huggingface.co/datasets/{CHIRPS_REPO}",
                        "title": "CHIRPS v3 daily Zarr (RNL)",
                    }
                ],
            },
            {
                "id": "spells",
                "description": f"{DAY_RULE}; spells: {SPELL_RULE}; {MISSING_RULE}.",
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
                        "url": f"https://huggingface.co/datasets/{repo}/resolve/main/"
                        f"{P[k]['store_name']}",
                        "title": "HTTPS",
                    }
                ],
                "processing_steps": ["spells"],
                "media_type": "application/vnd.zarr; version=3",
            }
        ],
        "cdh": {
            "domain": ["climate"],
            "usage": {
                "not_recommended_for": [
                    {"use": use, "reason": reason} for use, reason in NOT_SUITABLE[k]
                ]
            },
        },
    }
    path = Path(P[k]["output"], f"{P[k]['dataset']}.yaml")
    header = (
        f"# yaml-language-server: $schema={CDH_BASE}/schemas/profiles/cdh.schema.json\n"
    )
    path.write_text(
        header + yaml.safe_dump(rec, sort_keys=False, width=100), encoding="utf-8"
    )
    log.info("wrote %s", path)


def refresh_metadata():
    """Bring the indicator attributes of existing stores to the current
    definitions and re-consolidate. Rewrites ``zarr.json`` files only, never a
    chunk; run ``write_card`` and ``write_cdh`` after it.
    """
    for k in SELECTED:
        _inputs(k)
        root = C.open_store_rw(P[k]["url"])
        changed = K.refresh_indicator_attrs(root, k, _lengths(k), _var_attrs(k))
        C.consolidate(P[k]["url"])
        log.info(
            "refresh_metadata %s: %d array(s) changed%s",
            k,
            len(changed),
            f": {', '.join(changed)}" if changed else "",
        )


def update():
    """Add new months and recompute the last ``RECOMPUTE_MONTHS``.

    Spells are cut at month ends, so a month depends only on its own days: no
    look-back is needed. Re-pins CHIRPS to its current revision, for every
    selected kind, from one read per tile.
    """
    old = _pins()
    old_months = _months(old)
    pins = _resolve_inputs()
    months = _months(pins)
    if months[0] != old_months[0]:
        raise SystemExit("the first month changed; rebuild instead of updating")
    start = max(len(old_months) - RECOMPUTE_MONTHS, 0)
    rows = slice(start, len(months))
    step = f"update-{pins['months'][1]}"
    _, area = _area()
    roots, logs = {}, {}
    for k in SELECTED:
        roots[k] = C.open_store_rw(P[k]["url"])
        roots[k].attrs["build_complete"] = False
        C.extend_time(roots[k], months, ())
        logs[k] = C.TileLog(P[k]["tile_log"])
    cube = _open(pins)
    t0, t1 = Q.day_range(cube, months[rows])
    dates = cube.dates[t0:t1]
    first = {k: f"d{_lengths(k)[0]}" for k in SELECTED}
    log.info(
        "update %s: months %s..%s (recompute from %s)",
        ",".join(SELECTED),
        *pins["months"],
        months[start],
    )
    for tile in C.tiles(area):
        kinds = [k for k in SELECTED if tile.key not in logs[k].done(step)]
        if not kinds:
            continue
        land = [
            k
            for k in kinds
            if logs[k].done(first[k]).get(tile.key, {}).get("land_cells")
        ]
        if land:
            ry, rx = _rows(tile, area)
            raw = Q.read_days(cube, t0, t1, tile, WORKERS)
            res = _compute(raw, cube, dates, months[rows])
            for k in land:
                _write(roots[k], k, ry, rx, res, rows)
            del raw, res
        for k in kinds:
            logs[k].mark(step, tile.key, {})
    for k in SELECTED:
        roots[k].attrs.update(time_coverage_end=str(months[-1]), last_updated=_today())
        o = _inputs(k)
        history = o.get("history", []) + [{kk: o[kk] for kk in ("resolved", "months")}]
        write_json(P[k]["inputs"], {**pins, "kind": k, "history": history})
        C.consolidate(P[k]["url"])
    log.info("update done; run verify, then write_sources, write_card and write_cdh")


def publish_plan():
    """Report what ``publish`` would send to Hugging Face. Sends nothing.

    Also checks that the token can write to each repo's organisation.
    """
    from huggingface_hub import HfApi

    me = HfApi().whoami()
    for k in SELECTED:
        p = P[k]
        local = hf.local_files(Path(p["output"]), p["store_name"], HF_SIDECARS[k])
        in_store = [
            f for kk, f in local.items() if kk.startswith(f"{p['store_name']}/")
        ]
        log.info(
            "target https://huggingface.co/datasets/%s: %d files, %.2f GB "
            "(store %d files, %.2f GB; sidecars %s)",
            p["hf_repo"],
            len(local),
            sum(f.stat().st_size for f in local.values()) / 1e9,
            len(in_store),
            sum(f.stat().st_size for f in in_store) / 1e9,
            sorted(kk for kk in local if not kk.startswith(f"{p['store_name']}/")),
        )
        owner = p["hf_repo"].split("/")[0]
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
                log.info(
                    "token of %s has role %r in %s", me["name"], roles[owner], owner
                )
        log.info(
            "plan for %s: %s",
            p["hf_repo"],
            hf.publish(
                p["output"], p["hf_repo"], p["store_name"], HF_SIDECARS[k], dry_run=True
            ),
        )


def publish():
    """Send the files that differ from each Hugging Face repo, then confirm it matches."""
    for k in SELECTED:
        p = P[k]
        pins = _inputs(k)
        result = hf.publish(
            p["output"],
            p["hf_repo"],
            p["store_name"],
            HF_SIDECARS[k],
            message=f"{p['store_name']}: coverage {pins['months'][0]} to "
            f"{pins['months'][1]}",
        )
        log.info("published %s: %s", k, result)


if __name__ == "__main__":
    run(
        inspect,
        create_store,
        spells,
        verify,
        write_sources,
        write_card,
        write_cdh,
        on_request=(update, refresh_metadata, publish_plan, publish),
    )
