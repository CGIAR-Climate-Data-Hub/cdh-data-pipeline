"""Keep a cube built by :mod:`cdh_data_pipeline.daily_cube` in step with its source.

A published cube drifts from its source two ways, and both are the same problem:
some day in the cube no longer matches what the server holds.

**new data**
    Days published since the last run. Beyond the cube's end they extend the time
    axis; inside it they fill a gap the build never had.
**reprocessed or repaired data**
    A day whose upstream content changed -- CHC republishes months, and ERA5T is
    replaced by ERA5 final weeks later -- or a day that is nodata locally because
    its source raster was corrupt.

Both are found the same way: list what the server has, compare each day's
signature against the one recorded at ingest, act on the difference. So the
updater never works from a calendar. Running it twice is a no-op; running it
after a reprocessing event re-ingests exactly the days that changed; and a day
left nodata by a bad file is never recorded, so it reappears as work until it is
actually written.

Where the state lives
---------------------
``<dataset prefix>/update-state.json``, beside the store and inside the dataset's
own prefix, written with the same ``write_json`` the recipes use for
``sources.json``. It is url-addressed, so it works against ``s3://`` unchanged,
and deleting the prefix deletes it with the data (CONVENTIONS.md).

Not the store's root attrs, which is where per-*file* provenance goes for
datasets built from a handful of yearly files. This state is per *day* per
variable: CHIRTS-ERA5 from 1981 is ~16,600 days x 2 variables. As a root attr
that is megabytes of JSON re-read on every ``open_group`` and duplicated by
``consolidate_metadata`` -- it would make the published cube slow to open for
every consumer, to record something only the updater reads.
"""

from __future__ import annotations

import json
import time as _time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import zarr

from cdh_data_pipeline.daily_cube import GridSpec, cube_store
from cdh_data_pipeline.recipe import log
from cdh_data_pipeline.storage import open_store, write_json
from cdh_data_pipeline.utils import MeteoVariable
from cdh_data_pipeline.zarr import EPOCH, open_for_write

from .remote import ArchiveRemote, RemoteFile

STATE_NAME = "update-state.json"


def _split_url(url: str) -> tuple[str, str]:
    """``(prefix, name)`` for a url, without ``pathlib`` touching the scheme."""
    prefix, _, name = url.rstrip("/").rpartition("/")
    return prefix, name


def read_json(url: str) -> dict:
    """Read a JSON document from a local path or object-store url; {} if absent."""
    prefix, name = _split_url(url)
    try:
        return json.loads(bytes(open_store(prefix).get(name).bytes()))
    except FileNotFoundError:
        return {}
    except Exception as exc:  # obstore raises its own not-found type
        if type(exc).__name__ in {"NotFoundError", "FileNotFoundError"}:
            return {}
        raise


def convert_legacy_state(old: Mapping, variables: Sequence[MeteoVariable]) -> dict:
    """Turn a GeoSPOptimizer state file into this updater's format.

    The old updater kept ``{date: {"signature", "ingested", "source", ...}}``
    per variable, or, in its first single-variable form, directly under
    ``days``. Only the signature is carried over: it is what decides whether a
    day is current. Re-recording from the archive instead would stamp days that
    CHC has since republished as current, and they would never be re-ingested.
    """
    days = dict(old.get("days", {}))
    keys = [v.key for v in variables]
    if days and not set(days) <= set(keys):
        if len(keys) != 1:
            raise ValueError(
                f"legacy state has keys {sorted(days)[:3]}..., not variables {keys}"
            )
        days = {keys[0]: days}
    state = {k: v for k, v in old.items() if k not in {"days", "migrated_from"}}
    state["days"] = {
        var: {
            d: e["signature"] if isinstance(e, dict) else e for d, e in bucket.items()
        }
        for var, bucket in days.items()
    }
    return state


@dataclass
class CubePlan:
    """What an update would do, per variable, before it does it."""

    append: dict[str, list[RemoteFile]] = field(default_factory=dict)
    revise: dict[str, list[RemoteFile]] = field(default_factory=dict)
    unchanged: int = 0
    before_start: int = 0
    incomplete_months: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not any(self.append.values()) and not any(self.revise.values())

    def for_variable(self, key: str) -> list[RemoteFile]:
        return sorted(
            self.append.get(key, []) + self.revise.get(key, []), key=lambda r: r.day
        )

    def describe(self) -> str:
        parts = []
        for key in sorted(set(self.append) | set(self.revise)):
            new, rev = len(self.append.get(key, [])), len(self.revise.get(key, []))
            if not (new or rev):
                continue
            bits = []
            if new:
                d = self.append[key]
                bits.append(f"{new} new ({d[0].day} -> {d[-1].day})")
            if rev:
                bits.append(f"{rev} to re-ingest")
            parts.append(f"{key}: " + ", ".join(bits))
        if not parts:
            parts.append("nothing to do")
        if self.incomplete_months:
            parts.append(
                "skipping incomplete month(s): " + ", ".join(self.incomplete_months)
            )
        if self.before_start:
            parts.append(f"{self.before_start} day(s) precede the cube's start")
        return "; ".join(parts) + f" ({self.unchanged} already current)"


class CubeUpdater:
    """Keep a datacube in step with its source archive.

    Parameters
    ----------
    url
        The ``.zarr`` store url. State is written beside it, in the same prefix.
    require_complete_months
        Ingest a month only once every day of it is published. Right for CHIRPS,
        which drops a whole month at a time; wrong for CHIRTS, which trickles
        individual days at a ~5-day lag and would otherwise be held back by up to
        a month.
    verify
        Optional callable run before recording existing days, to confirm the cube
        holds what the caller thinks. Recording state writes down whatever it is
        told, so an unverified guess becomes a wrong label that later updates act
        on.
    legacy_state
        Url of a state file written by the GeoSPOptimizer updater
        (``<store>.update-state.json``). Read once, when this updater has no
        state of its own yet, and converted; see :func:`convert_legacy_state`.
    """

    def __init__(
        self,
        url: str,
        remote: ArchiveRemote,
        variables: Sequence[MeteoVariable],
        grid: GridSpec,
        require_complete_months: bool = False,
        cache_dir=None,
        workers: int = 1,
        verify: Callable[[], None] | None = None,
        extra_state: Mapping | None = None,
        legacy_state: str | None = None,
    ):
        self.url = url.rstrip("/")
        self.legacy_state = legacy_state
        self.remote = remote
        self.variables = list(variables)
        self.grid = grid
        self.require_complete_months = require_complete_months
        # A download cache is genuinely local, so Path is right here.
        self.cache_dir = Path(cache_dir or "input/_raster_cache")
        self.workers = workers
        self.verify = verify
        self.extra_state = dict(extra_state or {})
        self.prefix = _split_url(self.url)[0]
        self.state_url = f"{self.prefix}/{STATE_NAME}"

    # ----------------------------------------------------------------- state

    def load_state(self) -> dict:
        state = read_json(self.state_url)
        if not state and self.legacy_state:
            old = read_json(self.legacy_state)
            if old:
                state = convert_legacy_state(old, self.variables)
                clash = {
                    k: (state[k], v)
                    for k, v in self.extra_state.items()
                    if k in state and state[k] != v
                }
                if clash:
                    raise ValueError(
                        f"{self.legacy_state} disagrees with this recipe "
                        f"(legacy, recipe): {clash}"
                    )
                state.update(self.extra_state)
                state["adopted_from"] = self.legacy_state
                self.save_state(state)
                log.info(
                    "adopted %s: %s",
                    self.legacy_state,
                    {k: len(v) for k, v in state["days"].items()},
                )
        # One state file per prefix: two datasets sharing a prefix would read
        # each other's days and skip or re-ingest the wrong ones.
        mine, theirs = self.extra_state.get("mission"), state.get("mission")
        if mine and theirs and mine != theirs:
            raise ValueError(
                f"{self.state_url} belongs to {theirs!r}, not {mine!r}; give each "
                "dataset its own OUTPUT prefix"
            )
        state.setdefault("days", {})
        return state

    def save_state(self, state: dict) -> None:
        write_json(self.state_url, state)

    # ------------------------------------------------------------- cube info

    def _root(self, mode: str = "r"):
        return zarr.open_group(cube_store(self.url), mode=mode, use_consolidated=False)

    def cube_span(self) -> tuple[date, date]:
        root = self._root()
        days = EPOCH + np.asarray(root["time"][:]).astype("timedelta64[D]")
        return days.min().astype(object), days.max().astype(object)

    def present_days(self, var: MeteoVariable) -> set[date]:
        """Dates this variable actually holds data for.

        Sampled coarsely: a day that was never written is uniformly fill, so any
        land pixel settles it. A day left nodata by a corrupt source file is
        therefore *not* present, and will be planned as work -- which is how a bad
        raster repairs itself on the next run.
        """
        root = self._root()
        days = EPOCH + np.asarray(root["time"][:]).astype("timedelta64[D]")
        sample = np.asarray(root[var.nc_name][:, ::101, ::401])
        ok = (sample != var.fill).any(axis=(1, 2))
        return {d.astype(object) for d, good in zip(days, ok) if good}

    def record_existing(self, progress: bool = True) -> dict:
        """Record upstream signatures for the days the cube already holds.

        Run once after building from a local archive. Without it every day looks
        un-ingested and the first update re-downloads the whole record. Reads
        directory listings only -- no rasters.
        """
        if self.verify is not None:
            self.verify()
        state = self.load_state()
        state.update(self.extra_state)
        days = state["days"]
        start, end = self.cube_span()
        now = datetime.now().isoformat(timespec="seconds")
        totals = {}
        for var in self.variables:
            present = self.present_days(var)
            bucket = days.setdefault(var.key, {})
            for year in range(start.year, end.year + 1):
                for r in self.remote.list_year(var.key, year):
                    if start <= r.day <= end and r.day in present:
                        bucket[r.day.isoformat()] = r.signature
            totals[var.key] = len(bucket)
            if progress:
                log.info("  %s: recorded %d day(s)", var.key, len(bucket))
        state["recorded"] = now
        self.save_state(state)
        return {"recorded": totals, "cube_span": [str(start), str(end)]}

    # ------------------------------------------------------------------ plan

    def plan(self, through: date | None = None) -> CubePlan:
        seen = self.load_state()["days"]
        cube_start, cube_end = self.cube_span()
        today = through or date.today()
        plan = CubePlan()

        for var in self.variables:
            bucket = seen.get(var.key, {})
            new, rev = [], []
            for year in range(cube_start.year, today.year + 1):
                rows = self.remote.list_year(var.key, year)
                if not rows:
                    continue
                if self.require_complete_months:
                    done = self.remote.complete_months(var.key, year)
                    months = {(year, r.day.month) for r in rows}
                    for ym in sorted(months - done):
                        label = f"{ym[0]}-{ym[1]:02d}"
                        if label not in plan.incomplete_months:
                            plan.incomplete_months.append(label)
                    rows = [r for r in rows if (year, r.day.month) in done]
                for r in rows:
                    if r.day > today:
                        continue
                    if r.day < cube_start:
                        plan.before_start += 1
                        continue
                    if bucket.get(r.day.isoformat()) == r.signature:
                        plan.unchanged += 1
                    elif r.day > cube_end:
                        new.append(r)  # extends the time axis
                    else:
                        # Inside the span: reprocessed upstream, or a day the
                        # build left nodata. Both are in-place writes.
                        rev.append(r)
            plan.append[var.key] = sorted(new, key=lambda r: r.day)
            plan.revise[var.key] = sorted(rev, key=lambda r: r.day)
        return plan

    # ----------------------------------------------------------------- apply

    def apply(
        self, plan: CubePlan, keep_downloads: bool = False, progress: bool = True
    ) -> dict:
        """Download, check and write the planned days.

        Two passes. The first downloads every planned raster and reads it, so it is
        known which days can be written before anything is. The second grows the
        time axis only to the newest new day that every variable could read, and
        writes the days that were read, in runs of consecutive days. A day that
        could not be read is never written: an existing day keeps the values it
        has, a new day stays fill. Either way it is left unrecorded, so the next
        run retries it. ``time_coverage_end`` therefore never names a trailing day
        that some variable is missing.
        """
        if plan.empty:
            return {"written": 0, "seconds": 0.0}

        state = self.load_state()
        state.update(self.extra_state)
        store = cube_store(self.url)
        root = open_for_write(store)
        axis = self._axis(root)
        old_end = axis[-1]
        t0 = _time.time()
        failed: list[str] = []

        # Pass 1: download and read everything, writing nothing.
        todo = {v.key: plan.for_variable(v.key) for v in self.variables}
        paths: dict[str, list[Path | None]] = {}
        readable: dict[str, set[date]] = {}
        for var in self.variables:
            if not todo[var.key]:
                continue
            paths[var.key] = self.remote.download_many(
                todo[var.key], self.cache_dir, workers=self.workers, progress=progress
            )
            readable[var.key] = set()
            # paths is positional: a failed download is None at its own index, so
            # a day never takes another day's raster.
            for r, p in zip(todo[var.key], paths[var.key]):
                try:
                    if p is None:
                        raise OSError("download failed")
                    self._read(p)
                except Exception as exc:  # noqa: BLE001  reported per day
                    why = f"{type(exc).__name__}: {str(exc)[:60]}"
                    failed.append(f"{var.key} {r.day}: {why}")
                    log.warning(
                        "  %s %s could not be read (%s); %s; retried next run",
                        var.key,
                        r.day,
                        why,
                        "kept existing values"
                        if r.day <= old_end
                        else "left nodata (new day)",
                    )
                    continue
                readable[var.key].add(r.day)

        # The axis is shared, so it ends at the newest new day all variables read.
        horizon = old_end
        heads = [
            max((d for d in readable[k] if d > old_end), default=old_end)
            for k in readable
            if any(r.day > old_end for r in todo[k])
        ]
        if heads:
            horizon = min(heads)
        for k, days in readable.items():
            later = sorted(d for d in days if d > horizon)
            for d in later:
                log.warning(
                    "  %s %s read, but not every variable has it yet; "
                    "not written, retried next run",
                    k,
                    d,
                )
            days.difference_update(later)

        written = 0
        if any(readable.values()):
            # A reader that finds this false is looking at a store mid-write.
            root.attrs["build_complete"] = False
            if horizon > old_end:
                self._grow(root, horizon)
                if progress:
                    log.info("  axis extended to %s", horizon)

            # Pass 2: write the days that were read, in consecutive runs.
            for var in self.variables:
                ok = [r for r in todo[var.key] if r.day in readable.get(var.key, ())]
                if not ok:
                    continue
                bucket = state["days"].setdefault(var.key, {})
                where = dict(zip(todo[var.key], paths[var.key]))
                for run in _contiguous(ok):
                    if progress:
                        log.info(
                            "  %s: %s -> %s (%d day(s))",
                            var.key,
                            run[0].day,
                            run[-1].day,
                            len(run),
                        )
                    block = np.stack([var.encode(self._read(where[r])) for r in run])
                    i0 = (run[0].day - axis[0]).days
                    root[var.nc_name][i0 : i0 + len(run)] = block
                    del block
                    written += len(run)
                    for r in run:
                        bucket[r.day.isoformat()] = r.signature
                    self.save_state(state)  # checkpoint per run

        if not keep_downloads:
            for ps in paths.values():
                for p in ps:
                    if p is not None:
                        p.unlink(missing_ok=True)

        axis = self._axis(root)
        now = datetime.now().isoformat(timespec="seconds")
        if written:
            root.attrs["time_coverage_start"] = str(axis[0])
            root.attrs["time_coverage_end"] = str(axis[-1])
            root.attrs["last_updated"] = now
            root.attrs["build_complete"] = True
            zarr.consolidate_metadata(store)
            state["updated"] = now
            self.save_state(state)

        out = {
            "written": written,
            "seconds": round(_time.time() - t0, 1),
            "coverage": [str(axis[0]), str(axis[-1])],
        }
        if failed:
            out["failed"] = failed
            if progress:
                log.warning(
                    "%d day(s) could not be read; existing days kept their values, "
                    "new days stay nodata, and all are retried next run",
                    len(failed),
                )
        return out

    def _read(self, path: Path) -> np.ndarray:
        """One raster as float32, nodata as NaN; raises if it is not on the grid."""
        import rasterio

        with rasterio.open(path) as src:
            if (src.height, src.width) != (self.grid.height, self.grid.width):
                raise ValueError(f"grid {src.height}x{src.width}")
            arr = src.read(1).astype(np.float32, copy=False)
        arr[arr == self.grid.nodata] = np.nan
        return arr

    def _grow(self, root, newest: date) -> None:
        """Extend the time axis, and every variable with it, through ``newest``."""
        stored = np.asarray(root["time"][:])
        s0 = int(stored[0])
        n = (newest - (EPOCH + np.timedelta64(s0, "D")).astype(object)).days + 1
        for var in self.variables:
            a = root[var.nc_name]
            a.resize((n, a.shape[1], a.shape[2]))
        root["time"].resize((n,))
        root["time"][len(stored) : n] = np.arange(
            s0 + len(stored), s0 + n, dtype="int32"
        )

    def update(
        self,
        through: date | None = None,
        dry_run: bool = False,
        keep_downloads: bool = False,
        progress: bool = True,
    ) -> dict:
        plan = self.plan(through=through)
        if progress:
            log.info("plan: %s", plan.describe())
        if dry_run or plan.empty:
            return {"plan": plan.describe(), "written": 0, "dry_run": dry_run}
        result = self.apply(plan, keep_downloads=keep_downloads, progress=progress)
        result["plan"] = plan.describe()
        return result

    # -------------------------------------------------------------- plumbing

    @staticmethod
    def _axis(root) -> list[date]:
        return (
            (EPOCH + np.asarray(root["time"][:]).astype("timedelta64[D]"))
            .astype(object)
            .tolist()
        )


def _contiguous(files: Sequence[RemoteFile]) -> list[list[RemoteFile]]:
    """Split a date-sorted list into runs of consecutive calendar days."""
    runs: list[list[RemoteFile]] = []
    for r in files:
        if runs and r.day - runs[-1][-1].day == timedelta(days=1):
            runs[-1].append(r)
        else:
            runs.append([r])
    return runs
