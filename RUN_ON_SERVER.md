# Running the global SPEI build on a server

`recipes/spei.py` builds `spei-chirps-v3-agera5-monthly`: monthly SPEI on the
CHIRPS v3 grid (0.05 deg, 60 N - 60 S, 2400 x 7200), **1981-01 to 2026-10**,
CHIRPS v3 precipitation minus AgERA5 FAO-56 Penman-Monteith ET0, calibration
1991-2020. CHIRPS is read over HTTPS from Hugging Face and AgERA5 from ECMWF's
ARCO service, so the server needs internet access and a CDS key, but no copy
of the input cubes.

Commands are given for PowerShell (Windows) and bash (Linux).

## 1. Install

```powershell
git clone https://github.com/CGIAR-Climate-Data-Hub/cdh-data-pipeline.git
cd cdh-data-pipeline
git checkout spei
uv sync                    # add --extra hf only on the machine that publishes
uv run pytest tests/test_spei.py tests/test_spei_recipe.py -q
```

## 2. The CDS key (AgERA5)

AgERA5 is read with your Copernicus Climate Data Store (CDS) API key, the one
shown on your CDS profile page. `spei_cube.cds_key()` looks, in this order, at:

1. the environment variable `CDSAPI_KEY` (the key itself);
2. the file named by the environment variable `CDSAPI_RC`;
3. the file `.cdsapirc` in your home folder. On Windows that is
   `%USERPROFILE%\.cdsapirc`, e.g. `C:\Users\<you>\.cdsapirc`.

The file is the usual `cdsapi` file; the code reads the line that starts with
`key`:

```text
url: https://cds.climate.copernicus.eu/api
key: <your-key>
```

On Windows, create it so that only you can read it:

```powershell
Set-Content -Path "$env:USERPROFILE\.cdsapirc" -Encoding ascii -Value @(
  "url: https://cds.climate.copernicus.eu/api",
  "key: <your-key>")
icacls "$env:USERPROFILE\.cdsapirc" /inheritance:r /grant:r "$($env:USERNAME):(R,W)"
```

Or, for one session only: `$env:CDSAPI_KEY = "<your-key>"`. Do not put the key
in `.env` if that file is shared or committed. If reads fail with error 401
or 403, check the key and that the AgERA5 licence is accepted on the CDS
website (dataset "Agrometeorological indicators from 1979 to present derived
from reanalysis").

To test it: `uv run python -c "from cdh_data_pipeline import spei_cube as C; print(C.Agera5ET0(headers={'Authorization': 'Bearer ' + C.cds_key()}).dates[[0, -1]])"`
prints the first and last AgERA5 day (and never the key).

## 3. First: reproduce the Dry Corridor AgERA5 pilot

Before the global build, rerun one AgERA5 pilot on the server and check that it
matches the laptop run **exactly**. The reference is
`D:\data\spei_pilot\latam\dry_corridor\agera5` (90-86 W, 12-15 N, 1981-01 to
2026-10, SPEI-3).

1. Copy from that folder on the laptop to the server:
   * `inputs.json` into an empty folder, e.g. `D:\cdh\spei-check\`. It pins the
     CHIRPS revision, the AgERA5 store and its history string, and the months;
     `inspect` keeps an existing `inputs.json`, so the server reads the same
     inputs.
   * the store folder `spei-chirps-v3-agera5-monthly.zarr` (14 MB) into a
     second folder, e.g. `D:\cdh\spei-laptop\`.
2. Run the pilot with the laptop settings:

   ```powershell
   $env:SPEI_PET = "agera5"
   $env:SPEI_OUTPUT = "D:\cdh\spei-check"
   $env:SPEI_BBOX = "-90,12,-86,15"
   $env:SPEI_WINDOWS = "3"
   uv run recipes/spei.py
   ```

   (bash: `SPEI_PET=agera5 SPEI_OUTPUT=/data/cdh/spei-check SPEI_BBOX=-90,12,-86,15 SPEI_WINDOWS=3 uv run recipes/spei.py`)

   It takes about a minute. A warning `AgERA5 history changed since
   inputs.json was written` means ECMWF has reprocessed AgERA5 since the
   laptop run; then differences in `pet` and `spei_03` are expected and the
   check cannot be exact. Report it before going on.
3. Compare every array (prints `True` for each, or stops at the first
   difference):

   ```powershell
   @'
   import numpy as np, zarr
   name = "spei-chirps-v3-agera5-monthly.zarr"
   a = zarr.open_group(rf"D:\cdh\spei-check\{name}", mode="r")
   b = zarr.open_group(rf"D:\cdh\spei-laptop\{name}", mode="r")
   assert sorted(a.array_keys()) == sorted(b.array_keys())
   for k in sorted(a.array_keys()):
       x, y = a[k][...], b[k][...]
       same = np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
       print(k, same)
       assert same, k
   '@ | uv run python -
   ```

   (bash: the same Python between `uv run python - <<'EOF'` and `EOF`.)

If anything differs, stop and report it before the global build (different
library versions are the most likely cause: compare `uv.lock`). Afterwards,
clear the four variables (`Remove-Item Env:SPEI_*`) or open a new shell.

## 4. Settings for the global build

Put them in `.env` (see `.env.example`); `uv run --env-file .env` reads it.

| Variable | Value for the global build | Meaning |
|---|---|---|
| `SPEI_PET` | `agera5` | PET source. Sets the dataset id and the store name (`spei-chirps-v3-agera5-monthly.zarr`). The recipe stops if `PET_SOURCE` is set instead. |
| `SPEI_OUTPUT` | e.g. `D:\cdh\spei-chirps-v3-agera5-monthly` | Folder for the store and its sidecars. A local disk, not a synced folder (OneDrive, Dropbox). Must be empty or absent, so `inspect` pins the inputs of the day. |
| `SPEI_WINDOWS` | `3` (default) | Windows in months, comma-separated. Windows already in the store are always kept. |
| `SPEI_THROUGH` | `2026-10` | Last month to build. Set it, so the build ends at 2026-10 even if CHIRPS or AgERA5 add November meanwhile. |
| `SPEI_WORKERS` | `8` (default) | Parallel chunk reads of CHIRPS (AgERA5 uses 4). |
| `SPEI_BBOX` | unset | Only for test runs. |
| `CDSAPI_KEY` | only if no `.cdsapirc` | See section 2. |

```text
SPEI_PET=agera5
SPEI_OUTPUT=D:\cdh\spei-chirps-v3-agera5-monthly
SPEI_THROUGH=2026-10
```

The PET source is part of the dataset id, the store name and `inputs.json`:
an AgERA5 run never writes into a Hargreaves store, and `inspect` stops if the
`inputs.json` in `SPEI_OUTPUT` was made for the other PET source.

## 5. Download volume, disk space and time

**Download.** Only tiles with CHIRPS land read AgERA5. AgERA5 is stored in
chunks of 2112 days x 1.6 x 3.2 degrees (float32, LZ4); a land chunk is about
3 MB, ocean chunks are not stored. A survey of the chunk sizes over 60 N - 60 S
gives about 8.5 GB per 2112 days, so **about 70-100 GB of AgERA5** for 1981 to
2026 (chunks on tile edges are read by both tiles). CHIRPS is read as well,
as in the Hargreaves pilots. Nothing is saved: daily data are summed to months
in memory.

**Disk.** Measured on the pilot stores (550 months, SPEI-3, Zstandard level 5),
one land cell takes about 3.5 KB with either PET source: monthly precip
~1.0 KB, monthly PET ~1.8 KB, SPEI-3 ~0.6 KB, fitted parameters ~0.1 KB. Ocean
tiles are never written.

| | Size |
|---|---|
| Final store, SPEI-3, about 5 million land cells | **~18-20 GB** |
| Each extra window (SPEI-6, SPEI-12) | ~4 GB |
| Temporary files | almost none. `tiles.json`, `inputs.json` and logs stay under ~100 MB. |
| uv cache and virtual environment | ~1 GB |

Plan for **40 GB free** on the output disk. The true size is known after the
first few land tiles (size of the store folder).

**Time.** 192 tiles of 300 x 300 cells, of which roughly 100-130 hold land.
Almost all the time is reading: per land tile about 0.5-1 GB of AgERA5 plus
CHIRPS. On a link that sustains 20 MB/s from ECMWF, AgERA5 alone is about
1.5 hours; at 5 MB/s about 5 hours. Plan for several hours to most of a day,
and check the first land tiles in the log (each finished tile is logged).

## 6. Run the build so it survives a lost connection

**Linux:** run inside `tmux`:

```bash
tmux new -s spei
cd cdh-data-pipeline
uv run --env-file .env recipes/spei.py 2>&1 | tee -a spei.log
# detach with Ctrl-b d; come back with: tmux attach -t spei
```

**Windows:** tmux is not available. Start the build as a separate process with
its output in a log file; it keeps running when you close the Remote Desktop
window with *Disconnect* (not *Sign out*):

```powershell
cd cdh-data-pipeline
Start-Process -FilePath uv -ArgumentList "run","--env-file",".env","recipes/spei.py" `
  -RedirectStandardOutput spei.log -RedirectStandardError spei.err -WindowStyle Hidden
Get-Content spei.err -Wait -Tail 20     # follow the log (Ctrl-C stops following only)
```

The log lines go to `spei.err` (Python logging writes to stderr). To stop the
build: `Get-Process python | Stop-Process` (only if no other Python runs), or
end it in Task Manager. If the server signs users out or reboots, use Task
Scheduler instead ("Run whether user is logged on or not", start in the repo
folder, same command).

A bare run does, in order: `inspect`, `create_store`, `monthly_inputs`, `spei`,
`verify`, `write_sources`, `write_card`, `write_cdh`. It never runs `update`,
`publish_plan` or `publish`.

### When ECMWF reads fail or slow down

* Each AgERA5 or CHIRPS request is retried automatically by obstore: server
  errors (5xx), connection errors, dropped connections and timeouts, up to 10
  times with exponential backoff (0.1 to 15 s), for at most 3 minutes per
  request. A single request times out after 30 s.
* If a request still fails, the step stops with an error in the log. Nothing
  is lost except the tile in progress.
* Errors 401 and 403 are not retried; they point to the key (section 2). Fix
  it and resume.
* To resume, wait a while (or until ECMWF's service is back) and run **the same
  command again** in the same `SPEI_OUTPUT`.
* If reads are only slow, let it run: there is nothing to tune on our side
  except fewer parallel reads. Reads are not cached, so stopping and resuming
  repeats only the tile in progress.

### Stopping and resuming

Stop at any time (Ctrl-C, reboot, lost connection, failed reads). To resume,
run **the same command again** in the same `SPEI_OUTPUT`:

* `inputs.json` keeps the pinned inputs and months, so the resumed build reads
  the same CHIRPS revision even if CHIRPS was updated in between. AgERA5 on
  ARCO is not versioned: `inputs.json` keeps its history string, and a warning
  is logged if ECMWF has reprocessed it since.
* `tiles.json` lists every finished tile for each step. Finished tiles are
  skipped; the tile that was in progress is redone from the start.

To run one step only: `uv run --env-file .env recipes/spei.py monthly_inputs`.
To start again from nothing, delete the whole `SPEI_OUTPUT` folder.

### At the end

`verify` writes `verify.json` and sets `build_complete` only if every check
passes: all tiles done, values within [-3, 3], no SPEI outside the CHIRPS land
mask, no month without any value. CHIRPS land cells with no valid AgERA5 point
around them have no SPEI; `verify.json` counts them in `land_without_spei`.

## 7. Optional: the Hargreaves check (MOSAIC pilot)

To test the server without ECMWF (for example if section 3 fails on reads),
reproduce the MOSAIC Hargreaves pilot the same way: copy `inputs.json` and
`spei-chirps-v3-hargreaves-monthly.zarr` from
`D:\data\spei_pilot\mosaic\hargreaves`, run with `SPEI_PET=hargreaves`,
`SPEI_BBOX=78.25,22.15,81.25,26.00`, `SPEI_WINDOWS=3,12`, and compare with the
script of section 3 (store name `spei-chirps-v3-hargreaves-monthly.zarr`).

## 8. Later

* **More windows:** set `SPEI_WINDOWS=3,6,12` and run
  `recipes/spei.py create_store spei verify write_sources write_card write_cdh`.
  The monthly inputs already in the store are reused.
* **Monthly update:** `recipes/spei.py update verify write_sources write_card write_cdh`
  re-pins the inputs, adds new months and recomputes the last 6 months with the
  stored distribution parameters (no refit).
* **Refit** (for example after a CHIRPS revision inside 1991-2020): remove the
  `monthly_inputs` and `spei_NN` sections from `tiles.json`, then do a bare run.
* **AgERA5 version fields** (stores built before the version was parsed from
  the ARCO history string): `recipes/spei.py refresh_agera5_version write_sources write_card write_cdh`.
  Metadata only; no tile is read or rewritten.
* **Publish** only after review: `publish_plan` shows what would be sent;
  `publish` sends it. Both need the `hf` extra (`uv run --extra hf ...`) and a
  Hugging Face token; `publish_plan` also prints the file count and total size.
  The card, the CDH record and the store carry the Copernicus attribution.
