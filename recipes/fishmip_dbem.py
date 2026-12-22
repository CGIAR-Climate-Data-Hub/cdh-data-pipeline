"""FishMIP DBEM total consumer biomass (ISIMIP2b) -> Zarr store.

DBEM is the only FishMIP model with a single variable and annual steps, so all
of its ISIMIP2b output fits in one cube: 12 files, about 440 MB.

Run from the repo root: uv run recipes/fishmip_dbem.py
"""

import numpy as np
import rioxarray
import xarray as xr
from zarr.codecs import TransposeCodec

from cdh_data_pipeline import blosc_zstd, download, run, write_zarr

SOURCE = "https://files.isimip.org/ISIMIP2b/OutputData/marine-fishery_global/DBEM"
# INPUT is the local NetCDF cache. Gitignored under input/.
INPUT = "input/fishmip_dbem"
OUTPUT = "s3://digital-atlas/cdh/data/fishmip-dbem-isimip2b"
SRC = (
    "dbem_{climate_model}_nobc_{scenario}_wo-diaz_{fishing}_oa_tcb_global_annual_"
    "{first_year}_{last_year}.nc4"
)

CLIMATE_MODELS = ["gfdl-esm2m", "ipsl-cm5a-lr"]
FISHING = ["fishing", "no-fishing"]
# scenario: (source folder, first year, last year)
SCENARIOS = {
    "historical": ("historical", 1951, 2005),
    "rcp26": ("future", 2006, 2099),
    "rcp85": ("future", 2006, 2099),
}
YEARS = np.arange(1951, 2100)


def src(climate_model, fishing, scenario):
    """Return (source folder, file name) for one run."""
    folder, first_year, last_year = SCENARIOS[scenario]
    name = SRC.format(
        climate_model=climate_model,
        scenario=scenario,
        fishing=fishing,
        first_year=first_year,
        last_year=last_year,
    )
    return f"{climate_model}/{folder}", name


def fetch():
    """Download the source NetCDFs into INPUT (skips any already present)."""
    for climate_model in CLIMATE_MODELS:
        for fishing in FISHING:
            for scenario in SCENARIOS:
                folder, name = src(climate_model, fishing, scenario)
                download(f"{SOURCE}/{folder}/{name}", f"{INPUT}/{name}")


def load_run(climate_model, fishing, scenario):
    """Read one run as (year, y, x), padded with NaN to the full year range."""
    _, first_year, last_year = SCENARIOS[scenario]
    _, name = src(climate_model, fishing, scenario)
    # open_raster would decode the 360-day "years since 1661" time axis, which
    # needs cftime. The years are in the file name, so skip decoding instead.
    da = rioxarray.open_rasterio(f"{INPUT}/{name}", masked=True, decode_times=False)
    assert isinstance(da, xr.DataArray)
    da = da.astype("float32").rename(time="year")
    da.attrs.clear()
    years = np.arange(first_year, last_year + 1)
    if da.sizes["year"] != len(years):
        raise ValueError(f"{name}: {da.sizes['year']} layers for {len(years)} years")
    return da.assign_coords(year=years).reindex(year=YEARS)


def build_zarr():
    # join="override": every file shares one grid, skip coordinate alignment.
    da = xr.concat(
        [
            xr.concat(
                [
                    xr.concat(
                        [load_run(m, f, s) for s in SCENARIOS],
                        dim="scenario",
                        join="override",
                    )
                    for f in FISHING
                ],
                dim="fishing",
                join="override",
            )
            for m in CLIMATE_MODELS
        ],
        dim="climate_model",
        join="override",
    )
    da = da.assign_coords(
        climate_model=CLIMATE_MODELS, fishing=FISHING, scenario=list(SCENARIOS)
    )
    # Land and ocean cells with no modelled species are both 0 in the source,
    # so land cannot be masked from these files alone.
    da.attrs.update(long_name="Total consumer biomass density", units="g C m-2")
    ds = xr.Dataset({"tcb": da}).rio.write_crs("EPSG:4326")
    ds.attrs.update(
        title="FishMIP DBEM total consumer biomass, ISIMIP2b",
        source=(
            "Dynamic Bioclimate Envelope Model (DBEM), University of British "
            "Columbia; ISIMIP2b fisheries and marine ecosystems sector"
        ),
        references="https://doi.org/10.48364/ISIMIP.780328",
    )
    # Expected read shape is every year of one run over a bbox. 90x90 cells is
    # 45 degrees. Each shard holds one full run. historical ends in 2005 and
    # the rcp runs start in 2006; the padding compresses to almost nothing.
    # Moving year last inside each chunk puts a cell's smooth year-to-year
    # values side by side, which saved about 10% in testing.
    n_years, n_y, n_x = ds.sizes["year"], ds.sizes["y"], ds.sizes["x"]
    enc = {
        "tcb": {
            "chunks": (1, 1, 1, n_years, 90, 90),
            "shards": (1, 1, 1, n_years, n_y, n_x),
            "filters": (TransposeCodec(order=(0, 1, 2, 4, 5, 3)),),
            "compressors": (blosc_zstd(shuffle=True),),
        }
    }
    write_zarr(ds, f"{OUTPUT}/fishmip-dbem-isimip2b.zarr", enc)


if __name__ == "__main__":
    run(fetch, build_zarr)
