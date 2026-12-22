"""CGIAR Climate Security climate and displacement data -> Parquet, CSV and COGs.

Two Dataverse datasets made to be used together:

- Cross-border displacement (doi:10.7910/DVN/XO8AOS): UNHCR displacement totals
  2012-2022 per origin and asylum country, one Excel sheet -> Parquet and CSV.
- Global climate hazard indices (doi:10.7910/DVN/9EZFYV): heat, drought, flood
  and compound hazard indices on a 0.7 degree global grid, baseline and
  near-term future -> one COG per hazard and period.

Each is its own catalog record, so each gets its own prefix. Cleaning only: no
counts or index values changed. Column names become snake_case and stray spaces
are trimmed from country names ("Unknown "); the rasters keep their grid and
nodata.

Only the 8 hazard files of version 1 are converted. Version 2 (2026-12-10) added
a 1995-2014 baseline and SSP1-2.6 files, not yet described by the producer.

Run from the repo root: uv run recipes/climate_displacement.py
"""

import pyogrio

from cdh_data_pipeline import download_dataverse, log, run, write_cog, write_parquet
from cdh_data_pipeline.storage import put_bytes

# INPUT is the local cache of the Dataverse files. Gitignored under input/.
INPUT = "input/climate-displacement"
DISPLACEMENT_OUTPUT = "s3://digital-atlas/cdh/data/cross-border-displacement"
HAZARD_OUTPUT = "s3://digital-atlas/cdh/data/climate-hazard-indices-displacement"

DISPLACEMENT_DOI = "doi:10.7910/DVN/XO8AOS"
DISPLACEMENT_FILE = "Total_from 2012_to_2022_UNHCR.xlsx"

HAZARD_DOI = "doi:10.7910/DVN/9EZFYV"
# (variable, period) -> source file. Upstream calls the compound index "composite".
HAZARD_FILES = {
    ("heat_index", "1981_2010"): "heat_hist_nrm.tif",
    ("heat_index", "2020_2040"): "heat_ssp_nrm.tif",
    ("drought_index", "1981_2010"): "drought_hist_nrm.tif",
    ("drought_index", "2020_2040"): "drought_ssp_nrm.tif",
    ("flood_index", "1981_2010"): "flood_hist_nrm.tif",
    ("flood_index", "2020_2040"): "flood_ssp_nrm.tif",
    ("compound_index", "1981_2010"): "composite_hist_index.tif",
    ("compound_index", "2020_2040"): "composite_ssp_index.tif",
}


def fetch():
    """Download the source files into INPUT (skips any already present)."""
    download_dataverse(DISPLACEMENT_DOI, [DISPLACEMENT_FILE], INPUT, version="1.0")
    download_dataverse(HAZARD_DOI, list(HAZARD_FILES.values()), INPUT, version="2.0")


def build_table():
    # GDAL's XLSX driver, already installed with pyogrio, so no Excel library is needed.
    df = pyogrio.read_dataframe(f"{INPUT}/{DISPLACEMENT_FILE}")
    df.columns = df.columns.str.lower().str.replace(r"[\s-]+", "_", regex=True)
    df["origin"] = df["origin"].str.strip()
    df["asylum"] = df["asylum"].str.strip()
    df = df.sort_values(["origin", "asylum"])
    name = "cross-border-displacement-2012-2022"
    write_parquet(df, f"{DISPLACEMENT_OUTPUT}/{name}.parquet", sort=False)
    url = f"{DISPLACEMENT_OUTPUT}/{name}.csv"
    put_bytes(url, df.to_csv(index=False).encode())
    log.info("wrote %s", url)


def build_cogs():
    for (variable, period), source in HAZARD_FILES.items():
        hazard = variable.removesuffix("_index")
        write_cog(
            f"{HAZARD_OUTPUT}/cog/climate-hazard-indices-displacement-{variable}-{period}.tif",
            [f"{INPUT}/{source}"],
            [variable],
            "1",
            long_names=[
                f"{hazard.capitalize()} hazard index, {period.replace('_', '-')}"
            ],
        )


if __name__ == "__main__":
    run(fetch, build_table, build_cogs)
