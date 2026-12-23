"""Weather station locations (GHCN-Daily + WMO OSCAR/Surface) -> one GeoParquet.

GHCN-Daily station list, NOAA, CC0-1.0.
https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt
OSCAR/Surface station registry, WMO and MeteoSwiss, CC BY-SA 4.0.
https://oscar.wmo.int/surface (terms: General Terms and Conditions, in the FAQ)

The share-alike term covers the merged file, so the output is CC BY-SA 4.0.

Locations only, no observations. OSCAR keeps fixed land and lake stations of
any status. Rows that repeat a coordinate are dropped, GHCN-Daily kept first.
Both lists change daily, so a rebuild is a new snapshot.

Run from the repo root: uv run recipes/weather_stations.py
"""

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

from cdh_data_pipeline import download, run, write_parquet

INPUT = Path("input/weather-stations")
OUTPUT = "s3://digital-atlas/cdh/data/weather-stations/stations.parquet"

GHCN = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt"
OSCAR = "https://oscar.wmo.int/surface/rest/api/search/station?page={}"
COLS = ["station", "name", "lat", "lon", "elevation", "status", "source"]


def oscar_pages():
    """Download every page of the OSCAR station search (50,000 rows each)."""
    page, pages = 1, 1
    while page <= pages:
        data = json.loads(
            download(OSCAR.format(page), INPUT / f"oscar-{page}.json").read_bytes()
        )
        pages = data["pageCount"]
        yield from data["stationSearchResults"]
        page += 1


def fetch():
    download(GHCN, INPUT / "ghcnd-stations.txt")
    for _ in oscar_pages():
        pass


def build_parquet():
    ghcn = pd.read_fwf(
        INPUT / "ghcnd-stations.txt",
        colspecs=[(0, 11), (12, 20), (21, 30), (31, 37), (41, 71)],
        names=["station", "lat", "lon", "elevation", "name"],
    ).assign(source="ghcn-daily")
    ghcn["elevation"] = ghcn.elevation.where(ghcn.elevation > -999)  # -999.9 = missing

    oscar = pd.DataFrame(oscar_pages()).rename(
        columns={
            "wigosId": "station",
            "latitude": "lat",
            "longitude": "lon",
            "declaredStatus": "status",
        }
    )
    # Drops ships, buoys, floats and aircraft.
    oscar = oscar[oscar.stationTypeName.str.startswith(("Land (fixed)", "Lake"))]
    oscar = oscar.assign(source="oscar-surface")

    df = pd.concat([ghcn, oscar])[COLS].dropna(subset=["lat", "lon"])
    df = df.drop_duplicates(["lat", "lon"])
    # Small file (8 MB), read whole; Hilbert-sorted so a bbox filter still skips.
    write_parquet(
        gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=4326),
        OUTPUT,
    )


if __name__ == "__main__":
    run(fetch, build_parquet)
