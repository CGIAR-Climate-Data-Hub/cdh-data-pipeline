"""Weather station locations (GHCN-Daily + WMO OSCAR/Surface) -> one GeoParquet.

GHCN-Daily station list, NOAA, CC0-1.0.
https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt
OSCAR/Surface station registry, WMO and MeteoSwiss, CC BY-SA 4.0.
https://oscar.wmo.int/surface (terms: General Terms and Conditions, in the FAQ)

The share-alike term covers the merged file, so the output is CC BY-SA 4.0.

Locations only, no observations. OSCAR keeps fixed land and lake stations of
any status. Rows that repeat a coordinate are dropped, GHCN-Daily kept first.
first_year and last_year are the years with data for GHCN-Daily, and the years
established and closed for OSCAR (last_year empty while a station is open).
Both lists change daily, so a rebuild is a new snapshot.

Run from the repo root: uv run recipes/weather_station_locations.py
"""

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

from cdh_data_pipeline import download, run, write_parquet

INPUT = Path("input/weather-station-locations")
OUTPUT = "s3://digital-atlas/cdh/data/weather-station-locations/weather-station-locations.parquet"

GHCN = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
OSCAR = "https://oscar.wmo.int/surface/rest/api/search/station?page={}"
COLS = [
    "station",
    "name",
    "lat",
    "lon",
    "elevation",
    "first_year",
    "last_year",
    "status",
    "source",
]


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
    for name in ("ghcnd-stations.txt", "ghcnd-inventory.txt"):
        download(GHCN + name, INPUT / name)
    for _ in oscar_pages():
        pass


def build_parquet():
    ghcn = pd.read_fwf(
        INPUT / "ghcnd-stations.txt",
        colspecs=[(0, 11), (12, 20), (21, 30), (31, 37), (41, 71)],
        names=["station", "lat", "lon", "elevation", "name"],
    ).assign(source="ghcn-daily")
    ghcn["elevation"] = ghcn.elevation.where(ghcn.elevation > -999)  # -999.9 = missing
    # The inventory has one row per station and variable, with its first and last year.
    years = pd.read_fwf(
        INPUT / "ghcnd-inventory.txt",
        colspecs=[(0, 11), (36, 40), (41, 45)],
        names=["station", "first_year", "last_year"],
    )
    years = years.groupby("station").agg(
        first_year=("first_year", "min"), last_year=("last_year", "max")
    )
    ghcn = ghcn.join(years, on="station")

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
    for col, date in (("first_year", "dateEstablished"), ("last_year", "dateClosed")):
        year = pd.to_datetime(oscar[date], errors="coerce", utc=True).dt.year
        # OSCAR has typos such as year 1007 and 2041.
        oscar[col] = year.where(year.between(1700, pd.Timestamp.now().year))

    df = pd.concat([ghcn, oscar])[COLS].dropna(subset=["lat", "lon"])
    df = df.drop_duplicates(["lat", "lon"])
    df[["first_year", "last_year"]] = df[["first_year", "last_year"]].astype("Int16")
    # Small file (5 MB), read whole. No bbox column: for points it only repeats
    # lat and lon, which filter just as well.
    write_parquet(
        gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=4326),
        OUTPUT,
        write_covering_bbox=False,
    )


if __name__ == "__main__":
    run(fetch, build_parquet)
