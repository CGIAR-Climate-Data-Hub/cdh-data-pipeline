"""HydroRIVERS and HydroLAKES v1.0 -> one global GeoParquet each.

HydroRIVERS is 8.5 million river reaches (lines); HydroLAKES is 1.4 million
lakes and reservoirs of 10 ha or more (polygons). They are separate products,
so each gets its own dataset prefix. The lakes also get a plain table without
shapes, for readers who only need the attributes.

The rivers are read from RiverATLAS, which holds the same reaches and
columns. RiverATLAS is CC BY 4.0, while the HydroRIVERS download is under the
HydroSHEDS licence, which does not allow redistributing it on its own.

Run from the repo root: uv run recipes/hydrosheds.py
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from cdh_data_pipeline import download, run, write_parquet

INPUT = Path("input/hydrosheds")
OUTPUT = "s3://digital-atlas/cdh/data"

# dataset id : (source file geodatabase, rows per row group).
# Lakes get smaller row groups: their polygons are far heavier than river
# lines (the 5,000 largest lakes alone are about 120 MB).
LAYERS = {
    "hydrorivers-v10": (
        # RiverATLAS_Data_v10.gdb.zip, from doi.org/10.6084/m9.figshare.9890531
        "https://ndownloader.figshare.com/files/20087321",
        "RiverATLAS_Data_v10.gdb.zip",
        100_000,
    ),
    "hydrolakes-v10": (
        "https://data.hydrosheds.org/file/hydrolakes/HydroLAKES_polys_v10.gdb.zip",
        "HydroLAKES_polys_v10.gdb.zip",
        20_000,
    ),
}
# The HydroRIVERS columns. RiverATLAS adds about 280 more (climate, land
# cover, population and so on per reach), which are left out here.
RIVER_COLUMNS = [
    "HYRIV_ID",
    "NEXT_DOWN",
    "MAIN_RIV",
    "LENGTH_KM",
    "DIST_DN_KM",
    "DIST_UP_KM",
    "CATCH_SKM",
    "UPLAND_SKM",
    "ENDORHEIC",
    "DIS_AV_CMS",
    "ORD_STRA",
    "ORD_CLAS",
    "ORD_FLOW",
    "HYBAS_L12",
]
# Lake type in words and lake size bands, as in the WorldFish district
# extract these files generalise.
LAKE_TYPES = {1: "Lake", 2: "Reservoir", 3: "Lake control"}
SIZE_CLASSES = ["0.1-1 km2", "1-10 km2", "10-100 km2", ">= 100 km2"]
# Coordinates are rounded to 6 decimal degrees (about 10 cm), the GeoJSON
# convention. Lake outlines come from roughly 30 m imagery and river lines
# from a 500 m grid, so nothing real is lost, and the lakes file shrinks by
# about a third.
PRECISION = 1e-6


def fetch():
    """Download the source geodatabases into INPUT (skips any already present)."""
    for url, filename, _ in LAYERS.values():
        download(url, INPUT / filename)


def load_layer(name):
    _, filename, _ = LAYERS[name]
    # GDAL opens a zipped file geodatabase in place; each holds one layer.
    df = gpd.read_file(
        INPUT / filename,
        columns=RIVER_COLUMNS if name == "hydrorivers-v10" else None,
    )
    # ArcGIS adds these on export; they are not HydroSHEDS attributes.
    df = df.drop(columns=["Shape_Length", "Shape_Area"], errors="ignore")
    df.columns = df.columns.str.lower()
    if "hybas_l12" in df:
        # A HydroBASINS id, stored upstream as a float.
        df["hybas_l12"] = df["hybas_l12"].astype("int64")
    # Round each coordinate on its own. set_precision's default mode also
    # keeps shapes valid, but took over 20 minutes on the largest lakes.
    df["geometry"] = df.geometry.set_precision(PRECISION, mode="pointwise")
    # Some HydroLAKES polygons self-intersect, a few more after rounding.
    invalid = ~df.is_valid
    # "structure" without collapsed parts returns polygons only; the default
    # method left stray lines beside 119 lakes.
    df.loc[invalid, "geometry"] = df.geometry[invalid].make_valid(
        method="structure", keep_collapsed=False
    )
    return df


def build_parquet():
    for name, (_, _, rows) in LAYERS.items():
        df = load_layer(name)
        if name == "hydrolakes-v10":
            geometry = df.columns.get_loc("geometry")
            df.insert(geometry, "lake_type_name", df["lake_type"].map(LAKE_TYPES))
            size_class = pd.cut(
                df["lake_area"],
                [0, 1, 10, 100, np.inf],
                right=False,
                labels=SIZE_CLASSES,
            )
            df.insert(geometry + 1, "size_class", size_class.astype(str))
        # Level 19 is slow to write but reads as fast as the default 9, and
        # made the lakes file about a fifth smaller in tests.
        write_parquet(
            df,
            f"{OUTPUT}/{name}/{name}.parquet",
            row_group_size=rows,
            compression_level=19,
        )
        if name == "hydrolakes-v10":
            write_parquet(
                pd.DataFrame(df.drop(columns="geometry")),
                f"{OUTPUT}/{name}/{name}-table.parquet",
                sort="hylak_id",
                compression_level=19,
            )


if __name__ == "__main__":
    run(fetch, build_parquet)
