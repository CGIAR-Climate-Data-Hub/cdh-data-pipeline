"""FAO GAUL 2025 -> one GeoParquet per admin level.

Global Administrative Unit Layers (GAUL) 2025, FAO, CC BY 4.0.
https://data.apps.fao.org/catalog/dataset/global-administrative-unit-layers-gaul-2025

FAO ships levels 1 and 2 only. adm0 is level 1 dissolved on gaul0_code, so
disputed areas (iso3_code starting with "x") stay separate rows exactly as FAO
codes them; nothing is merged on map_code. Waterbody polygons (codes >= 900000,
not administrative units) are dropped from every level, so adm0 is land only
and the three levels nest exactly. The FAO zips keep them if ever needed.

Run from the repo root: uv run recipes/gaul.py
"""

from pathlib import Path

import geopandas as gpd

from cdh_data_pipeline import download, run, write_parquet

INPUT = Path("input/gaul-2025")
OUTPUT = "s3://digital-atlas/cdh/data/gaul-2025"

BASE = "https://storage.googleapis.com/fao-maps-catalog-data/boundaries/"
# level : (source zip, rows per row group)
LEVELS = {"adm1": ("GAUL_2025_L1.zip", 250), "adm2": ("GAUL_2025_L2.zip", 2000)}
ADM0_COLS = ["iso3_code", "map_code", "gaul0_code", "gaul0_name", "continent"]
NOT_AVAILABLE = "Administrative Unit Not Available"
# Upstream attribute typos: (column, value) -> (column, corrected value).
FIXES = [
    ("iso3_code", "IRL", "continent", "Europe"),  # one adm2 row says "6"
    ("iso3_code", "ATA", "continent", "Antarctica"),  # "--"
    ("iso3_code", "GRL", "continent", "America"),  # "--"
    # Ashmore and Cartier Islands carries Australia's gaul0_code; keep the
    # name on its (only) level-1 unit, whose disp_en already says so.
    ("gaul0_code", 342, "gaul0_name", "Australia"),
    ("gaul1_code", 3979, "gaul1_name", "Ashmore and Cartier Islands"),
    # Canberra's level-1 unit is labelled Northern Territory.
    ("gaul1_code", 3980, "gaul1_name", "Australian Capital Territory"),
]


def fetch():
    for zip_name, _ in LEVELS.values():
        download(BASE + zip_name, INPUT / zip_name)


def load(level):
    zip_name, _ = LEVELS[level]
    df = gpd.read_file(INPUT / zip_name)  # GDAL reads the .shp inside the zip
    df.columns = df.columns.str.lower()
    df = df.drop(columns="fid")
    lvl = int(level[-1])
    # Drop waterbodies (codes >= 900000) and 16 Australian census placeholders
    # ("No usual address") that have no shape.
    df = df[df.geometry.notna() & (df[f"gaul{lvl}_code"] < 900000)]
    for col, value, target, fixed in FIXES:
        df.loc[df[col] == value, target] = fixed
    # Display label, lowest level first, as FAO builds it.
    names = df[[f"gaul{i}_name" for i in range(lvl, -1, -1)]]
    df["disp_en"] = names.apply(
        lambda r: ", ".join(n for n in r if n != NOT_AVAILABLE), axis=1
    )
    return repair(df)


def repair(df):
    """Fix invalid polygons; "structure" keeps the output polygonal."""
    bad = ~df.is_valid
    df.loc[bad, "geometry"] = df.geometry[bad].make_valid(
        method="structure", keep_collapsed=False
    )
    return df


def write(df, name, rows):
    # zstd 19 finds the vertex runs neighbours share along borders: ~20%
    # smaller than level 9, same read speed, 15x slower one-off write.
    write_parquet(
        df,
        f"{OUTPUT}/{name}.parquet",
        sort="iso3_code",
        row_group_size=rows,
        compression_level=19,
    )


def build_parquet():
    adm1 = load("adm1")
    adm0 = repair(adm1.dissolve(by=ADM0_COLS, as_index=False, method="coverage"))
    write(adm0[[*ADM0_COLS, "geometry"]], "adm0", 50)
    write(adm1, "adm1", LEVELS["adm1"][1])
    del adm0, adm1
    write(load("adm2"), "adm2", LEVELS["adm2"][1])


if __name__ == "__main__":
    run(fetch, build_parquet)
