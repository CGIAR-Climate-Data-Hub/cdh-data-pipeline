"""Zarr layout of the monthly SPI cube.

Coordinates, encodings, tiles and the daily-to-monthly reader are those of the
SPEI cube (:mod:`cdh_data_pipeline.spei_cube`); only the data arrays differ:
``precip`` and, per window NN, ``spi_NN`` with its gamma parameters, zero
share, calibration size and status per calendar month.
"""

from __future__ import annotations

import numpy as np
import zarr

from cdh_data_pipeline import spi as P
from cdh_data_pipeline.daily_cube import GridSpec
from cdh_data_pipeline.spei_cube import (
    SPEI_FILL,
    SPEI_SCALE,
    TIME_CHUNK,
    _chunks,
    bounds_days,
    create_coords,
    new_array,
)
from cdh_data_pipeline.zarr import TIME_UNITS

#: Per-window arrays on the calendar-month axis: name suffix -> dtype, fill,
#: attributes.
PARAM_ARRAYS = {
    "alpha": ("float32", np.nan, {"long_name": "gamma shape parameter", "units": "1"}),
    "beta": ("float32", np.nan, {"long_name": "gamma scale parameter", "units": "mm"}),
    "pzero": (
        "float32",
        np.nan,
        {
            "long_name": "share of zero window sums, n0 / (n + 1)",
            "units": "1",
        },
    ),
    "ncal": (
        "int8",
        0,
        {"long_name": "number of calibration values (n)", "units": "1"},
    ),
    "status": (
        "int8",
        P.NO_DATA,
        {
            "long_name": "fit status per calendar month",
            "flag_values": np.array(sorted(P.STATUS), "int8").tolist(),
            "flag_meanings": "fitted high_zero_share_low_confidence "
            "too_few_calibration_values too_few_nonzero_values fit_failed",
            "comment": "; ".join(f"{k}: {v}" for k, v in P.STATUS.items())
            + f"; {P.NO_DATA}: no data",
        },
    ),
}


def spi_name(window: int) -> str:
    return f"spi_{window:02d}"


def create_store(
    url_or_store, grid: GridSpec, months, windows, root_attrs: dict, var_attrs: dict
):
    """Create the empty SPI cube; arrays already present are left alone."""
    root = zarr.open_group(url_or_store, mode="a")
    root.attrs.update(root_attrs)
    create_coords(root, grid, months, "calendar month bounds of precip")
    n = len(months)
    cy, cx = _chunks(grid)
    space = (grid.height, grid.width)
    new_array(
        root,
        "precip",
        (n, *space),
        (TIME_CHUNK, cy, cx),
        "float32",
        ("time", "lat", "lon"),
        np.nan,
        {"grid_mapping": "spatial_ref", **var_attrs.get("precip", {})},
    )
    for w in windows:
        name = spi_name(w)
        b = new_array(
            root,
            f"time_bnds_{w:02d}",
            (n, 2),
            (max(n, TIME_CHUNK), 2),
            "int32",
            ("time", "bnds"),
            0,
            {
                "units": TIME_UNITS,
                "calendar": "proleptic_gregorian",
                "long_name": f"bounds of the {w}-month window of {name}",
            },
        )
        b[:] = bounds_days(months, w)
        new_array(
            root,
            name,
            (n, *space),
            (TIME_CHUNK, cy, cx),
            "int16",
            ("time", "lat", "lon"),
            SPEI_FILL,
            {
                "scale_factor": SPEI_SCALE,
                "add_offset": 0.0,
                "_FillValue": SPEI_FILL,
                "units": "1",
                "grid_mapping": "spatial_ref",
                "window_months": w,
                "window_bounds": f"time_bnds_{w:02d}",
                "ancillary_variables": f"{name}_status",
                "valid_min": -300,
                "valid_max": 300,
                **var_attrs.get(name, {}),
            },
        )
        for p, (dtype, fill, attrs) in PARAM_ARRAYS.items():
            new_array(
                root,
                f"{name}_{p}",
                (12, *space),
                (12, cy, cx),
                dtype,
                ("month", "lat", "lon"),
                fill,
                {
                    **attrs,
                    "long_name": f"{attrs['long_name']} of the {w}-month "
                    "precipitation, per calendar month",
                    "grid_mapping": "spatial_ref",
                },
            )
    return root


def params_for_store(params: np.ndarray) -> dict[str, np.ndarray]:
    """``spi.fit_params`` output (12, 4, ...) as the stored arrays."""
    return {
        "alpha": params[:, 0].astype("f4"),
        "beta": params[:, 1].astype("f4"),
        "pzero": params[:, 2].astype("f4"),
        "ncal": np.nan_to_num(params[:, 3], nan=0).astype("int8"),
    }


def params_from_store(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """The stored arrays back as ``spi.fit_params`` output (12, 4, ...), float64."""
    n = arrays["ncal"].astype("f8")
    n[n == 0] = np.nan
    return np.stack(
        [arrays[k].astype("f8") for k in ("alpha", "beta", "pzero")] + [n], axis=1
    )
