"""Download ERA5 reanalysis data via the Copernicus CDS API."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Default bounding box centred on the 2004 Nimitz encounter area
# (off the coast of Baja California, eastern Pacific)
NIMITZ_AREA = [36, -122, 28, -114]  # [N, W, S, E]

# Pressure levels (hPa) of interest for plasma / wave-duct analysis
DEFAULT_PRESSURE_LEVELS = [
    "1", "2", "3", "5", "7", "10", "20", "30", "50",
    "70", "100", "125", "150", "175", "200", "225", "250",
    "300", "350", "400", "450", "500", "550", "600", "650",
    "700", "750", "775", "800", "825", "850", "875", "900",
    "925", "950", "975", "1000",
]

# ERA5 variables relevant to atmospheric plasma / unusual propagation conditions
DEFAULT_VARIABLES = [
    "u_component_of_wind",
    "v_component_of_wind",
    "temperature",
    "specific_humidity",
    "geopotential",
    "relative_humidity",
]


def download_era5(
    year: int,
    month: int,
    day: int,
    output_path: str | Path,
    area: list[float] | None = None,
    hours: list[str] | None = None,
    variables: list[str] | None = None,
    pressure_levels: list[str] | None = None,
) -> Path:
    """Download ERA5 pressure-level data for a given date and region.

    Parameters
    ----------
    year, month, day:
        Date of interest.
    output_path:
        Where to write the resulting NetCDF file.
    area:
        Bounding box ``[N, W, S, E]`` in degrees. Defaults to the
        Nimitz encounter area.
    hours:
        List of UTC hours to request (e.g. ``["18:00", "19:00"]``).
        Defaults to all 24 hours.
    variables:
        ERA5 variable names to request. Defaults to :data:`DEFAULT_VARIABLES`.
    pressure_levels:
        Pressure levels (hPa) to request. Defaults to
        :data:`DEFAULT_PRESSURE_LEVELS`.

    Returns
    -------
    Path
        Path to the downloaded NetCDF file.
    """
    try:
        import cdsapi
    except ImportError as exc:
        raise ImportError(
            "cdsapi is required for downloading ERA5 data. "
            "Install it with: pip install cdsapi"
        ) from exc

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    area = area if area is not None else NIMITZ_AREA
    variables = variables if variables is not None else DEFAULT_VARIABLES
    pressure_levels = pressure_levels if pressure_levels is not None else DEFAULT_PRESSURE_LEVELS
    hours = hours if hours is not None else [f"{h:02d}:00" for h in range(24)]

    client = cdsapi.Client()
    logger.info(
        "Requesting ERA5 data for %04d-%02d-%02d, area=%s", year, month, day, area
    )
    client.retrieve(
        "reanalysis-era5-pressure-levels",
        {
            "product_type": "reanalysis",
            "format": "netcdf",
            "variable": variables,
            "pressure_level": pressure_levels,
            "year": str(year),
            "month": f"{month:02d}",
            "day": f"{day:02d}",
            "time": hours,
            "area": area,
        },
        str(output_path),
    )
    logger.info("Downloaded to %s", output_path)
    return output_path
