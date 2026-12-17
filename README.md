# nimitz-era5

Analysis of atmospheric and plasma conditions using ERA5 reanalysis data, with a focus on the geographic area and time period of the 2004 USS Nimitz UAP encounter.

## Overview

ERA5 is the fifth-generation ECMWF atmospheric reanalysis dataset, providing hourly estimates of atmospheric variables on a global grid from 1940 to the present. This project uses ERA5 data to characterise the environmental conditions (temperature, humidity, wind shear, ionospheric proxies, etc.) that may be relevant to unusual atmospheric plasma phenomena.

## Requirements

- Python 3.9+
- A [Copernicus Climate Data Store (CDS)](https://cds.climate.copernicus.eu/) account and API key

## Installation

```bash
pip install -r requirements.txt
```

Set up your CDS API credentials by creating `~/.cdsapirc`:

```
url: https://cds.climate.copernicus.eu/api
key: <YOUR_API_KEY>
```

## Project Structure

```
nimitz-era5/
├── data/               # Downloaded ERA5 data files (not tracked by git)
├── notebooks/          # Jupyter notebooks for exploratory analysis
├── src/
│   └── nimitz_era5/
│       ├── __init__.py
│       ├── download.py     # ERA5 data download helpers
│       ├── analysis.py     # Atmospheric/plasma condition analysis
│       └── plot.py         # Visualisation utilities
└── tests/
    └── test_analysis.py
```

## Quick Start

```python
from nimitz_era5.download import download_era5
from nimitz_era5.analysis import compute_wind_shear

# Download ERA5 data for the Nimitz encounter area (Nov 2004)
download_era5(
    year=2004,
    month=11,
    day=14,
    area=[36, -122, 28, -114],   # [N, W, S, E] bounding box off Baja California
    output_path="data/nimitz_2004_11_14.nc",
)

# Compute wind shear profile
ds = compute_wind_shear("data/nimitz_2004_11_14.nc")
print(ds)
```

## License

MIT © 2026 Gavin Knight
