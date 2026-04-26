"""Visualisation utilities for ERA5 analysis outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def plot_wind_speed_profile(
    wind_speed: xr.DataArray,
    lat: float,
    lon: float,
    time_index: int = 0,
    ax: plt.Axes | None = None,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Plot a vertical wind-speed profile at a single grid point.

    Parameters
    ----------
    wind_speed:
        ``wind_speed`` DataArray from :func:`~nimitz_era5.analysis.compute_wind_shear`.
    lat, lon:
        Grid point coordinates (nearest neighbour selection).
    time_index:
        Index along the time dimension to plot.
    ax:
        Existing axes to draw on. A new figure is created if *None*.
    output_path:
        If provided, save the figure to this path.

    Returns
    -------
    plt.Axes
        The axes containing the plot.
    """
    profile = wind_speed.sel(
        latitude=lat, longitude=lon, method="nearest"
    ).isel(time=time_index)

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 7))

    pressure = profile.pressure_level.values
    speed = profile.values

    ax.plot(speed, pressure, "b-o", markersize=3)
    ax.invert_yaxis()
    ax.set_xlabel("Wind speed (m s⁻¹)")
    ax.set_ylabel("Pressure (hPa)")
    ax.set_title(f"Wind speed profile\n({lat}°N, {lon}°E)")
    ax.grid(True, alpha=0.3)

    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    return ax


def plot_inversion_map(
    inversion: xr.DataArray,
    pressure_level_hPa: float,
    time_index: int = 0,
    output_path: str | Path | None = None,
) -> plt.Axes:
    """Plot a map of inversion-layer occurrence at a single pressure level.

    Parameters
    ----------
    inversion:
        ``inversion`` DataArray from
        :func:`~nimitz_era5.analysis.find_temperature_inversions`.
    pressure_level_hPa:
        Pressure level (hPa) to map.
    time_index:
        Index along the time dimension.
    output_path:
        If provided, save the figure to this path.

    Returns
    -------
    plt.Axes
        The axes containing the map.
    """
    layer = (
        inversion.sel(pressure_level=pressure_level_hPa, method="nearest")
        .isel(time=time_index)
        .astype(float)
    )

    lons = layer.longitude.values
    lats = layer.latitude.values
    data = layer.values

    fig, ax = plt.subplots(figsize=(8, 5))
    mesh = ax.pcolormesh(lons, lats, data, cmap="RdYlGn_r", vmin=0, vmax=1)
    fig.colorbar(mesh, ax=ax, label="Inversion detected (1=yes)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(f"Temperature inversion at {pressure_level_hPa} hPa")

    if output_path is not None:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")

    return ax
