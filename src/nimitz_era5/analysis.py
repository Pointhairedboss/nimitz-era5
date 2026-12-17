"""Atmospheric and plasma-condition analysis utilities."""

from __future__ import annotations

import numpy as np
import xarray as xr


def compute_wind_shear(path: str) -> xr.Dataset:
    """Compute vertical wind shear from an ERA5 NetCDF file.

    Wind shear is calculated as the magnitude of the vector difference between
    the wind at each pressure level and the level immediately above it, divided
    by the difference in geopotential height.

    Parameters
    ----------
    path:
        Path to an ERA5 NetCDF file containing ``u``, ``v``, and ``z``
        (geopotential) variables on pressure levels.

    Returns
    -------
    xr.Dataset
        Dataset containing:

        - ``wind_speed`` – horizontal wind speed (m s⁻¹) at each level.
        - ``wind_shear`` – bulk vertical wind shear (s⁻¹) between adjacent
          pressure levels.
    """
    ds = xr.open_dataset(path)

    # ERA5 variable names differ slightly between datasets; try common aliases
    u = ds.get("u") if "u" in ds else ds.get("u_component_of_wind")
    v = ds.get("v") if "v" in ds else ds.get("v_component_of_wind")
    z = ds.get("z") if "z" in ds else ds.get("geopotential")

    if u is None or v is None:
        raise KeyError("Dataset must contain 'u' and 'v' wind components.")

    wind_speed = np.sqrt(u**2 + v**2)
    wind_speed.name = "wind_speed"
    wind_speed.attrs.update({"units": "m s-1", "long_name": "Horizontal wind speed"})

    result = xr.Dataset({"wind_speed": wind_speed})

    if z is not None:
        # Geopotential height in metres
        g = 9.80665  # m s-2
        height = z / g
        height.name = "height"

        du = u.diff("pressure_level")
        dv = v.diff("pressure_level")
        dz = height.diff("pressure_level")

        shear = np.sqrt(du**2 + dv**2) / np.abs(dz)
        shear.name = "wind_shear"
        shear.attrs.update({"units": "s-1", "long_name": "Vertical wind shear"})
        result["wind_shear"] = shear

    return result


def compute_brunt_vaisala(path: str) -> xr.DataArray:
    """Compute the Brunt–Väisälä (buoyancy) frequency from an ERA5 file.

    A large Brunt–Väisälä frequency indicates a strongly stably stratified
    layer that can support atmospheric internal waves and ducting.

    Parameters
    ----------
    path:
        Path to an ERA5 NetCDF file containing ``t`` (temperature) and
        ``z`` (geopotential) variables on pressure levels.

    Returns
    -------
    xr.DataArray
        Brunt–Väisälä frequency squared (N² in s⁻²).
    """
    ds = xr.open_dataset(path)

    t = ds.get("t") if "t" in ds else ds.get("temperature")
    z = ds.get("z") if "z" in ds else ds.get("geopotential")

    if t is None or z is None:
        raise KeyError("Dataset must contain temperature ('t') and geopotential ('z').")

    g = 9.80665       # m s-2
    cp = 1004.0       # J kg-1 K-1  (dry air)
    gamma_d = g / cp  # dry adiabatic lapse rate ≈ 9.8 K km-1

    height = z / g    # metres
    dT_dz = t.diff("pressure_level") / height.diff("pressure_level")

    # N² = (g / T) * (dT/dz + Γ_d)
    t_mid = 0.5 * (t.isel(pressure_level=slice(None, -1)).values
                   + t.isel(pressure_level=slice(1, None)).values)
    t_mid_da = xr.DataArray(
        t_mid,
        coords={k: v for k, v in dT_dz.coords.items()},
        dims=dT_dz.dims,
    )

    n_sq = (g / t_mid_da) * (dT_dz + gamma_d)
    n_sq.name = "N_squared"
    n_sq.attrs.update(
        {"units": "s-2", "long_name": "Brunt-Vaisala frequency squared"}
    )
    return n_sq


def find_temperature_inversions(path: str, threshold_K: float = 2.0) -> xr.Dataset:
    """Identify temperature inversion layers in an ERA5 profile.

    An inversion occurs where temperature *increases* with altitude (i.e. the
    lapse rate is negative). Inversions create ducting conditions that can trap
    electromagnetic signals and produce unusual radar returns.

    Parameters
    ----------
    path:
        Path to an ERA5 NetCDF file containing temperature on pressure levels.
    threshold_K:
        Minimum temperature increase (K) across a level pair to be flagged as
        an inversion. Default is 2 K.

    Returns
    -------
    xr.Dataset
        Dataset with boolean ``inversion`` variable (True where an inversion
        layer is detected).
    """
    ds = xr.open_dataset(path)
    t = ds.get("t") if "t" in ds else ds.get("temperature")
    if t is None:
        raise KeyError("Dataset must contain temperature variable ('t' or 'temperature').")

    # Pressure decreases with altitude; a positive dT/d(pressure) means
    # temperature increases upward → inversion.
    dt_dp = t.diff("pressure_level")
    inversion = dt_dp > threshold_K

    inversion.name = "inversion"
    inversion.attrs.update(
        {
            "long_name": "Temperature inversion layer flag",
            "description": (
                f"True where temperature increases by >{threshold_K} K "
                "across adjacent pressure levels (inversion detected)."
            ),
        }
    )
    return xr.Dataset({"inversion": inversion})
