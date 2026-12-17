"""Tests for nimitz_era5.analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

# ---------------------------------------------------------------------------
# Helpers to build synthetic ERA5-like datasets
# ---------------------------------------------------------------------------

PRESSURE_LEVELS = [200, 300, 500, 700, 850, 925, 1000]


def _make_ds(
    lats: list[float] | None = None,
    lons: list[float] | None = None,
    pressure_levels: list[float] | None = None,
    n_times: int = 1,
    u_values: float | np.ndarray = 10.0,
    v_values: float | np.ndarray = 0.0,
    t_offset: float = 0.0,
) -> xr.Dataset:
    """Return a minimal synthetic ERA5 dataset suitable for unit tests."""
    lats = lats or [30.0, 32.0, 34.0]
    lons = lons or [-120.0, -118.0, -116.0]
    pressure_levels = pressure_levels or PRESSURE_LEVELS

    shape = (n_times, len(pressure_levels), len(lats), len(lons))
    coords = {
        "time": pd.date_range("2004-11-14", periods=n_times, freq="h"),
        "pressure_level": pressure_levels,
        "latitude": lats,
        "longitude": lons,
    }
    dims = ("time", "pressure_level", "latitude", "longitude")

    u = xr.DataArray(np.full(shape, u_values, dtype=float), coords=coords, dims=dims, name="u")
    v = xr.DataArray(np.full(shape, v_values, dtype=float), coords=coords, dims=dims, name="v")

    # Temperature decreasing with pressure (increasing with height)
    # Add small t_offset to allow inversion testing
    t_base = 300 - 0.05 * np.array(pressure_levels)  # very simple profile
    t_data = t_base[np.newaxis, :, np.newaxis, np.newaxis] * np.ones(shape)
    t_data += t_offset
    t = xr.DataArray(t_data, coords=coords, dims=dims, name="t")

    # Geopotential: roughly proportional to 1/pressure
    z_base = 50000 / np.array(pressure_levels) * 100  # crude proxy
    z_data = z_base[np.newaxis, :, np.newaxis, np.newaxis] * np.ones(shape)
    z = xr.DataArray(z_data, coords=coords, dims=dims, name="z")

    return xr.Dataset({"u": u, "v": v, "t": t, "z": z})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestComputeWindShear:
    def test_wind_speed_magnitude(self, tmp_path):
        from nimitz_era5.analysis import compute_wind_shear

        ds = _make_ds(u_values=3.0, v_values=4.0)
        nc = tmp_path / "era5.nc"
        ds.to_netcdf(nc)

        result = compute_wind_shear(str(nc))
        assert "wind_speed" in result

        expected_speed = 5.0  # sqrt(3^2 + 4^2)
        np.testing.assert_allclose(
            result["wind_speed"].values, expected_speed, rtol=1e-5
        )

    def test_wind_shear_present_when_geopotential_available(self, tmp_path):
        from nimitz_era5.analysis import compute_wind_shear

        ds = _make_ds()
        nc = tmp_path / "era5.nc"
        ds.to_netcdf(nc)

        result = compute_wind_shear(str(nc))
        assert "wind_shear" in result

    def test_missing_wind_components_raises(self, tmp_path):
        from nimitz_era5.analysis import compute_wind_shear

        ds = _make_ds().drop_vars(["u", "v"])
        nc = tmp_path / "era5.nc"
        ds.to_netcdf(nc)

        with pytest.raises(KeyError):
            compute_wind_shear(str(nc))


class TestComputeBruntVaisala:
    def test_returns_dataarray(self, tmp_path):
        from nimitz_era5.analysis import compute_brunt_vaisala

        ds = _make_ds()
        nc = tmp_path / "era5.nc"
        ds.to_netcdf(nc)

        result = compute_brunt_vaisala(str(nc))
        assert isinstance(result, xr.DataArray)
        assert result.name == "N_squared"

    def test_missing_temperature_raises(self, tmp_path):
        from nimitz_era5.analysis import compute_brunt_vaisala

        ds = _make_ds().drop_vars(["t"])
        nc = tmp_path / "era5.nc"
        ds.to_netcdf(nc)

        with pytest.raises(KeyError):
            compute_brunt_vaisala(str(nc))


class TestFindTemperatureInversions:
    def test_no_inversion_in_standard_profile(self, tmp_path):
        from nimitz_era5.analysis import find_temperature_inversions

        ds = _make_ds()
        nc = tmp_path / "era5.nc"
        ds.to_netcdf(nc)

        result = find_temperature_inversions(str(nc))
        assert "inversion" in result
        # Standard lapse-rate profile should have no inversions
        assert not bool(result["inversion"].any())

    def test_inversion_detected_with_offset(self, tmp_path):
        from nimitz_era5.analysis import find_temperature_inversions

        # Apply a large positive offset to lower-pressure (higher altitude) levels
        # by hand to force an inversion
        ds = _make_ds()

        # Manually raise temperature at the second pressure level to create an inversion
        t_values = ds["t"].values.copy()
        # pressure_level index 1 is 300 hPa (above 200 hPa at index 0)
        # diff is computed as [1]-[0], so a large value at index 1 triggers inversion
        t_values[:, 1, :, :] += 20  # 20 K warmer than the level below → inversion
        ds["t"] = xr.DataArray(t_values, coords=ds["t"].coords, dims=ds["t"].dims)

        nc = tmp_path / "era5.nc"
        ds.to_netcdf(nc)

        result = find_temperature_inversions(str(nc), threshold_K=2.0)
        assert bool(result["inversion"].any())

    def test_missing_temperature_raises(self, tmp_path):
        from nimitz_era5.analysis import find_temperature_inversions

        ds = _make_ds().drop_vars(["t"])
        nc = tmp_path / "era5.nc"
        ds.to_netcdf(nc)

        with pytest.raises(KeyError):
            find_temperature_inversions(str(nc))
