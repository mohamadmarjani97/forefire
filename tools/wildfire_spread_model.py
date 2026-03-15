#!/usr/bin/env python3
"""
Wildfire spread model (12-hour forecast by default).

This module provides a lightweight, grid-based stochastic wildfire spread model
that uses:
  - Temperature
  - Precipitation
  - Relative humidity
  - Wind speed and direction
  - Canopy cover and canopy height
  - Topography (elevation, slope, aspect)
  - Fuel load, fuel moisture, fuel type factor

It is intended as an operationally simple baseline model for short-horizon
spread forecasting and scenario testing.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np


@dataclass(frozen=True)
class EnvironmentalLayers:
    """
    2D environmental layers for one forecast period.

    Notes:
    - All arrays must have the same (rows, cols) shape.
    - wind_dir_deg is interpreted as the direction the wind is blowing *toward*
      (degrees clockwise from North).
    - canopy_cover, fuel_type_factor are expected in [0, 1] but are clipped if
      values exceed this range.
    """

    temperature_c: np.ndarray
    precipitation_mm_h: np.ndarray
    humidity_pct: np.ndarray
    wind_speed_m_s: np.ndarray
    wind_dir_deg: np.ndarray
    canopy_cover: np.ndarray
    canopy_height_m: np.ndarray
    elevation_m: np.ndarray
    slope_deg: np.ndarray
    aspect_deg: np.ndarray
    fuel_load_kg_m2: np.ndarray
    fuel_moisture_pct: np.ndarray
    fuel_type_factor: np.ndarray

    def shape(self) -> Tuple[int, int]:
        return self.temperature_c.shape

    def validate(self) -> None:
        fields: Dict[str, np.ndarray] = {
            "temperature_c": self.temperature_c,
            "precipitation_mm_h": self.precipitation_mm_h,
            "humidity_pct": self.humidity_pct,
            "wind_speed_m_s": self.wind_speed_m_s,
            "wind_dir_deg": self.wind_dir_deg,
            "canopy_cover": self.canopy_cover,
            "canopy_height_m": self.canopy_height_m,
            "elevation_m": self.elevation_m,
            "slope_deg": self.slope_deg,
            "aspect_deg": self.aspect_deg,
            "fuel_load_kg_m2": self.fuel_load_kg_m2,
            "fuel_moisture_pct": self.fuel_moisture_pct,
            "fuel_type_factor": self.fuel_type_factor,
        }
        shape = self.temperature_c.shape
        if len(shape) != 2:
            raise ValueError(f"All layers must be 2D; got shape={shape!r}.")
        for key, value in fields.items():
            if value.shape != shape:
                raise ValueError(
                    f"Layer '{key}' has shape={value.shape}, expected {shape}."
                )
            if not np.issubdtype(value.dtype, np.number):
                raise ValueError(f"Layer '{key}' must contain numeric values.")


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for spread simulation."""

    horizon_hours: float = 12.0
    time_step_minutes: float = 10.0
    cell_size_m: float = 30.0
    burn_duration_minutes: float = 80.0
    base_ros_m_min: float = 2.0
    wind_weight: float = 1.6
    slope_weight: float = 2.2


@dataclass(frozen=True)
class PredictionResult:
    """Model outputs for the forecast horizon."""

    burn_probability: np.ndarray
    mean_arrival_time_hours: np.ndarray
    expected_burned_area_m2: float
    config: SimulationConfig


class WildfireSpreadModel:
    """
    Grid-based stochastic wildfire spread model.

    The model performs multiple stochastic simulations and returns burn
    probability and mean arrival time over the requested horizon.
    """

    # 8-neighborhood movement vectors: (d_row, d_col, travel_distance_cells)
    _NEIGHBORS: Tuple[Tuple[int, int, float], ...] = (
        (-1, -1, np.sqrt(2.0)),
        (-1, 0, 1.0),
        (-1, 1, np.sqrt(2.0)),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (1, -1, np.sqrt(2.0)),
        (1, 0, 1.0),
        (1, 1, np.sqrt(2.0)),
    )

    def __init__(self, config: SimulationConfig | None = None) -> None:
        self.config = config or SimulationConfig()

    def predict(
        self,
        layers: EnvironmentalLayers,
        ignition_mask: np.ndarray,
        n_simulations: int = 100,
        random_seed: int = 42,
    ) -> PredictionResult:
        """
        Run a multi-simulation spread forecast.

        Args:
            layers: Environmental input grids.
            ignition_mask: Boolean array (True where fire is burning at t=0).
            n_simulations: Number of Monte Carlo realizations.
            random_seed: Seed for reproducible stochastic spread.
        """
        layers.validate()
        if ignition_mask.shape != layers.shape():
            raise ValueError(
                f"ignition_mask shape={ignition_mask.shape} does not match "
                f"layer shape={layers.shape()}."
            )
        if n_simulations <= 0:
            raise ValueError("n_simulations must be > 0.")

        shape = layers.shape()
        burn_count = np.zeros(shape, dtype=np.float64)
        arrival_sum = np.zeros(shape, dtype=np.float64)
        arrival_count = np.zeros(shape, dtype=np.float64)

        rng = np.random.default_rng(random_seed)
        ros_grid, receptivity = self._precompute_spread_terms(layers)

        for _ in range(n_simulations):
            burned, arrival_minutes = self._simulate_once(
                ros_grid=ros_grid,
                receptivity=receptivity,
                layers=layers,
                ignition_mask=ignition_mask,
                rng=rng,
            )
            burn_count += burned.astype(np.float64)
            arrival_sum[burned] += arrival_minutes[burned]
            arrival_count[burned] += 1.0

        burn_probability = burn_count / float(n_simulations)
        mean_arrival_hours = np.full(shape, np.nan, dtype=np.float64)
        nonzero = arrival_count > 0
        mean_arrival_hours[nonzero] = (
            arrival_sum[nonzero] / arrival_count[nonzero] / 60.0
        )

        expected_burned_cells = float(np.sum(burn_probability))
        expected_burned_area_m2 = expected_burned_cells * (self.config.cell_size_m**2)

        return PredictionResult(
            burn_probability=burn_probability,
            mean_arrival_time_hours=mean_arrival_hours,
            expected_burned_area_m2=expected_burned_area_m2,
            config=self.config,
        )

    def _precompute_spread_terms(
        self, layers: EnvironmentalLayers
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Precompute base spread speed and ignition receptivity.

        Returns:
            ros_grid: Base local rate of spread (m/min).
            receptivity: Target-cell ignition susceptibility [0.02, 1.0].
        """
        # Weather effects
        temp_factor = np.clip((layers.temperature_c - 5.0) / 30.0, 0.2, 1.8)
        humidity_factor = np.clip(1.0 - 0.007 * layers.humidity_pct, 0.2, 1.0)
        precipitation_factor = np.exp(-0.35 * np.clip(layers.precipitation_mm_h, 0.0, None))

        # Fuel effects
        fuel_load_factor = np.clip(layers.fuel_load_kg_m2 / 1.2, 0.25, 2.5)
        fuel_moisture_factor = np.clip(
            1.0 - 0.012 * layers.fuel_moisture_pct, 0.08, 1.0
        )
        fuel_type_factor = np.clip(layers.fuel_type_factor, 0.1, 1.4)

        # Canopy effects
        canopy_cover = np.clip(layers.canopy_cover, 0.0, 1.0)
        canopy_height = np.clip(layers.canopy_height_m, 0.0, None)
        canopy_factor = np.clip(
            0.85 + 0.35 * canopy_cover + 0.10 * np.tanh((canopy_height - 8.0) / 10.0),
            0.6,
            1.4,
        )

        ros_grid = (
            self.config.base_ros_m_min
            * temp_factor
            * humidity_factor
            * precipitation_factor
            * fuel_load_factor
            * fuel_moisture_factor
            * fuel_type_factor
            * canopy_factor
        )
        ros_grid = np.clip(ros_grid, 0.02, 30.0)

        # A separate receptivity term improves stability in stochastic ignition.
        receptivity = np.clip(
            fuel_moisture_factor * humidity_factor * precipitation_factor * fuel_type_factor,
            0.02,
            1.0,
        )
        return ros_grid, receptivity

    def _simulate_once(
        self,
        ros_grid: np.ndarray,
        receptivity: np.ndarray,
        layers: EnvironmentalLayers,
        ignition_mask: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        rows, cols = ros_grid.shape
        dt = self.config.time_step_minutes
        steps = int(np.ceil(self.config.horizon_hours * 60.0 / dt))

        state = np.zeros((rows, cols), dtype=np.uint8)  # 0=unburned,1=burning,2=burned
        arrival = np.full((rows, cols), np.inf, dtype=np.float64)

        ignition = ignition_mask.astype(bool)
        state[ignition] = 1
        arrival[ignition] = 0.0

        # Precompute wind components in grid coordinates:
        # row component points downward (+row), col component points right (+col).
        wind_theta = np.deg2rad(layers.wind_dir_deg)
        wind_row = -np.cos(wind_theta)
        wind_col = np.sin(wind_theta)
        wind_speed_norm = np.clip(layers.wind_speed_m_s / 20.0, 0.0, 2.0)

        # Topographic priors per source cell.
        slope_tan = np.tan(np.deg2rad(np.clip(layers.slope_deg, 0.0, 89.0)))
        upslope_dir = (layers.aspect_deg + 180.0) % 360.0

        for step in range(1, steps + 1):
            now = step * dt

            still_burning = (state == 1) & (
                (now - arrival) < self.config.burn_duration_minutes
            )
            state[(state == 1) & ~still_burning] = 2

            burning_cells = np.argwhere(still_burning)
            if burning_cells.size == 0:
                break

            # no_ignite holds independent non-ignition probability accumulation.
            no_ignite = np.ones((rows, cols), dtype=np.float64)

            for r, c in burning_cells:
                source_ros = ros_grid[r, c]
                if source_ros <= 0.0:
                    continue

                for dr, dc, dist_cells in self._NEIGHBORS:
                    nr = r + dr
                    nc = c + dc
                    if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                        continue
                    if state[nr, nc] != 0:
                        continue

                    dist_m = dist_cells * self.config.cell_size_m
                    travel_capacity = source_ros * dt
                    base_p = np.clip(travel_capacity / dist_m, 0.0, 1.0)
                    if base_p <= 0.0:
                        continue

                    # Wind alignment with spread direction.
                    spread_row = dr / dist_cells
                    spread_col = dc / dist_cells
                    wind_align = (
                        spread_row * wind_row[r, c] + spread_col * wind_col[r, c]
                    )
                    wind_boost = np.exp(
                        self.config.wind_weight * wind_align * wind_speed_norm[r, c]
                    )

                    # Topographic effect from local slope orientation and elevation rise.
                    rise_tan = (layers.elevation_m[nr, nc] - layers.elevation_m[r, c]) / dist_m
                    neighbor_dir = (np.degrees(np.arctan2(dc, -dr)) + 360.0) % 360.0
                    slope_alignment = np.cos(np.deg2rad(neighbor_dir - upslope_dir[r, c]))
                    topo_drive = rise_tan + 0.5 * slope_tan[r, c] * slope_alignment
                    topo_boost = np.exp(self.config.slope_weight * topo_drive)

                    p_ignite = base_p * wind_boost * topo_boost * receptivity[nr, nc]
                    p_ignite = float(np.clip(p_ignite, 0.0, 0.98))
                    if p_ignite > 0.0:
                        no_ignite[nr, nc] *= (1.0 - p_ignite)

            candidate = state == 0
            ignite_prob = np.zeros((rows, cols), dtype=np.float64)
            ignite_prob[candidate] = 1.0 - no_ignite[candidate]
            draws = rng.random((rows, cols))
            new_ignition = candidate & (draws < ignite_prob)

            if np.any(new_ignition):
                state[new_ignition] = 1
                arrival[new_ignition] = now

        burned = state != 0
        return burned, arrival


def load_layers_from_npz(path: str | Path) -> Tuple[EnvironmentalLayers, np.ndarray]:
    """
    Load model inputs from .npz file.

    Required keys:
      temperature_c, precipitation_mm_h, humidity_pct, wind_speed_m_s,
      wind_dir_deg, canopy_cover, canopy_height_m, elevation_m, slope_deg,
      aspect_deg, fuel_load_kg_m2, fuel_moisture_pct, fuel_type_factor,
      ignition_mask
    """
    data = np.load(path)
    required = (
        "temperature_c",
        "precipitation_mm_h",
        "humidity_pct",
        "wind_speed_m_s",
        "wind_dir_deg",
        "canopy_cover",
        "canopy_height_m",
        "elevation_m",
        "slope_deg",
        "aspect_deg",
        "fuel_load_kg_m2",
        "fuel_moisture_pct",
        "fuel_type_factor",
        "ignition_mask",
    )
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"Missing keys in NPZ input: {missing}")

    layers = EnvironmentalLayers(
        temperature_c=np.asarray(data["temperature_c"], dtype=np.float64),
        precipitation_mm_h=np.asarray(data["precipitation_mm_h"], dtype=np.float64),
        humidity_pct=np.asarray(data["humidity_pct"], dtype=np.float64),
        wind_speed_m_s=np.asarray(data["wind_speed_m_s"], dtype=np.float64),
        wind_dir_deg=np.asarray(data["wind_dir_deg"], dtype=np.float64),
        canopy_cover=np.asarray(data["canopy_cover"], dtype=np.float64),
        canopy_height_m=np.asarray(data["canopy_height_m"], dtype=np.float64),
        elevation_m=np.asarray(data["elevation_m"], dtype=np.float64),
        slope_deg=np.asarray(data["slope_deg"], dtype=np.float64),
        aspect_deg=np.asarray(data["aspect_deg"], dtype=np.float64),
        fuel_load_kg_m2=np.asarray(data["fuel_load_kg_m2"], dtype=np.float64),
        fuel_moisture_pct=np.asarray(data["fuel_moisture_pct"], dtype=np.float64),
        fuel_type_factor=np.asarray(data["fuel_type_factor"], dtype=np.float64),
    )
    ignition_mask = np.asarray(data["ignition_mask"]).astype(bool)
    return layers, ignition_mask


def make_demo_inputs(rows: int = 120, cols: int = 120) -> Tuple[EnvironmentalLayers, np.ndarray]:
    """Generate a synthetic but realistic demo scenario."""
    y, x = np.indices((rows, cols))

    # Weather
    temperature_c = 26.0 + 8.0 * (x / (cols - 1))
    precipitation_mm_h = np.maximum(0.0, 0.4 - 0.5 * (x / (cols - 1)))
    humidity_pct = 55.0 - 20.0 * (x / (cols - 1))
    wind_speed_m_s = 5.0 + 6.0 * (y / (rows - 1))
    wind_dir_deg = np.full((rows, cols), 45.0)  # toward NE

    # Canopy
    canopy_cover = 0.35 + 0.45 * np.exp(-((x - cols * 0.55) ** 2) / (2 * (cols * 0.18) ** 2))
    canopy_cover = np.clip(canopy_cover, 0.05, 0.95)
    canopy_height_m = 4.0 + 14.0 * canopy_cover

    # Topography
    elevation_m = 180.0 + 0.8 * x + 0.3 * y + 10.0 * np.sin(y / 12.0)
    gy, gx = np.gradient(elevation_m)
    slope_rad = np.arctan(np.hypot(gx, gy))
    slope_deg = np.rad2deg(slope_rad)
    aspect_deg = (np.rad2deg(np.arctan2(gx, -gy)) + 360.0) % 360.0

    # Fuel
    fuel_load_kg_m2 = 0.7 + 1.8 * canopy_cover
    fuel_moisture_pct = 10.0 + 20.0 * (humidity_pct / 100.0) + 8.0 * precipitation_mm_h
    fuel_type_factor = np.clip(0.5 + 0.6 * canopy_cover + 0.2 * (temperature_c / 35.0), 0.2, 1.2)

    layers = EnvironmentalLayers(
        temperature_c=temperature_c,
        precipitation_mm_h=precipitation_mm_h,
        humidity_pct=humidity_pct,
        wind_speed_m_s=wind_speed_m_s,
        wind_dir_deg=wind_dir_deg,
        canopy_cover=canopy_cover,
        canopy_height_m=canopy_height_m,
        elevation_m=elevation_m,
        slope_deg=slope_deg,
        aspect_deg=aspect_deg,
        fuel_load_kg_m2=fuel_load_kg_m2,
        fuel_moisture_pct=fuel_moisture_pct,
        fuel_type_factor=fuel_type_factor,
    )

    ignition_mask = np.zeros((rows, cols), dtype=bool)
    ignition_mask[rows - 12 : rows - 8, 8:14] = True
    return layers, ignition_mask


def summarize_prediction(result: PredictionResult) -> Dict[str, float]:
    burn_prob = result.burn_probability
    return {
        "expected_burned_area_km2": result.expected_burned_area_m2 / 1_000_000.0,
        "cells_above_20pct_burn_prob": float(np.sum(burn_prob >= 0.20)),
        "cells_above_50pct_burn_prob": float(np.sum(burn_prob >= 0.50)),
        "cells_above_80pct_burn_prob": float(np.sum(burn_prob >= 0.80)),
    }


def save_prediction(path: str | Path, result: PredictionResult) -> None:
    np.savez_compressed(
        path,
        burn_probability=result.burn_probability,
        mean_arrival_time_hours=result.mean_arrival_time_hours,
        expected_burned_area_m2=result.expected_burned_area_m2,
        horizon_hours=result.config.horizon_hours,
        time_step_minutes=result.config.time_step_minutes,
        cell_size_m=result.config.cell_size_m,
    )


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict wildfire spread over the next 12 hours using environmental "
            "grids (weather, canopy, topography, fuel)."
        )
    )
    parser.add_argument(
        "--input-npz",
        type=str,
        default=None,
        help="Path to an input NPZ file containing all required grids.",
    )
    parser.add_argument(
        "--output-npz",
        type=str,
        default="wildfire_prediction_12h.npz",
        help="Output NPZ file for prediction maps.",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=120,
        help="Number of stochastic simulations (default: 120).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--horizon-hours",
        type=float,
        default=12.0,
        help="Forecast horizon in hours (default: 12).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with generated synthetic data instead of loading --input-npz.",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)

    if args.demo:
        layers, ignition_mask = make_demo_inputs()
    else:
        if args.input_npz is None:
            raise SystemExit("Provide --input-npz or use --demo.")
        layers, ignition_mask = load_layers_from_npz(args.input_npz)

    config = SimulationConfig(horizon_hours=args.horizon_hours)
    model = WildfireSpreadModel(config=config)
    result = model.predict(
        layers=layers,
        ignition_mask=ignition_mask,
        n_simulations=args.simulations,
        random_seed=args.seed,
    )
    save_prediction(args.output_npz, result)

    summary = summarize_prediction(result)
    print(json.dumps(summary, indent=2))
    print(f"Saved prediction maps to: {args.output_npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
