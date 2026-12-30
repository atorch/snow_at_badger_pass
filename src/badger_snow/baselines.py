"""How well can depth be predicted without looking at the webcam?

Each baseline predicts the 10th, 50th and 90th percentile of depth at the Peregoy Meadows
snow course. They are scored on whole water years they were not fitted to, because surveys
within one winter are far from independent.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

from badger_snow.labels import read_table
from badger_snow.metrics import coverage, pinball_loss

QUANTILES = (0.1, 0.5, 0.9)
CLIMATOLOGY_SURVEYS = 20  # about one survey per year at any point in the season
MODELS = {
    "climatology": [],
    "sensors": ["sensors"],
    "snodas": ["snodas"],
    "sensors + snodas": ["sensors", "snodas"],
}


def water_year(dates: pd.DatetimeIndex) -> np.ndarray:
    """The water year runs from October to September and is named for the year it ends."""
    return np.asarray(dates.year + (dates.month >= 10))


def climatology(train: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """Quantiles of the past surveys closest to each date in the calendar."""
    rows = []
    for day_of_year in dates.day_of_year:
        distance = np.abs(train.index.day_of_year - day_of_year)
        nearest = np.argsort(distance, kind="stable")[:CLIMATOLOGY_SURVEYS]
        rows.append(np.quantile(train.iloc[nearest], QUANTILES))
    return np.array(rows)


def load(directory: Path) -> pd.DataFrame:
    """One row per survey that has both a sensor reading and a SNODAS value."""
    surveys = read_table(directory / "surveys.csv")
    sensors = read_table(directory / "sensors.csv").median(axis=1).rename("sensors")
    snodas = read_table(directory / "snodas.csv")["peregoy_in"].rename("snodas")
    return surveys.join([sensors, snodas], how="inner").dropna()


def predict(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Predicted quantiles, one row per test survey."""
    if features:
        columns = [
            QuantileRegressor(quantile=q, alpha=0)
            .fit(train[features], train["depth_in"])
            .predict(test[features])
            for q in QUANTILES
        ]
        predicted = np.column_stack(columns)
    else:
        predicted = climatology(train["depth_in"], test.index)
    # Separately fitted quantiles can cross, and depth cannot be negative.
    return np.sort(predicted, axis=1).clip(min=0)


def cross_validate(data: pd.DataFrame, features: list[str]) -> np.ndarray:
    years = water_year(data.index)
    predicted = np.empty((len(data), len(QUANTILES)))
    for year in np.unique(years):
        held_out = years == year
        predicted[held_out] = predict(data[~held_out], data[held_out], features)
    return predicted


def score(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    low, middle, high = predicted.T
    losses = [pinball_loss(actual, predicted[:, i], q) for i, q in enumerate(QUANTILES)]
    return {
        "pinball_in": float(np.mean(losses)),
        "median_abs_error_in": float(np.median(np.abs(actual - middle))),
        "coverage_80": coverage(actual, low, high),
        "mean_width_in": float(np.mean(high - low)),
    }


def coverage_range(data: pd.DataFrame, predicted: np.ndarray) -> tuple[float, float]:
    """95% range for coverage. Resamples whole winters, since errors persist within one."""
    actual = data["depth_in"].to_numpy()
    covered = (predicted[:, 0] <= actual) & (actual <= predicted[:, -1])
    by_year = pd.Series(covered).groupby(water_year(data.index)).agg(["sum", "size"]).to_numpy()
    draws = np.random.default_rng(0).integers(0, len(by_year), (10_000, len(by_year)))
    totals = by_year[draws].sum(axis=1)
    low, high = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])
    return float(low), float(high)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=Path("labels"))
    args = parser.parse_args(argv)

    data = load(args.labels)
    years = np.unique(water_year(data.index))
    print(f"{len(data)} surveys over {len(years)} water years ({years[0]}-{years[-1]})\n")
    results = {}
    for name, features in MODELS.items():
        predicted = cross_validate(data, features)
        low, high = coverage_range(data, predicted)
        results[name] = score(data["depth_in"], predicted) | {
            "coverage_low": low,
            "coverage_high": high,
        }
    print(pd.DataFrame(results).T.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
