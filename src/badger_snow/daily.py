"""Estimate depth at Badger Pass for each day, as labels for webcam frames.

The sensors + SNODAS model is fitted to surveys at Peregoy Meadows, then applied with the
SNODAS value for Badger Pass. This assumes the relationship carries over 3.4 km, which
nothing here can check. Surveys run from late January to June, so estimates for the early
season also extrapolate in time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from badger_snow import baselines
from badger_snow.labels import read_table, write_table

FEATURES = ["sensors", "snodas"]
COLUMNS = ["low_in", "median_in", "high_in"]


def estimate(directory: Path) -> pd.DataFrame:
    """10th, 50th and 90th percentile of depth for days with sensors and SNODAS."""
    surveys = baselines.load(directory)
    days = pd.DataFrame(
        {
            "sensors": read_table(directory / "sensors.csv").median(axis=1),
            "snodas": read_table(directory / "snodas.csv")["badger_in"],
        }
    ).dropna()
    predicted = baselines.predict(surveys, days, FEATURES)
    return pd.DataFrame(predicted, index=days.index, columns=COLUMNS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=Path("labels"))
    args = parser.parse_args(argv)
    daily = estimate(args.labels)
    write_table(daily, args.labels / "daily.csv")
    print(daily.tail(7).round(0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
