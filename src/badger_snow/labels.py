"""Build the snow depth tables in labels/.

surveys.csv  manual depth at the Peregoy Meadows snow course (measured)
sensors.csv  cleaned daily depth from automated stations nearby (measured, noisier)
snodas.csv   modeled depth at Badger Pass and at Peregoy Meadows
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from badger_snow import cdec, snodas

POINTS = {
    "badger_in": (37.6619, -119.6636),
    # The listed longitude, -119.625, is exactly on a SNODAS cell edge, and the grid moved
    # by 40 m on 2013-10-01. A nudge of 40 m west keeps us in the same cell throughout.
    "peregoy_in": (37.667, -119.6255),
}
SURVEYS_START = date(1930, 1, 1)
# First full water year with both SNODAS and the daily sensors.
DAILY_START = date(2004, 10, 1)


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], index_col="date")


def write_table(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.round(1).to_csv(path, date_format="%Y-%m-%d")


def fetch_cdec(station: str, duration: str, start: date, end: date) -> pd.DataFrame:
    """Fetch a record, refusing an empty one so that it cannot replace a good table."""
    raw = cdec.fetch(station, duration, start, end)
    if raw.empty:
        raise RuntimeError(f"CDEC returned no snow depth for {station}")
    return raw


def build_surveys(today: date) -> pd.DataFrame:
    raw = fetch_cdec(cdec.SURVEY_STATION, "M", SURVEYS_START, today)
    return raw.groupby("date")[["depth_in"]].last().sort_index()


def build_sensors(today: date) -> pd.DataFrame:
    raw = {
        station: fetch_cdec(station, "D", DAILY_START, today) for station in cdec.SENSOR_STATIONS
    }
    return cdec.clean_sensors(raw).rename_axis("date").dropna(how="all")


def update_snodas(path: Path, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Add the days that are not in the table yet. Past days never change."""
    table = read_table(path) if path.exists() else pd.DataFrame(columns=list(POINTS))
    missing = days.difference(table.index)
    new = {}
    with requests.Session() as session:
        for day in missing:
            try:
                new[day] = snodas.fetch(session, day.date(), POINTS)
            except snodas.SnodasError as error:
                print(f"SNODAS {day.date()}: {error}", file=sys.stderr)
    if new:
        added = pd.DataFrame.from_dict(new, orient="index")
        table = added if table.empty else pd.concat([table, added])
    table.index = pd.DatetimeIndex(table.index, name="date")
    return table.sort_index()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download snow depth labels.")
    parser.add_argument("--dir", type=Path, default=Path("labels"))
    parser.add_argument(
        "--daily-since",
        type=date.fromisoformat,
        default=date(2026, 10, 1),
        help="also fetch SNODAS for every day since this date (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    today = date.today()

    surveys = build_surveys(today)
    write_table(surveys, args.dir / "surveys.csv")
    sensors = build_sensors(today)
    write_table(sensors, args.dir / "sensors.csv")

    survey_days = surveys.index[surveys.index >= pd.Timestamp(DAILY_START)]
    days = survey_days.union(pd.date_range(args.daily_since, today))
    modeled = update_snodas(args.dir / "snodas.csv", days)
    write_table(modeled, args.dir / "snodas.csv")

    print(f"{len(surveys)} surveys, {len(sensors)} sensor days, {len(modeled)} SNODAS days")
    return 0


if __name__ == "__main__":
    sys.exit(main())
