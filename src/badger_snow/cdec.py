"""Snow depth from the California Data Exchange Center (CDEC).

Two very different kinds of measurement come from the same endpoint:

* Snow courses: a surveyor pushes a tube into the snow at marked points, roughly
  monthly from late January to May. This is the closest thing to ground truth.
* Snow sensors: an ultrasonic ranger on a mast reports depth automatically. When it
  gets no usable echo, often during storms, it reports a huge depth instead of nothing.
  It can also freeze on one value, including zero, for weeks or whole winters.
"""

from __future__ import annotations

import io
from datetime import date

import pandas as pd
import requests

URL = "https://cdec.water.ca.gov/dynamicapp/req/CSVDataServlet"
SNOW_DEPTH = 18

# The nearest snow course to Badger Pass: 3.4 km east and about 200 ft lower.
SURVEY_STATION = "PGM"

# Daily depth sensors on the west slope within about 32 km of Badger Pass.
SENSOR_STATIONS = {
    "GIN": "Gin Flat, 7050 ft",
    "STR": "Ostrander Lake, 8200 ft",
    "CHM": "Chilkoot Meadow, 7120 ft",
    "WHW": "White Wolf, 7900 ft",
    "TNY": "Tenaya Lake, 8070 ft",
}

# CDEC marks readings it considers invalid with N or n.
INVALID_FLAGS = ["N", "n"]
# Readings this high are missed echoes. Peregoy Meadows has peaked at 188 in since 1931.
NO_ECHO_IN = 200.0
# Tenaya Lake's sensor is mounted lower: it reads 171 to 179 without an echo.
STATION_NO_ECHO_IN = {"TNY": 170.0}
# Sensors drift an inch or two around zero on bare ground.
MIN_PLAUSIBLE_IN = -3.0

WINDOW_DAYS = 15
# A real storm can add several feet in a few days, so only larger departures are spikes.
MAX_DEPARTURE_IN = 50.0
# Storms bring a few big daily changes. A sensor that keeps jumping has failed.
BIG_CHANGE_IN = 15.0
MAX_BIG_CHANGES = 4

# Snow settles, melts or accumulates, so a reading that does not move is suspect.
STUCK_READINGS = 14
STILL_IN = 6.0  # the other stations count as not moving either within this spread
BARE_IN = 4.0  # some sensors sit a few inches above zero on bare ground
DEEP_IN = 24.0

# Deeper than the other stations by more than this is not credible. Without any other
# station to confirm it, neither is a depth above this.
MAX_ABOVE_OTHERS_IN = 75.0


def parse(csv_text: str) -> pd.DataFrame:
    """Parse a CDEC CSV into columns date, depth_in and flag, dropping missing values."""
    raw = pd.read_csv(io.StringIO(csv_text), dtype=str, skipinitialspace=True)
    # Surveys are filed under the first of the month; OBS DATE is the day of the visit.
    is_survey = raw["DURATION"] == "M"
    when = raw["OBS DATE"].where(is_survey, raw["DATE TIME"])
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(when.str[:8], format="%Y%m%d"),
            "depth_in": pd.to_numeric(raw["VALUE"], errors="coerce"),
            "flag": raw["DATA_FLAG"].fillna("").str.strip(),
        }
    )
    return frame.dropna(subset=["date", "depth_in"]).reset_index(drop=True)


def fetch(station: str, duration: str, start: date, end: date) -> pd.DataFrame:
    """Download snow depth. Duration is "D" for daily sensors, "M" for snow courses."""
    params = {
        "Stations": station,
        "SensorNums": SNOW_DEPTH,
        "dur_code": duration,
        "Start": start.isoformat(),
        "End": end.isoformat(),
    }
    response = requests.get(URL, params=params, timeout=120)
    response.raise_for_status()
    return parse(response.text)


def readings(raw: pd.DataFrame, station: str) -> pd.Series:
    """Daily depth without the readings that are invalid on their own."""
    depth = raw.loc[~raw["flag"].isin(INVALID_FLAGS)].groupby("date")["depth_in"].last()
    no_echo = STATION_NO_ECHO_IN.get(station, NO_ECHO_IN)
    return depth.where((depth >= MIN_PLAUSIBLE_IN) & (depth < no_echo)).clip(lower=0)


def is_erratic(depth: pd.Series) -> pd.Series:
    """Mark spikes, and whole periods when the sensor keeps jumping.

    A reading with fewer than two others within a week cannot be checked, so it is marked.
    """
    window = {"window": WINDOW_DAYS, "center": True}
    typical = depth.rolling(**window, min_periods=3).median()
    spike = ~((depth - typical).abs() <= MAX_DEPARTURE_IN)
    changes = depth.dropna().diff().abs().reindex(depth.index)
    big_changes = (changes > BIG_CHANGE_IN).rolling(**window, min_periods=1).sum()
    return spike | (big_changes > MAX_BIG_CHANGES)


def is_stuck(depth: pd.Series, others: pd.Series) -> pd.Series:
    """Mark long runs of one repeated value that do not fit the other stations.

    Missing days do not end a run. A run of bare ground is kept unless there was deep snow
    elsewhere in January to March; later on, low sites really do melt out first. A run at
    any other depth is kept only if the other stations confirm it, by holding still at a
    similar depth. With no other station reporting it is dropped, because a missing label
    does less harm than a wrong one.
    """
    values = depth.dropna()
    others = others.reindex(values.index)
    run = (values != values.shift()).cumsum()
    midwinter = values.index.month.isin([1, 2, 3])
    deep_elsewhere = ((others >= DEEP_IN) & midwinter).groupby(run).transform("sum")
    by_run = others.groupby(run)
    spread = by_run.transform("quantile", 0.9) - by_run.transform("quantile", 0.1)
    confirmed = (spread <= STILL_IN) & ((values - by_run.transform("median")).abs() <= DEEP_IN)
    long = values.groupby(run).transform("size") >= STUCK_READINGS
    does_not_fit = (deep_elsewhere >= STUCK_READINGS).where(values <= BARE_IN, ~confirmed)
    return (long & does_not_fit).reindex(depth.index, fill_value=False)


def clean_sensors(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Remove missed echoes, erratic periods, stuck readings and outliers.

    Takes each station's record from fetch() and returns depth in inches with one row per
    day and one column per station, NaN where there is no usable reading. The checks look
    ahead as well as behind, which is fine for building historical labels but means that
    recent days can change as new data arrives.
    """
    depth = pd.DataFrame({name: readings(record, name) for name, record in raw.items()})
    depth = depth.asfreq("D")

    def others(name: str) -> pd.Series:
        return depth.drop(columns=name).median(axis=1)

    bad = {name: is_erratic(depth[name]) | is_stuck(depth[name], others(name)) for name in depth}
    depth = depth.mask(pd.DataFrame(bad))
    too_deep = {name: depth[name] > others(name).fillna(0) + MAX_ABOVE_OTHERS_IN for name in depth}
    return depth.mask(pd.DataFrame(too_deep))
