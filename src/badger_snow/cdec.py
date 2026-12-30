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

# Peregoy Meadows has peaked at 188 in since 1931. Higher readings are missed echoes.
MAX_PLAUSIBLE_IN = 200.0
# Sensors drift an inch or two around zero on bare ground.
MIN_PLAUSIBLE_IN = -3.0
# A real storm can add several feet in a few days, so only larger departures are spikes.
MAX_DEPARTURE_IN = 50.0
# Snow settles, melts or accumulates, so a reading that never moves is a stuck sensor.
STUCK_DAYS = 14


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


def is_stuck(depth: pd.Series) -> pd.Series:
    """Mark runs of identical daily readings too long to be real.

    Zero is also what bare ground looks like, so a run of zeros only counts as stuck if
    enough of it falls in January to March, when these sites are reliably snow covered.
    """
    run = (depth != depth.shift()).cumsum()
    counts = depth.notna() & ((depth > 0) | depth.index.month.isin([1, 2, 3]))
    return counts.groupby(run).transform("sum") >= STUCK_DAYS


def clean_sensor(raw: pd.DataFrame) -> pd.Series:
    """Remove missed echoes, stuck readings and spikes from a daily sensor record.

    Returns depth in inches indexed by day, with NaN where there is no usable reading.
    A reading with fewer than two others within a week cannot be checked, so it is dropped.
    The spike filter looks a week ahead as well as behind, which is fine for building
    historical labels but means the last few days can change as new data arrives.
    """
    depth = raw.loc[raw["flag"] != "N"].groupby("date")["depth_in"].last()
    depth = depth.where(depth.between(MIN_PLAUSIBLE_IN, MAX_PLAUSIBLE_IN)).clip(lower=0)
    depth = depth.asfreq("D")
    depth = depth.mask(is_stuck(depth))
    typical = depth.rolling(15, center=True, min_periods=3).median()
    return depth.where((depth - typical).abs() <= MAX_DEPARTURE_IN)
