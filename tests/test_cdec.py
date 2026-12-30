import pandas as pd
import pytest

from badger_snow import cdec

HEADER = "STATION_ID,DURATION,SENSOR_NUMBER,SENSOR_TYPE,DATE TIME,OBS DATE,VALUE,DATA_FLAG,UNITS\n"


def record(start, depths, flag=""):
    dates = pd.date_range(start, periods=len(depths))
    return pd.DataFrame({"date": dates, "depth_in": map(float, depths), "flag": flag})


def test_parse_dates_a_survey_by_the_day_of_the_visit():
    frame = cdec.parse(
        HEADER
        + "PGM,M,18,SNOW DP,20260301 0000,20260223 0000,56, ,INCHES\n"
        + "PGM,M,18,SNOW DP,20260601 0000,20260601 0000,---, ,INCHES\n"
    )
    assert frame["date"].tolist() == [pd.Timestamp("2026-02-23")]
    assert frame["depth_in"].tolist() == [56.0]


def test_parse_dates_a_sensor_by_its_nominal_day():
    frame = cdec.parse(HEADER + "CHM,D,18,SNOW DP,20061001 0000,20061001 2300,2,r,INCHES\n")
    assert frame["date"].tolist() == [pd.Timestamp("2006-10-01")]
    assert frame["flag"].tolist() == ["r"]


def clean(depths, start="2026-02-01", station="GIN", others=None, flag=""):
    """Clean one station's record next to two that agree with each other."""
    if others is None:
        others = [40 + i % 9 for i in range(len(depths))]
    raw = {station: record(start, depths, flag)}
    raw |= {name: record(start, others) for name in ("STR", "CHM") if name != station}
    return cdec.clean_sensors(raw)[station]


def test_missed_echoes_are_removed():
    # Ostrander Lake, 25-30 December 2026: 225 means "no echo", not 19 feet of snow.
    result = clean([26, 27, 35, 33, 225, 225], station="STR")
    assert result.isna().tolist() == [False] * 4 + [True] * 2


def test_tenaya_lake_misses_echoes_at_a_lower_reading():
    others = [150] * 6
    assert clean([140, 141, 142, 177, 143, 144], station="TNY", others=others).isna().sum() == 1
    assert clean([140, 141, 142, 177, 143, 144], station="STR", others=others).isna().sum() == 0


def test_spike_within_the_plausible_range_is_removed():
    result = clean([40, 41, 42, 110, 43, 44, 45])
    assert result.isna().tolist() == [False, False, False, True, False, False, False]


def test_sensor_that_keeps_jumping_is_removed():
    assert clean([40, 70, 35, 60, 30, 66, 41, 72, 38, 65]).isna().all()


def test_large_storm_is_kept():
    storm = [30 - i * 0.5 for i in range(10)] + [45, 60, 90] + [88 - i for i in range(10)]
    assert clean(storm, others=storm).notna().all()


@pytest.mark.parametrize("flag", ["N", "n"])
def test_reading_flagged_invalid_is_removed(flag):
    flags = ["", flag, "", "r"]
    assert clean([40, 41, 42, 43], flag=flags).isna().tolist() == [False, True, False, False]


def test_isolated_reading_is_removed():
    depths = [40, 41, 42] + [float("nan")] * 20 + [44]
    assert clean(depths).dropna().tolist() == [40, 41, 42]


def test_sensor_frozen_while_others_change_is_removed():
    others = [50 + 2 * i for i in range(20)]
    result = clean([60, 62, 64] + [66] * 14 + [70, 71, 72], others=others)
    assert result.dropna().tolist() == [60, 62, 64, 70, 71, 72]


def test_missing_days_do_not_hide_a_frozen_sensor():
    # Gin Flat reported 0 with many gaps through the winter of 2012.
    depths = [float("nan") if day % 6 == 5 else 0 for day in range(40)]
    assert clean(depths, start="2012-01-20").isna().all()


def test_steady_snow_in_a_dry_spell_is_kept():
    assert clean([12] * 20, start="2011-12-05", others=[6, 7] * 10).notna().all()


def test_sensor_frozen_deep_while_others_are_bare_is_removed():
    # Ostrander Lake, July 2016.
    assert clean([61] * 25, start="2016-07-11", station="STR", others=[0] * 25).isna().all()


def test_frozen_reading_that_nothing_confirms_is_removed():
    assert clean([60] * 20, others=[float("nan")] * 20).isna().all()


def test_bare_ground_is_kept_when_other_stations_are_bare_too():
    # Surveyors found no snow at Peregoy Meadows in February and March 2015.
    assert (clean([0] * 40, start="2015-02-10", others=[0, 3] * 20) == 0).all()


def test_low_station_can_melt_out_before_the_others():
    assert (clean([0] * 40, start="2026-04-20", others=[60 - i for i in range(40)]) == 0).all()


def test_sensor_resting_above_zero_on_bare_ground_is_kept():
    others = [30 - i if i < 30 else 0 for i in range(60)]
    assert clean([2] * 60, start="2025-05-20", others=others).notna().all()


def test_reading_far_deeper_than_the_other_stations_is_removed():
    # Chilkoot Meadow, March 2013: 157 in, while others and the surveyors had 27 to 49.
    assert clean([157, 158, 156, 157], others=[41, 42, 43, 44]).isna().all()


def test_deep_reading_that_nothing_confirms_is_removed():
    nothing = [float("nan")] * 4
    assert clean([157, 158, 156, 157], others=nothing).isna().all()
    assert clean([57, 58, 56, 57], others=nothing).notna().all()


def test_drift_below_zero_is_treated_as_bare_ground():
    assert clean([-1, 0, -2], start="2025-10-01", others=[0, 0, 0]).tolist() == [0, 0, 0]
