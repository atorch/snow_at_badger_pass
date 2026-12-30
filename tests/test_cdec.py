import pandas as pd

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


def test_missed_echoes_are_removed():
    # Ostrander Lake, 25-30 December 2026: 225 means "no echo", not 19 feet of snow.
    clean = cdec.clean_sensor(record("2026-12-25", [26, 27, 35, 33, 225, 225]))
    assert clean.isna().tolist() == [False] * 4 + [True] * 2


def test_spike_within_the_plausible_range_is_removed():
    clean = cdec.clean_sensor(record("2026-02-01", [40, 41, 42, 160, 43, 44, 45]))
    assert clean.isna().tolist() == [False, False, False, True, False, False, False]


def test_large_storm_is_kept():
    depths = [30 - i * 0.5 for i in range(10)] + [45, 60, 70] + [69 - i for i in range(10)]
    assert cdec.clean_sensor(record("2026-02-01", depths)).notna().all()


def test_reading_flagged_invalid_is_removed():
    raw = record("2026-02-01", [40, 41, 42, 43])
    raw.loc[1, "flag"] = "N"
    assert cdec.clean_sensor(raw).isna().tolist() == [False, True, False, False]


def test_isolated_reading_is_removed():
    raw = pd.concat([record("2026-02-01", [40, 41, 42]), record("2026-03-01", [90])])
    clean = cdec.clean_sensor(raw)
    assert clean.dropna().tolist() == [40, 41, 42]


def test_sensor_frozen_at_a_depth_is_removed():
    clean = cdec.clean_sensor(record("2008-02-01", [60, 62, 64] + [66] * 14 + [70, 71, 72]))
    assert clean.dropna().tolist() == [60, 62, 64, 70, 71, 72]


def test_sensor_frozen_at_zero_in_midwinter_is_removed():
    assert cdec.clean_sensor(record("2016-01-10", [0] * 30)).isna().all()


def test_bare_ground_before_january_is_kept():
    # The run continues a few days into January, as in a dry early winter.
    assert (cdec.clean_sensor(record("2025-10-01", [0] * 100)) == 0).all()


def test_drift_below_zero_is_treated_as_bare_ground():
    assert cdec.clean_sensor(record("2025-10-01", [-1, 0, -2])).tolist() == [0, 0, 0]
