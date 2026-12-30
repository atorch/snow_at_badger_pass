import numpy as np
import pandas as pd
import pytest

from badger_snow import daily
from badger_snow.labels import write_table


def test_estimate_uses_snodas_at_badger_pass(tmp_path):
    rng = np.random.default_rng(0)
    surveyed = pd.DatetimeIndex([f"{y}-{m:02d}-01" for y in range(2005, 2025) for m in (2, 3, 4)])
    recent = pd.date_range("2026-12-01", "2026-12-03")
    dates = surveyed.union(recent).rename("date")
    sensors = pd.Series(rng.uniform(20, 100, len(dates)), index=dates)
    peregoy = pd.Series(rng.uniform(20, 100, len(dates)), index=dates)
    # Depth is the average of both inputs, so SNODAS 10 in deeper means 5 in more snow.
    depth = ((sensors + peregoy) / 2).loc[surveyed].rename_axis("date")
    write_table(depth.to_frame("depth_in"), tmp_path / "surveys.csv")
    sensor_table = pd.DataFrame({"GIN": sensors, "STR": sensors})
    sensor_table.loc["2026-12-02"] = np.nan
    write_table(sensor_table, tmp_path / "sensors.csv")
    snodas = pd.DataFrame({"badger_in": peregoy + 10, "peregoy_in": peregoy})
    write_table(snodas, tmp_path / "snodas.csv")

    result = daily.estimate(tmp_path)

    assert pd.Timestamp("2026-12-02") not in result.index
    for day in ("2026-12-01", "2026-12-03"):
        expected = (sensors[day] + peregoy[day]) / 2 + 5
        assert result.loc[day, "median_in"] == pytest.approx(expected, abs=0.5)
    assert (result["low_in"] <= result["high_in"]).all()
