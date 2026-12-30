import numpy as np
import pandas as pd
import pytest

from badger_snow import baselines
from badger_snow.metrics import coverage, pinball_loss


def test_pinball_loss_is_a_tilted_hinge():
    assert pinball_loss([10], [0], 0.9) == pytest.approx(9.0)
    assert pinball_loss([0], [10], 0.9) == pytest.approx(1.0)


def test_pinball_loss_is_minimized_at_the_quantile():
    y = np.random.default_rng(0).exponential(size=5_000)
    candidates = np.linspace(0, 5, 501)
    best = candidates[np.argmin([pinball_loss(y, c, 0.9) for c in candidates])]
    assert best == pytest.approx(np.quantile(y, 0.9), abs=0.02)


def test_coverage_includes_the_endpoints():
    assert coverage([1, 2, 3, 4], [1, 1, 1, 1], [3, 3, 3, 3]) == 0.75


def test_water_year_changes_in_october():
    dates = pd.DatetimeIndex(["2025-09-30", "2025-10-01", "2026-02-01"])
    assert baselines.water_year(dates).tolist() == [2025, 2026, 2026]


@pytest.fixture
def surveys():
    rng = np.random.default_rng(0)
    dates = pd.DatetimeIndex([f"{y}-{m:02d}-01" for y in range(2005, 2025) for m in (2, 3, 4, 5)])
    signal = rng.uniform(0, 100, len(dates))
    return pd.DataFrame(
        {"depth_in": signal + rng.normal(0, 5, len(dates)), "sensors": signal}, index=dates
    )


def test_each_year_is_predicted_without_seeing_it(surveys, monkeypatch):
    held_out = []

    def fake_predict(train, test, features):
        train_years = set(baselines.water_year(train.index))
        test_years = set(baselines.water_year(test.index))
        assert len(test_years) == 1
        assert not train_years & test_years
        held_out.extend(test_years)
        return np.zeros((len(test), 3))

    monkeypatch.setattr(baselines, "predict", fake_predict)
    baselines.cross_validate(surveys, ["sensors"])
    assert held_out == list(range(2005, 2025))


def test_informative_feature_beats_climatology(surveys):
    scores = {
        name: baselines.score(surveys["depth_in"], baselines.cross_validate(surveys, features))
        for name, features in {"climatology": [], "sensors": ["sensors"]}.items()
    }
    assert scores["sensors"]["pinball_in"] < scores["climatology"]["pinball_in"] / 3
    assert 0.6 < scores["sensors"]["coverage_80"] < 0.95


def test_predictions_are_ordered_and_not_negative(surveys):
    for features in ([], ["sensors"]):
        predicted = baselines.cross_validate(surveys, features)
        assert (np.diff(predicted, axis=1) >= 0).all()
        assert (predicted >= 0).all()


def test_coverage_range_treats_a_winter_as_one_observation():
    dates = pd.DatetimeIndex([f"{y}-02-{d:02d}" for y in range(2001, 2021) for d in range(1, 11)])
    data = pd.DataFrame({"depth_in": [float(d.year % 5 == 0) for d in dates]}, index=dates)
    low, high = baselines.coverage_range(data, np.zeros((len(data), 3)))
    # 80% of winters are covered, each all or nothing. With 200 independent surveys the
    # range would be about 0.74 to 0.86.
    assert low < 0.65 and high > 0.92


def test_load_joins_the_survey_with_values_for_the_same_place_and_day(tmp_path):
    (tmp_path / "surveys.csv").write_text("date,depth_in\n2026-01-29,20\n2026-02-23,56\n")
    (tmp_path / "sensors.csv").write_text(
        "date,GIN,STR,CHM\n2026-01-28,1,1,1\n2026-01-29,10,30,\n2026-02-23,,,\n"
    )
    (tmp_path / "snodas.csv").write_text(
        "date,badger_in,peregoy_in\n2026-01-29,99,22\n2026-02-23,99,50\n"
    )
    data = baselines.load(tmp_path)
    assert data.index.tolist() == [pd.Timestamp("2026-01-29")]
    assert data.iloc[0].to_dict() == {"depth_in": 20, "sensors": 20, "snodas": 22}
