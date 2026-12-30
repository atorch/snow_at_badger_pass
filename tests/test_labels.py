from datetime import date

import pandas as pd
import pytest

from badger_snow import cdec, labels, snodas


def test_snodas_table_only_fetches_missing_days(tmp_path, monkeypatch):
    path = tmp_path / "snodas.csv"
    path.write_text("date,badger_in,peregoy_in\n2026-01-02,5.0,6.0\n")
    fetched = []

    def fake_fetch(session, day, points):
        fetched.append(day)
        if day == date(2026, 1, 3):
            raise snodas.SnodasError("missing")
        return {"badger_in": 1.0, "peregoy_in": 2.0}

    monkeypatch.setattr(snodas, "fetch", fake_fetch)
    table = labels.update_snodas(path, pd.date_range("2026-01-01", "2026-01-04"))
    assert fetched == [date(2026, 1, 1), date(2026, 1, 3), date(2026, 1, 4)]
    assert table["peregoy_in"].tolist() == [2.0, 6.0, 2.0]

    labels.write_table(table, path)
    pd.testing.assert_frame_equal(labels.read_table(path), table, check_freq=False)


def test_empty_cdec_record_is_refused(monkeypatch):
    empty = pd.DataFrame({"date": [], "depth_in": [], "flag": []})
    monkeypatch.setattr(cdec, "fetch", lambda *args: empty)
    with pytest.raises(RuntimeError, match="PGM"):
        labels.build_surveys(date(2026, 12, 30))


def test_points_stay_in_one_snodas_cell_when_the_grid_moves():
    # The two grids SNODAS has used, before and after 2013-10-01.
    size = {"columns": 6935, "rows": 3351, "step_x": 1 / 120, "step_y": 1 / 120, "no_data": -9999}
    old = snodas.Grid(min_x=-124.733749999999, max_y=52.8745833333322, **size)
    new = snodas.Grid(min_x=-124.733333333328, max_y=52.8749999999979, **size)
    cells = {name: old.index(*point) for name, point in labels.POINTS.items()}
    assert cells == {name: new.index(*point) for name, point in labels.POINTS.items()}
    # Row 1825, column 608 and row 1824, column 612, read off the published grid.
    assert cells == {"badger_in": 1825 * 6935 + 608, "peregoy_in": 1824 * 6935 + 612}
