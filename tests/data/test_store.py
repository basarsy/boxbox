import pandas as pd
import pytest

from boxbox.data.era import era_for_season
from boxbox.data.store import (
    RaceKey,
    list_races,
    race_dir,
    read_json,
    read_table,
    write_json,
    write_table,
)


def test_era_boundaries():
    assert era_for_season(2022) == "2022_2025" and era_for_season(2025) == "2022_2025"
    assert era_for_season(2026) == "2026"
    with pytest.raises(ValueError):
        era_for_season(2021)


def test_store_round_trip_and_listing(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    k = RaceKey(2024, 5)
    write_table(k, "laps", pd.DataFrame({"a": [1]}))
    write_json(k, "meta", {"name": "X"})
    assert read_table(k, "laps")["a"].tolist() == [1]
    assert read_json(k, "meta") == {"name": "X"}
    assert list_races() == [k]
    assert race_dir(k) == tmp_path / "2024" / "05"
