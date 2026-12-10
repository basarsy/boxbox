from pathlib import Path

import pytest

from boxbox.data.ingest import ingest_race
from boxbox.data.openf1 import OpenF1Client
from boxbox.data.store import RaceKey, read_json, read_table


@pytest.mark.network
def test_ingest_real_race(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    cache = Path(__file__).resolve().parents[2] / "data" / "openf1_cache"
    k = ingest_race(RaceKey(2024, 1), client=OpenF1Client(cache_dir=cache))
    laps = read_table(k, "laps")
    assert laps["driver"].nunique() == 20 and laps["lap"].max() == 57
    assert len(read_table(k, "quali_ref")) > 100
    corners = read_table(k, "corners")
    assert len(corners) >= 15
    assert corners["dist_m"].is_monotonic_increasing and corners["dist_m"].is_unique
    assert corners["dist_m"].max() < 6000
    assert "1" in read_table(k, "track_status")["code"].tolist()
    tel = read_table(k, "telemetry")
    clean = laps[~laps["pit_in"] & ~laps["pit_out"] & (laps["lap"] > 1) & laps["lap_time_s"].notna()]
    ck = clean[["driver", "lap"]].merge(tel, on=["driver", "lap"])
    med = ck.groupby(["driver", "lap"])["dist_m"].max().median()
    assert 5200 < med < 5600, med
    assert len(read_table(k, "results")) == 20
    assert read_json(k, "meta")["total_laps"] == 57
    for name in ("weather", "race_control"):
        assert len(read_table(k, name)) > 0
