from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from boxbox.api.app import create_app
from boxbox.data.ingest import ingest_race
from boxbox.data.openf1 import OpenF1Client
from boxbox.data.store import RaceKey, read_table
from boxbox.replay.build import build_race

CACHE = Path(__file__).resolve().parents[1] / "data" / "openf1_cache"


@pytest.mark.network
def test_ingest_build_serve_real_race(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    client = OpenF1Client(cache_dir=CACHE)
    keys = [RaceKey(2024, 1), RaceKey(2026, 1)]
    field = {2024: 20, 2026: 22}  # Cadillac joined for 2026: 22 entries, two of them did not start
    for key in keys:
        assert ingest_race(key, client=client) == key
        build_race(key)
    api = TestClient(create_app())
    for key in keys:
        base = f"/api/races/{key.season}/{key.round}"
        meta = api.get(base).json()
        assert len(api.get(f"{base}/circle/30").json()["sectors"]) == 25
        mid = (meta["frames_t0"] + meta["frames_t1"]) / 2
        assert len(api.get(f"{base}/tower", params={"t": mid}).json()) == field[key.season]
        w = api.get(f"{base}/frames", params={"t0": mid, "t1": mid + 60}).json()
        assert len(w["cars"]) >= 18
    for key in keys:
        # outside red-flag periods no car is in the pit lane for more than 10% of the race
        fr, ts = read_table(key, "frames"), read_table(key, "track_status").sort_values("t")
        red = fr["t"] < 0
        ends = list(ts["t"].iloc[1:]) + [float("inf")]
        for t0, t1, code in zip(ts["t"], ends, ts["code"], strict=True):
            if code == "5":
                red |= (fr["t"] >= t0) & (fr["t"] < t1)
        share = fr[~red].groupby("driver")["in_pit"].mean()
        assert share.max() <= 0.10, share.sort_values().tail(3).to_dict()
    # 2026 has no DRS: the zone list may be empty, so only its type is checked
    assert isinstance(api.get("/api/races/2026/1/circle/30").json()["drs"], list)
    assert set(read_table(RaceKey(2026, 1), "laps")["era"]) == {"2026"}
