import itertools
import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from fixtures.synthetic_race import make_synthetic_race

from boxbox.api.app import create_app
from boxbox.replay.build import build_race

TWO_PI = 2 * math.pi
BASE = "/api/races/2024/1"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    build_race(key)
    return TestClient(create_app())


def test_races_lists_built_race(client):
    r = client.get("/api/races")
    assert r.status_code == 200
    assert r.json() == [{"season": 2024, "round": 1, "name": "Synthetic GP"}]


def test_race_detail(client):
    j = client.get(BASE).json()
    assert j["total_laps"] == 6
    assert "layout" in j and "lap_length_m" in j["layout"]


def test_circle_angles_in_range_and_pit_present(client):
    j = client.get(f"{BASE}/circle/3").json()
    assert j["total_s"] > 0
    assert len(j["sectors"]) == 25
    for s in j["sectors"]:
        assert 0 <= s["start_angle"] < TWO_PI
        assert 0 < s["end_angle"] <= TWO_PI
    assert j["sectors"][-1]["end_angle"] == pytest.approx(TWO_PI)
    for c in j["corners"]:
        assert 0 <= c["angle"] < TWO_PI
    if j["pit"]["entry_angle"] is not None:
        assert 0 <= j["pit"]["entry_angle"] < TWO_PI
        assert 0 <= j["pit"]["exit_angle"] < TWO_PI
    for d in j["drs"]:
        assert 0 <= d["start_angle"] < TWO_PI
    assert client.get(f"{BASE}/circle/99").status_code == 404


def test_frames_window_cap(client):
    assert client.get(f"{BASE}/frames", params={"t0": 100, "t1": 226}).status_code == 422
    assert client.get(f"{BASE}/frames", params={"t0": 100, "t1": 225}).status_code == 200


def test_frames_shape(client):
    j = client.get(f"{BASE}/frames", params={"t0": 300, "t1": 340}).json()
    assert len(j["t"]) > 0
    assert set(j["cars"]) == {"AAA", "BBB", "CCC"}
    for car in j["cars"].values():
        assert set(car) == {"angle", "lap", "x", "y", "in_pit", "laps_down", "retired", "stale"}
        for arr in car.values():
            assert len(arr) == len(j["t"])


def test_frames_json_has_no_nan(client):
    txt = client.get(f"{BASE}/frames", params={"t0": 300, "t1": 420}).text
    assert "NaN" not in txt and "Infinity" not in txt


def test_tower_shows_out_and_lapped(client):
    rows = client.get(f"{BASE}/tower", params={"t": 490}).json()
    by = {r["driver"]: r for r in rows}
    assert [r["position"] for r in rows] == [1, 2, 3]
    assert rows[0]["driver"] == "AAA"
    assert by["CCC"]["status"] == "OUT"
    assert by["BBB"]["gap_to_leader_s"] == "+1L"
    assert by["AAA"]["status"] == "RUN"
    assert by["AAA"]["stops"] == 0 and by["BBB"]["stops"] == 1


def test_tower_midrace_gaps_and_pit(client):
    rows = client.get(f"{BASE}/tower", params={"t": 340}).json()
    by = {r["driver"]: r for r in rows}
    assert by["BBB"]["status"] == "PIT"
    assert by["AAA"]["gap_to_leader_s"] == 0
    # AAA crossed lap 4 at 340, CCC lap 3 at 295, BBB lap 3 at 335 (AAA lap 3: 280)
    # CCC retired at 325 (further round than BBB on track): retired cars rank below running ones
    assert [r["driver"] for r in rows] == ["AAA", "BBB", "CCC"]
    assert by["CCC"]["status"] == "OUT"
    assert by["BBB"]["gap_to_leader_s"] == pytest.approx(55.0)
    assert by["BBB"]["interval_s"] == pytest.approx(55.0)
    early = client.get(f"{BASE}/tower", params={"t": 105}).json()
    # no one has crossed the line yet: order is by track progress (CCC's 65 s laps beat BBB's 75 s)
    assert [r["driver"] for r in early] == ["AAA", "CCC", "BBB"]
    # grid order until the leader has covered a few percent of lap 1
    grid = client.get(f"{BASE}/tower", params={"t": 100}).json()
    assert [r["driver"] for r in grid] == ["AAA", "BBB", "CCC"]


def test_timeline_contains_red_flag(client):
    j = client.get(f"{BASE}/timeline").json()
    red = [s for s in j["track_status"] if s["code"] == "5"]
    assert red and red[0]["t0"] <= 370 and red[0]["t1"] >= 400
    assert j["weather"][0]["rain"] is False
    assert j["messages"] == [{"t": 370.0, "text": "RED FLAG"}]


def test_unknown_race_404(client):
    assert client.get("/api/races/1999/1").status_code == 404
    assert client.get("/api/races/1999/1/timeline").status_code == 404
    assert client.get("/api/races/1999/1/tower", params={"t": 1}).status_code == 404


def test_tower_same_lap_gap_and_interval(client):
    # t=300: AAA crossed lap 3 at 280, CCC at 295, BBB crossed lap 2 at 250
    rows = client.get(f"{BASE}/tower", params={"t": 300}).json()
    by = {r["driver"]: r for r in rows}
    assert [r["driver"] for r in rows] == ["AAA", "CCC", "BBB"]
    assert by["AAA"]["gap_to_leader_s"] == 0 and by["AAA"]["interval_s"] is None
    assert by["CCC"]["gap_to_leader_s"] == pytest.approx(15.0)
    assert by["CCC"]["interval_s"] == pytest.approx(15.0)
    assert by["BBB"]["gap_to_leader_s"] == pytest.approx(30.0)
    assert by["BBB"]["interval_s"] == pytest.approx(20.0)


def test_tower_lapped_string_and_out(client):
    by = {r["driver"]: r for r in client.get(f"{BASE}/tower", params={"t": 480}).json()}
    assert by["BBB"]["gap_to_leader_s"] == "+1L"
    assert by["CCC"]["status"] == "OUT"


def test_tower_empty_laps_returns_empty(tmp_path, monkeypatch):
    from boxbox.data import store

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    build_race(key)
    lf = store.read_table(key, "laps_flagged")
    store.write_table(key, "laps_flagged", lf.iloc[0:0])
    c = TestClient(create_app())
    r = c.get(f"{BASE}/tower", params={"t": 200})
    assert r.status_code == 200 and r.json() == []
    assert c.get(f"{BASE}/timeline").json()["laps"] == []


def test_cors_allows_viewer_origin(client):
    r = client.get("/api/races", headers={"Origin": "http://localhost:5173"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    r = client.get("/api/races", headers={"Origin": "http://127.0.0.1:5173"})
    assert r.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"


def test_frames_nan_window_is_422(client):
    assert client.get(f"{BASE}/frames", params={"t0": "nan", "t1": 10}).status_code == 422
    assert client.get(f"{BASE}/frames", params={"t0": 1, "t1": "nan"}).status_code == 422


def test_rebuild_is_picked_up(client, tmp_path):
    import os

    from boxbox.data import store

    assert client.get(f"{BASE}/timeline").json()["track_status"][-1]["code"] == "1"
    p = store.race_dir(make_key()) / "frames.parquet"
    st = os.stat(p)
    os.utime(p, (st.st_atime, st.st_mtime + 10))
    ts = store.read_table(make_key(), "track_status")
    ts.loc[ts.index[-1], "code"] = "2"
    store.write_table(make_key(), "track_status", ts)
    os.utime(p, (st.st_atime, st.st_mtime + 10))
    assert client.get(f"{BASE}/timeline").json()["track_status"][-1]["code"] == "2"


def make_key():
    from boxbox.data.store import RaceKey

    return RaceKey(2024, 1)


def test_tower_fast_on_large_race(tmp_path, monkeypatch):
    import time

    import numpy as np
    import pandas as pd

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    from boxbox.data import store

    key = make_key()
    drivers = [f"D{i:02d}" for i in range(20)]
    n = 30_000
    t = np.arange(n) / 4.0
    frames = pd.concat([
        pd.DataFrame({
            "t": t, "driver": d, "lap": 1 + (t // 90).astype(int), "dist_m": 0.0, "angle": 0.0,
            "x": 0.0, "y": 0.0, "in_pit": False, "laps_down": 0, "retired": False,
            "stale": False,
        }) for d in drivers
    ], ignore_index=True)
    rows = []
    for i, d in enumerate(drivers):
        for lap in range(1, 83):
            rows.append({
                "driver": d, "lap": lap, "compound": "SOFT", "tyre_age": lap, "stint": 1,
                "pit_in": lap % 30 == 0, "pit_out": False,
                "pit_in_t": (lap - 1) * 90.0 + 85 if lap % 30 == 0 else np.nan,
                "pit_out_t": np.nan, "lap_start_t": (lap - 1) * 90.0 + i * 0.1,
                "lap_end_t": lap * 90.0 + i * 0.1,
            })
    store.write_table(key, "frames", frames)
    store.write_table(key, "laps_flagged", pd.DataFrame(rows))
    store.write_table(key, "results", pd.DataFrame({"driver": drivers, "grid": range(1, 21)}))
    store.write_json(key, "meta", {"name": "Big", "total_laps": 82, "drivers": []})
    c = TestClient(create_app())
    assert c.get(f"{BASE}/tower", params={"t": 100}).status_code == 200  # warm-up
    t0 = time.perf_counter()
    r = c.get(f"{BASE}/tower", params={"t": 3000})
    dt = time.perf_counter() - t0
    assert r.status_code == 200 and len(r.json()) == 20
    assert dt < 0.25, dt


def test_race_detail_frame_bounds(client):
    j = client.get(BASE).json()
    ts = client.get(f"{BASE}/frames", params={"t0": 0, "t1": 120}).json()["t"]
    assert j["frames_t0"] == ts[0]
    assert j["frames_t0"] <= j["frames_t1"]
    last = client.get(f"{BASE}/frames", params={"t0": j["frames_t1"] - 1, "t1": j["frames_t1"]}).json()["t"]
    assert last[-1] == j["frames_t1"]


def test_tower_lists_did_not_start_car_last_as_out(tmp_path, monkeypatch):
    from boxbox.data import store

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    build_race(key)
    res = store.read_table(key, "results")
    dns = res.iloc[[0]].copy()
    dns[["driver", "status", "position", "grid"]] = ["DDD", "DNS", float("nan"), 4.0]
    store.write_table(key, "results", pd.concat([res, dns], ignore_index=True))
    rows = TestClient(create_app()).get(f"{BASE}/tower", params={"t": 300}).json()
    assert len(rows) == 4
    assert rows[-1]["driver"] == "DDD" and rows[-1]["status"] == "OUT"
    assert rows[-1]["gap_to_leader_s"] is None


def test_tower_gaps_null_when_crossings_disagree_with_the_order(tmp_path, monkeypatch):
    from boxbox.data import store

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    build_race(key)
    lf = store.read_table(key, "laps_flagged")
    # BBB crossed the line first (158 vs 160) but AAA has since passed it on track
    lf.loc[(lf.driver == "BBB") & (lf.lap == 1), "lap_end_t"] = 158.0
    store.write_table(key, "laps_flagged", lf)
    rows = TestClient(create_app()).get(f"{BASE}/tower", params={"t": 162}).json()
    by = {r["driver"]: r for r in rows}
    assert rows[0]["driver"] == "AAA" and by["BBB"]["position"] > 1
    assert by["BBB"]["gap_to_leader_s"] is None and by["BBB"]["interval_s"] is None


def test_race_cache_is_an_lru_of_three(tmp_path, monkeypatch):
    import shutil

    from boxbox.data import store
    from boxbox.data.store import RaceKey

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    build_race(key)
    src = store.race_dir(key)
    for rnd in (2, 3, 4):
        shutil.copytree(src, store.race_dir(RaceKey(2024, rnd)))
    app = create_app()
    c = TestClient(app)
    for rnd in (1, 2, 3):
        assert c.get(f"/api/races/2024/{rnd}").status_code == 200
    assert len(app.state.race_cache) == 3
    assert c.get("/api/races/2024/1").status_code == 200  # touch 1: now most recent
    assert c.get("/api/races/2024/4").status_code == 200  # evicts 2, the least recent
    assert sorted(k.round for k in app.state.race_cache) == [1, 3, 4]


def test_timeline_has_lap_starts(client):
    laps = client.get(f"{BASE}/timeline").json()["laps"]
    assert [lap["lap"] for lap in laps] == [1, 2, 3, 4, 5, 6]  # synthetic race has 6 laps
    assert all(b["t"] > a["t"] for a, b in itertools.pairwise(laps))


def test_tower_rows_have_grid(client):
    rows = client.get(f"{BASE}/tower", params={"t": 50}).json()
    assert rows and all("grid" in r for r in rows)
    assert all(r["grid"] is None or isinstance(r["grid"], int) for r in rows)
