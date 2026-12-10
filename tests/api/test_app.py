import math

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
    assert client.get(f"{BASE}/frames", params={"t0": 100, "t1": 221}).status_code == 422
    assert client.get(f"{BASE}/frames", params={"t0": 100, "t1": 220}).status_code == 200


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
    assert isinstance(by["BBB"]["gap_to_leader_s"], (int, float, str))
    early = client.get(f"{BASE}/tower", params={"t": 105}).json()
    assert [r["driver"] for r in early] == ["AAA", "BBB", "CCC"]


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
