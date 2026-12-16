from datetime import UTC, datetime, timedelta

import pandas as pd

from boxbox.data import store
from boxbox.data.ingest import refresh_track_status
from boxbox.data.store import RaceKey

T0 = datetime(2026, 5, 3, 15, 0, 0, tzinfo=UTC)


def iso(t: float) -> str:
    return (T0 + timedelta(seconds=t)).isoformat()


class FakeClient:
    """Answers only what refresh_track_status may ask for: the session lookup and race control."""

    def __init__(self, race_control):
        self.race_control = race_control
        self.calls = []

    def get(self, endpoint, params):
        self.calls.append(endpoint)
        if endpoint == "meetings":
            return [{"meeting_key": 1, "meeting_name": "Test GP", "date_start": iso(0)}]
        if endpoint == "sessions":
            return [{"session_name": "Race", "session_key": 9, "date_start": iso(0), "meeting_key": 1}]
        if endpoint == "race_control":
            return self.race_control
        raise AssertionError(f"unexpected endpoint {endpoint}")


def rc(t, message, category="SafetyCar", flag=None, scope=None):
    return {"date": iso(t), "category": category, "flag": flag, "scope": scope, "sector": None,
            "message": message, "driver_number": None, "lap_number": 1}


def test_refresh_rebuilds_status_and_lap_codes_without_touching_other_tables(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = RaceKey(2026, 1)
    laps = pd.DataFrame({
        "driver": ["AAA", "AAA", "AAA"], "lap": [1, 2, 3], "lap_time_s": [90.0, 120.0, 90.0],
        "lap_start_t": [0.0, 90.0, 210.0], "lap_end_t": [90.0, 210.0, 300.0], "track_status": ["1", "1", "1"],
    })
    store.write_table(key, "laps", laps)
    store.write_table(key, "track_status", pd.DataFrame({"t": [0.0], "code": ["1"], "message": ["GREEN"]}))
    store.write_table(key, "telemetry", pd.DataFrame({"x": [1.0]}))
    client = FakeClient([
        rc(100, "VSC DEPLOYED"),
        rc(150, "VSC ENDING"),
        rc(160, "TRACK CLEAR", category="Flag", flag="CLEAR", scope="Track"),
    ])

    assert refresh_track_status(key, client) is True

    ts = store.read_table(key, "track_status")
    assert ts["code"].tolist() == ["1", "6", "7", "1"]
    assert store.read_table(key, "laps")["track_status"].tolist() == ["1", "167", "1"]
    assert store.read_table(key, "race_control")["text"].tolist() == ["VSC DEPLOYED", "VSC ENDING", "TRACK CLEAR"]
    assert store.read_table(key, "telemetry")["x"].tolist() == [1.0]
    assert set(client.calls) == {"meetings", "sessions", "race_control"}


def test_refresh_reports_no_change_when_status_is_already_right(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = RaceKey(2026, 1)
    store.write_table(key, "laps", pd.DataFrame({
        "driver": ["AAA"], "lap": [1], "lap_time_s": [90.0], "lap_start_t": [0.0], "lap_end_t": [90.0],
        "track_status": ["1"],
    }))
    store.write_table(key, "track_status", pd.DataFrame({"t": [0.0], "code": ["1"], "message": ["GREEN"]}))
    assert refresh_track_status(key, FakeClient([])) is False


def test_cli_refresh_status_refreshes_and_rebuilds_each_stored_race_of_the_season(monkeypatch, capsys):
    from boxbox import cli

    a, b, other = RaceKey(2026, 1), RaceKey(2026, 2), RaceKey(2025, 1)
    monkeypatch.setattr(cli, "list_races", lambda: [other, a, b])
    monkeypatch.setattr(cli, "refresh_track_status", lambda key, client=None: key == a)
    built = []
    monkeypatch.setattr(cli, "build_race", built.append)

    cli.main(["refresh-status", "--season", "2026"])

    assert built == [a]  # only the race whose status changed is rebuilt
    out = capsys.readouterr().out
    assert "CHANGED 2026/1" in out and "UNCHANGED 2026/2" in out and "2025/1" not in out
