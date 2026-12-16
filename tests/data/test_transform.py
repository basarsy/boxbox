import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from boxbox.data.transform import (
    corners_frame,
    lap_trace,
    laps_frame,
    race_control_frame,
    results_frame,
    telemetry_frame,
    to_t,
    track_status_frame,
    weather_frame,
)

T0 = datetime(2024, 3, 2, 15, 0, 0, tzinfo=UTC)


def iso(t: float) -> str:
    return (T0 + timedelta(seconds=t)).isoformat()


def rc(t, category="Flag", flag=None, scope=None, sector=None, message=""):
    return {"date": iso(t), "category": category, "flag": flag, "scope": scope,
            "sector": sector, "message": message, "driver_number": None, "lap_number": 1}


def test_to_t():
    assert to_t("2024-03-02T15:01:00.500000+00:00", T0) == 60.5


def test_track_status_sequence():
    msgs = [
        rc(-100, flag="GREEN", scope="Track", message="GREEN LIGHT - PIT EXIT OPEN"),
        rc(100, flag="YELLOW", scope="Sector", sector=3, message="YELLOW IN TRACK SECTOR 3"),
        rc(120, flag="CLEAR", scope="Sector", sector=3, message="CLEAR IN TRACK SECTOR 3"),
        rc(200, category="SafetyCar", message="SAFETY CAR DEPLOYED"),
        rc(300, flag="GREEN", scope="Track", message="GREEN LIGHT"),
        rc(400, flag="RED", scope="Track", message="RED FLAG"),
    ]
    ts = track_status_frame(msgs, T0)
    assert list(ts.columns) == ["t", "code", "message"]
    assert ts["code"].tolist() == ["1", "2", "1", "4", "1", "5"]
    assert ts["t"].tolist() == [0.0, 100.0, 120.0, 200.0, 300.0, 400.0]


def test_track_status_vsc_and_double_yellow():
    msgs = [
        rc(10, flag="DOUBLE YELLOW", scope="Sector", sector=1),
        rc(20, flag="YELLOW", scope="Sector", sector=2),
        rc(30, flag="CLEAR", scope="Sector", sector=1),  # sector 2 still yellow
        rc(40, category="SafetyCar", message="VIRTUAL SAFETY CAR DEPLOYED"),
        rc(50, category="SafetyCar", message="VIRTUAL SAFETY CAR ENDING"),
        rc(60, flag="CLEAR", scope="Track"),
    ]
    assert track_status_frame(msgs, T0)["code"].tolist() == ["1", "2", "6", "7", "1"]


def test_track_status_vsc_short_wording_2026():
    # From 2026 race control writes "VSC DEPLOYED" / "VSC ENDING" instead of "VIRTUAL SAFETY CAR ..."
    msgs = [
        rc(40, category="SafetyCar", message="VSC DEPLOYED"),
        rc(50, category="SafetyCar", message="VSC ENDING"),
        rc(60, flag="CLEAR", scope="Track", message="TRACK CLEAR"),
        rc(70, category="SafetyCar", message="SAFETY CAR DEPLOYED"),
    ]
    assert track_status_frame(msgs, T0)["code"].tolist() == ["1", "6", "7", "1", "4"]


def _laps(driver, starts, durs):
    return [{"driver_number": driver, "lap_number": i + 1, "date_start": iso(s),
             "lap_duration": d, "duration_sector_1": 10.0, "duration_sector_2": 20.0,
             "duration_sector_3": 30.0, "is_pit_out_lap": False}
            for i, (s, d) in enumerate(zip(starts, durs))]


def test_laps_frame_pits_stints_status():
    starts = [0, 100, 200, 300]
    l1 = _laps(1, starts, [None, 100.0, 100.0, 100.0])
    l1[2]["is_pit_out_lap"] = True
    l2 = _laps(2, starts, [99.0, 99.0, 99.0, 99.0])
    stints = [
        {"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": 2, "compound": "SOFT", "tyre_age_at_start": 2},
        {"driver_number": 1, "stint_number": 2, "lap_start": 3, "lap_end": 4, "compound": "HARD", "tyre_age_at_start": 0},
        {"driver_number": 2, "stint_number": 1, "lap_start": 1, "lap_end": 4, "compound": "MEDIUM", "tyre_age_at_start": 0},
    ]
    pits = [{"driver_number": 1, "lap_number": 2, "date": iso(212), "lane_duration": 22.0, "pit_duration": 22.0}]
    positions = [
        {"driver_number": 1, "date": iso(-500), "position": 3},
        {"driver_number": 1, "date": iso(150), "position": 1},
        {"driver_number": 1, "date": iso(350), "position": 2},
        {"driver_number": 2, "date": iso(-500), "position": 2},
    ]
    ts = track_status_frame([rc(250, category="SafetyCar", message="SAFETY CAR DEPLOYED"),
                             rc(290, flag="GREEN", scope="Track")], T0)
    df = laps_frame(_laps_all(l1, l2), stints, pits, positions, ts, {1: "VER", 2: "HAM"}, T0, 2024)
    assert list(df.columns) == [
        "driver", "lap", "lap_time_s", "s1_s", "s2_s", "s3_s", "compound", "tyre_age", "stint",
        "pit_in", "pit_out", "pit_in_t", "pit_out_t", "pit_exit_t", "track_status", "position",
        "lap_start_t", "lap_end_t", "era"]
    a = df[df.driver == "VER"].reset_index(drop=True)
    assert len(df) == 8 and set(df.driver) == {"VER", "HAM"}
    assert a["lap_end_t"][0] == 100.0 and math.isnan(a["lap_time_s"][0])  # next lap's start
    assert a["pit_in"].tolist() == [False, True, False, False]
    assert a["pit_in_t"][1] == 190.0 and math.isnan(a["pit_in_t"][0])
    assert a["pit_out"].tolist() == [False, False, True, False]
    assert a["pit_out_t"][2] == 212.0
    assert a["tyre_age"].tolist() == [2, 3, 0, 1] and a["stint"].tolist() == [1, 1, 2, 2]
    assert a["compound"].tolist() == ["SOFT", "SOFT", "HARD", "HARD"]
    assert "4" in a["track_status"][2] and a["track_status"][0] == "1"
    assert a["track_status"][2] == "14"
    assert a["position"].tolist()[1:] == [1.0, 1.0, 2.0] and a["position"][0] == 3.0
    assert (df["era"] == "2022_2025").all()


def _laps_all(a, b):
    return a + b


def _series(t0s, f):
    return [f(t) for t in t0s]


def test_telemetry_distance_integrates_speed():
    ts = np.arange(0, 20.01, 0.25)
    car = [{"date": iso(float(t)), "speed": 360, "throttle": 100, "brake": 0, "drs": 0} for t in ts]
    loc = [{"date": iso(float(t) + 0.05), "x": float(t), "y": 0.0} for t in ts]
    laps_df = pd.DataFrame({"driver": ["VER", "VER"], "lap": [1, 2],
                            "lap_start_t": [0.0, 10.0], "lap_end_t": [10.0, 20.0]})
    df = telemetry_frame(car, loc, laps_df, "VER", T0)
    assert list(df.columns) == ["driver", "lap", "t", "dist_m", "x", "y", "speed", "throttle", "brake", "drs"]
    l1, l2 = df[df.lap == 1], df[df.lap == 2]
    assert abs(l1["dist_m"].iloc[-1] - 1000) < 1 and l1["dist_m"].iloc[0] == 0
    assert l2["dist_m"].iloc[0] == 0 and abs(l2["dist_m"].iloc[-1] - 1000) < 1
    assert df["lap"].isin([1, 2]).all() and df["speed"].eq(360).all()


def test_telemetry_distance_covers_full_lap_when_samples_misaligned():
    ts = np.arange(0.37, 20.5, 0.25)  # first sample 0.37 s after the line, last 0.12 s before lap end
    car = [{"date": iso(float(t)), "speed": 360, "throttle": 0, "brake": 0, "drs": 0} for t in ts]
    loc = [{"date": iso(float(t)), "x": float(t) * 100, "y": 0.0} for t in ts]
    laps_df = pd.DataFrame({"driver": ["VER", "VER"], "lap": [1, 2],
                            "lap_start_t": [0.0, 10.0], "lap_end_t": [10.0, 20.0]})
    df = telemetry_frame(car, loc, laps_df, "VER", T0)
    for lap in (1, 2):
        g = df[df.lap == lap]
        assert g["dist_m"].iloc[0] == 0 and abs(g["dist_m"].iloc[-1] - 1000) < 1
        assert g["t"].iloc[0] == (lap - 1) * 10 and g["t"].iloc[-1] == lap * 10
    # interpolated line-crossing position
    assert abs(df[df.lap == 2]["x"].iloc[0] - 1000) < 1e-6


def test_laps_frame_lap1_start_fallback():
    base = _laps(1, [0, 100, 200], [95.0, 100.0, 100.0]) + _laps(2, [0, 100, 200], [96.0, 100.0, 100.0])
    base[0]["date_start"] = None  # driver 1: lap 2 start - lap 1 duration = 5
    ts = track_status_frame([], T0)
    df = laps_frame(base, [], [], [], ts, {1: "VER", 2: "HAM"}, T0, 2024)
    assert df[(df.driver == "VER") & (df.lap == 1)]["lap_start_t"].iloc[0] == 5.0
    base[0]["lap_duration"] = None  # no duration: fall back to the race start seen on other cars
    df = laps_frame(base, [], [], [], ts, {1: "VER", 2: "HAM"}, T0, 2024)
    assert df[(df.driver == "VER") & (df.lap == 1)]["lap_start_t"].iloc[0] == 0.0


def test_laps_frame_stint_with_missing_lap_end():
    laps = _laps(1, [0, 100], [90.0, 90.0])
    stints = [{"driver_number": 1, "stint_number": 1, "lap_start": 1, "lap_end": None,
               "compound": "SOFT", "tyre_age_at_start": 0}]
    df = laps_frame(laps, stints, [], [], track_status_frame([], T0), {1: "VER"}, T0, 2024)
    assert df["compound"].tolist() == ["SOFT", "SOFT"] and df["tyre_age"].tolist() == [0, 1]


def test_telemetry_drops_rows_outside_laps():
    car = [{"date": iso(t), "speed": 100, "throttle": 0, "brake": 0, "drs": 0} for t in (-5.0, 1.0, 2.0, 50.0)]
    loc = [{"date": iso(t), "x": 0.0, "y": 0.0} for t in (-5.0, 1.0, 2.0, 50.0)]
    laps_df = pd.DataFrame({"driver": ["VER"], "lap": [1], "lap_start_t": [0.0], "lap_end_t": [10.0]})
    # only the in-lap samples plus the interpolated line crossing at the start (the end has a >2 s gap)
    assert telemetry_frame(car, loc, laps_df, "VER", T0)["t"].tolist() == [0.0, 1.0, 2.0]


def test_lap_trace():
    car = [{"date": iso(100 + t), "speed": 180, "throttle": 0, "brake": 0, "drs": 0} for t in np.arange(0, 11, 0.25)]
    loc = [{"date": iso(100 + t), "x": t, "y": 1.0} for t in np.arange(0, 11, 0.25)]
    tr = lap_trace(car, loc, {"date_start": iso(100), "lap_duration": 10.0}, T0)
    assert list(tr.columns) == ["dist_m", "t", "x", "y"]
    assert tr["t"].iloc[0] == 0 and tr["dist_m"].iloc[0] == 0
    assert abs(tr["dist_m"].iloc[-1] - 500) < 1 and tr["t"].iloc[-1] == 10.0


def test_results_status_mapping():
    sr = [
        {"position": 1, "driver_number": 1, "dnf": False, "dns": False, "dsq": False, "gap_to_leader": 0},
        {"position": 2, "driver_number": 2, "dnf": False, "dns": False, "dsq": False, "gap_to_leader": "+1 LAP"},
        {"position": 3, "driver_number": 3, "dnf": True, "dns": False, "dsq": False, "gap_to_leader": None},
        {"position": 4, "driver_number": 4, "dnf": False, "dns": True, "dsq": False, "gap_to_leader": None},
        {"position": 5, "driver_number": 5, "dnf": False, "dns": False, "dsq": True, "gap_to_leader": None},
    ]
    drivers = [{"driver_number": n, "name_acronym": c, "team_name": "T", "team_colour": col}
               for n, c, col in [(1, "VER", "3671c6"), (2, "HAM", ""), (3, "A", None), (4, "B", "ffffff"), (5, "C", "000000")]]
    grid = [{"driver_number": 1, "position": 2}]
    r = results_frame(sr, drivers, grid=grid)
    assert list(r.columns) == ["driver", "number", "team", "team_color", "status", "position", "grid"]
    assert r["status"].tolist() == ["Finished", "+1 Lap", "DNF", "DNS", "DSQ"]
    assert r["team_color"].tolist()[:3] == ["#3671c6", "#888888", "#888888"]
    assert r["number"].tolist()[0] == "1" and r["grid"][0] == 2.0 and math.isnan(r["grid"][1])


def test_results_fallback_to_positions():
    pos = [{"driver_number": 1, "date": iso(1), "position": 2}, {"driver_number": 1, "date": iso(5), "position": 1},
           {"driver_number": 2, "date": iso(2), "position": 2}]
    drivers = [{"driver_number": n, "name_acronym": c, "team_name": "T", "team_colour": "ffffff"} for n, c in [(1, "VER"), (2, "HAM")]]
    r = results_frame([], drivers, positions=pos)
    assert r["driver"].tolist() == ["VER", "HAM"] and (r["status"] == "Finished").all()


def test_weather_and_race_control():
    w = weather_frame([{"date": iso(60), "air_temperature": 20.0, "track_temperature": 30.0,
                        "humidity": 50.0, "rainfall": 1, "wind_speed": 2.0}], T0)
    assert list(w.columns) == ["t", "air_c", "track_c", "humidity", "rain", "wind_speed"]
    assert w["t"][0] == 60.0 and bool(w["rain"][0]) is True
    r = race_control_frame([rc(5, message="HELLO", category="Other")], T0)
    assert list(r.columns) == ["t", "category", "text"] and r["text"][0] == "HELLO" and r["t"][0] == 5.0


def test_corners_projected_onto_reference_path():
    n = 400
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = 1000.0
    x, y = R * np.cos(ang), R * np.sin(ang)
    d = R * ang
    L = 2 * np.pi * R
    corners = [{"number": i + 1, "letter": "", "trackPosition": {"x": R * 1.05 * math.cos(a), "y": R * 1.05 * math.sin(a)}}
               for i, a in enumerate(np.radians([270, 0, 90, 180]))]
    corners[1]["letter"] = "A"
    df = corners_frame({"corners": corners}, x, y, d)
    assert list(df.columns) == ["number", "letter", "dist_m"]
    assert df["number"].tolist() == [1, 2, 3, 4] and df["letter"].tolist() == ["", "A", "", ""]
    assert np.allclose(df["dist_m"], [0.75 * L, 0, 0.25 * L, 0.5 * L], atol=L * 0.01)


def test_pit_record_date_is_the_exit_and_entry_is_date_minus_lane_duration():
    # OpenF1 stamps the pit record at the exit; the lap-1 in-lap ends at 100 inside the lane
    l1 = _laps(1, [0, 100, 200], [100.0, 100.0, 100.0])
    l1[1]["is_pit_out_lap"] = True
    pits = [{"driver_number": 1, "lap_number": 1, "date": iso(130), "lane_duration": 28.0,
             "pit_duration": 99.0}]
    df = laps_frame(l1, [], pits, [], track_status_frame([], T0), {1: "VER"}, T0, 2024)
    assert df["pit_in_t"][0] == 102.0 and df["pit_out_t"][1] == 130.0
    # older records carry only pit_duration
    pits[0].pop("lane_duration")
    df = laps_frame(l1, [], pits, [], track_status_frame([], T0), {1: "VER"}, T0, 2024)
    assert df["pit_in_t"][0] == 31.0


def test_pit_lap_number_is_corrected_by_time_when_openf1_stamps_a_wrong_lap():
    # 2026 round 1 quirk: a stop at ~t=250 (lap 3) carries lap_number 46
    l1 = _laps(1, [0, 100, 200, 300], [100.0] * 4)
    l1[3]["is_pit_out_lap"] = True
    bad = [{"driver_number": 1, "lap_number": 46, "date": iso(305), "lane_duration": 60.0}]
    df = laps_frame(l1, [], bad, [], track_status_frame([], T0), {1: "VER"}, T0, 2026)
    assert df["pit_in"].tolist() == [False, False, True, False]
    assert df["pit_in_t"][2] == 245.0 and df["pit_out_t"][3] == 305.0
    # a plausible stated lap is left alone, including an entry just after the line
    ok = [{"driver_number": 1, "lap_number": 1, "date": iso(130), "lane_duration": 28.0}]
    df = laps_frame(l1, [], ok, [], track_status_frame([], T0), {1: "VER"}, T0, 2024)
    assert df["pit_in"].tolist() == [True, False, False, False]


def _stop_laps():
    # lap 2 runs 100-200 and is the in-lap; a 2026-style stamp lags the real exit by 15 s
    l1 = _laps(1, [0, 100, 200, 300], [100.0] * 4)
    l1[2]["is_pit_out_lap"] = True
    return l1


def test_lagged_stamp_landing_early_in_the_next_lap_still_resolves_to_the_in_lap():
    # real entry ~190, lane 18 s, exit ~208; stamp lags 15 s -> date 223, date - lane = 205 (lap 3)
    bad = [{"driver_number": 1, "lap_number": 46, "date": iso(223), "lane_duration": 18.0}]
    df = laps_frame(_stop_laps(), [], bad, [], track_status_frame([], T0), {1: "VER"}, T0, 2026)
    assert df["pit_in"].tolist() == [False, True, False, False]
    assert df["pit_exit_t"][1] == 223.0 and df["pit_out_t"][2] == 223.0
    # and a correctly stated in-lap with the same lag is kept
    good = [{"driver_number": 1, "lap_number": 2, "date": iso(223), "lane_duration": 18.0}]
    df = laps_frame(_stop_laps(), [], good, [], track_status_frame([], T0), {1: "VER"}, T0, 2026)
    assert df["pit_in"].tolist() == [False, True, False, False]


def test_missing_lane_duration_uses_race_median():
    pits = [{"driver_number": 1, "lap_number": 1, "date": iso(130), "lane_duration": 28.0},
            {"driver_number": 1, "lap_number": 3, "date": iso(330), "lane_duration": None, "pit_duration": None}]
    df = laps_frame(_laps(1, [0, 100, 200, 300], [100.0] * 4), [], pits, [], track_status_frame([], T0),
                    {1: "VER"}, T0, 2024)
    assert df["pit_in_t"][2] == 330.0 - 28.0  # median of the one known lane time, not zero length


def test_renumbered_pit_record_does_not_overwrite_the_one_stamped_there():
    pits = [{"driver_number": 1, "lap_number": 2, "date": iso(210), "lane_duration": 18.0},
            {"driver_number": 1, "lap_number": 46, "date": iso(215), "lane_duration": 20.0}]
    df = laps_frame(_stop_laps(), [], pits, [], track_status_frame([], T0), {1: "VER"}, T0, 2026)
    assert df["pit_exit_t"][1] == 210.0 and df["pit_in_t"][1] == 192.0


def test_warn_when_driver_has_laps_but_no_telemetry(caplog):
    import logging

    import pandas as pd

    from boxbox.data.ingest import warn_missing_telemetry
    from boxbox.data.store import RaceKey

    laps = pd.DataFrame({"driver": ["AAA", "AAA", "BBB"], "lap": [1, 2, 1],
                         "lap_start_t": [0.0, 60.0, 0.0], "lap_end_t": [60.0, 120.0, 61.0]})
    tel = pd.DataFrame({"driver": ["AAA"], "lap": [1]})
    with caplog.at_level(logging.WARNING, logger="boxbox"):
        warn_missing_telemetry(RaceKey(2024, 7), laps, tel)
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert "BBB" in msg and "2024" in msg and "AAA" not in msg


def test_results_non_numeric_grid_position_is_nan():
    # OpenF1 reports a driver who retired in qualifying with position "RT"
    sr = [{"position": 1, "driver_number": 6, "dnf": False, "dns": False, "dsq": False, "gap_to_leader": 0}]
    drivers = [{"driver_number": 6, "name_acronym": "HAD", "team_name": "T", "team_colour": "ffffff"}]
    r = results_frame(sr, drivers, grid=[{"driver_number": 6, "position": "RT"}])
    assert math.isnan(r["grid"][0])
