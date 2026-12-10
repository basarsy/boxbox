"""Synthetic 3-car, 6-lap race on a 1000 m circle, written into a store.

Timeline (session seconds; every car starts at t=100):
  * AAA: 60 s laps (leader, finishes lap 6 at t=490 including the stop).
  * BBB: 75 s laps, pits at the end of lap 3 (pit_in_t=330, pit_out_t=355),
    finishes one lap down (5 laps).
  * CCC: 65 s laps, 1.5 s telemetry gap on lap 2, retires on lap 4 (t=325).
  * Red flag: no telemetry for any car in (370, 400); cars are stationary, track_status
    rows "5" at 370 and "1" at 400.
"""

import os
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from boxbox.data import store
from boxbox.data.store import RaceKey

KEY = RaceKey(2024, 1)
LENGTH = 1000.0
T0 = 100.0
RF_START, RF_END = 370.0, 400.0
CCC_GAP = (190.0, 191.2)
CCC_RETIRE_T = 325.0
PIT_IN_T, PIT_OUT_T = 330.0, 355.0
POLE_S = 55.0

# driving-time lap durations (the red flag stop is added on top, not in these)
LAP_TIMES = {
    "AAA": [60.0] * 6,
    "BBB": [75.0, 75.0, 85.0, 95.0, 75.0],
    "CCC": [65.0] * 4,  # lap 4 is never completed
}
OFFSET = {"AAA": 0.0, "BBB": 0.07, "CCC": 0.13}
TEAM = {
    "AAA": (1, "Alpha", "112233"),
    "BBB": (2, "Beta", "445566"),
    "CCC": (3, "Gamma", "778899"),
}
# per-lap telemetry distance (m), (driver, lap) -> D; default LENGTH. Real laps differ.
LAP_DIST = {("AAA", 2): 1030.0, ("AAA", 4): 970.0, ("BBB", 2): 1030.0}
STATUS = {"AAA": "Finished", "BBB": "+1 Lap", "CCC": "Retired"}


def _abs(tau):
    """Driving time (since T0) -> session time, inserting the red flag stop."""
    tau = np.asarray(tau, dtype=float)
    return T0 + tau + np.where(tau > RF_START - T0, RF_END - RF_START, 0.0)


def _driving(t):
    t = np.asarray(t, dtype=float)
    return t - T0 - np.clip(t - RF_START, 0.0, RF_END - RF_START)


def _car(code: str):
    lts = LAP_TIMES[code]
    bounds = np.concatenate([[0.0], np.cumsum(lts)])  # driving-time lap boundaries
    abs_b = _abs(bounds)
    end_abs = CCC_RETIRE_T if code == "CCC" else abs_b[-1]
    ts = np.arange(T0 + OFFSET[code], end_abs, 0.25)
    ts = ts[~((ts > RF_START) & (ts < RF_END))]
    if code == "CCC":
        ts = ts[~((ts > CCC_GAP[0]) & (ts < CCC_GAP[1]))]
    tau = _driving(ts)
    k = np.minimum(np.searchsorted(bounds, tau, side="right") - 1, len(lts) - 1)
    lap_dur = np.diff(bounds)[k]
    d_lap = np.array([LAP_DIST.get((code, i + 1), LENGTH) for i in range(len(lts))])[k]
    frac = (tau - bounds[k]) / lap_dur
    dist = d_lap * frac
    r = LENGTH / (2 * np.pi)
    ang = 2 * np.pi * frac
    speed = d_lap / lap_dur * 3.6
    tel = pd.DataFrame({
        "driver": code,
        "lap": (k + 1).astype(int),
        "t": ts,
        "dist_m": dist,
        "x": r * np.cos(ang) * 10.0,  # OpenF1 decimetres
        "y": r * np.sin(ang) * 10.0,
        "speed": speed,
        "throttle": 100.0,
        "brake": False,
        "drs": 0,
    })
    rows = []
    for i in range(len(lts)):
        s, e = float(abs_b[i]), float(abs_b[i + 1])
        if code == "CCC" and i == 3:  # lap 4 started, never completed
            rows.append({
                "driver": code, "lap": 4, "lap_time_s": np.nan,
                "s1_s": np.nan, "s2_s": np.nan, "s3_s": np.nan,
                "compound": "MEDIUM", "tyre_age": 3, "stint": 1, "pit_in": False,
                "pit_out": False, "pit_in_t": np.nan, "pit_out_t": np.nan,
                "track_status": "1", "position": 3, "lap_start_t": s, "lap_end_t": np.nan,
                "era": "2022_2025",
            })
            continue
        red = s < RF_END and e > RF_START
        bbb = code == "BBB"
        rows.append({
            "driver": code, "lap": i + 1, "lap_time_s": e - s,
            "s1_s": np.nan, "s2_s": np.nan, "s3_s": np.nan,
            "compound": "MEDIUM", "tyre_age": i, "stint": 2 if bbb and i >= 3 else 1,
            "pit_in": bbb and i == 2, "pit_out": bbb and i == 3,
            "pit_in_t": PIT_IN_T if bbb and i == 2 else np.nan,
            "pit_out_t": PIT_OUT_T if bbb and i == 3 else np.nan,
            "track_status": "15" if red else "1",
            "position": TEAM[code][0], "lap_start_t": s, "lap_end_t": e,
            "era": "2022_2025",
        })
    return tel, pd.DataFrame(rows)


def make_synthetic_race(root: Path) -> RaceKey:
    parts = [_car(c) for c in LAP_TIMES]
    tel = pd.concat([p[0] for p in parts], ignore_index=True)
    laps = pd.concat([p[1] for p in parts], ignore_index=True)
    results = pd.DataFrame([
        {"driver": c, "number": TEAM[c][0], "team": TEAM[c][1], "team_color": TEAM[c][2],
         "status": STATUS[c], "position": TEAM[c][0], "grid": TEAM[c][0]}
        for c in LAP_TIMES
    ])
    d = np.linspace(0.0, LENGTH, 101)
    quali_ref = pd.DataFrame({"dist_m": d, "t": POLE_S * d / LENGTH})
    corners = pd.DataFrame({"number": [1, 2], "letter": ["", ""], "dist_m": [250.0, 750.0]})
    track_status = pd.DataFrame({
        "t": [0.0, RF_START, RF_END], "code": ["1", "5", "1"],
        "message": ["GREEN", "RED", "GREEN"],
    })
    weather = pd.DataFrame({
        "t": [0.0], "air_c": [25.0], "track_c": [35.0], "humidity": [50.0],
        "rain": [False], "wind_speed": [1.0],
    })
    race_control = pd.DataFrame({
        "t": [RF_START], "category": ["Flag"], "text": ["RED FLAG"],
    })
    with mock.patch.dict(os.environ, {"BOXBOX_DATA": str(root)}):
        for name, df in [
            ("laps", laps), ("telemetry", tel), ("results", results),
            ("track_status", track_status), ("weather", weather),
            ("race_control", race_control), ("corners", corners), ("quali_ref", quali_ref),
        ]:
            store.write_table(KEY, name, df)
        store.write_json(KEY, "meta", {
            "name": "Synthetic GP", "total_laps": 6,
            "drivers": [{"code": c, "number": TEAM[c][0], "team": TEAM[c][1], "color": TEAM[c][2]}
                        for c in LAP_TIMES],
        })
    return KEY
