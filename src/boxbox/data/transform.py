"""Pure transforms from OpenF1 record lists to the boxbox store schemas.

All "t" values are seconds since the race session's date_start (t0, tz-aware UTC).
"""
import logging
import re
from datetime import datetime

import numpy as np
import pandas as pd

from boxbox.data.era import era_for_season

log = logging.getLogger("boxbox")


def to_t(iso: str, t0: datetime) -> float:
    return (datetime.fromisoformat(iso) - t0).total_seconds()


def _ts(series: pd.Series, t0: datetime) -> pd.Series:
    dt = pd.to_datetime(series, format="ISO8601", utc=True)
    return (dt - pd.Timestamp(t0)).dt.total_seconds().astype(float)


def _num(x) -> float:
    """float(x), or NaN for missing/non-numeric values (OpenF1 uses e.g. "RT" for a retired qualifier)."""
    try:
        return np.nan if x is None else float(x)
    except (TypeError, ValueError):
        return np.nan


# ---------------------------------------------------------------- track status

def track_status_frame(race_control: list[dict], t0: datetime) -> pd.DataFrame:
    rows = [(0.0, "1", "GREEN")]
    yellow: set = set()
    mode: str | None = None  # "4" SC, "6" VSC, "7" VSC ending, "5" red

    def code() -> str:
        if mode:
            return mode
        return "2" if yellow else "1"

    cur = "1"
    for m in sorted(race_control, key=lambda r: r["date"]):
        t = to_t(m["date"], t0)
        if t < 0:
            continue
        flag = (m.get("flag") or "").upper()
        scope = (m.get("scope") or "").lower()
        msg = (m.get("message") or "").upper()
        if m.get("category") == "SafetyCar" or "SAFETY CAR" in msg:
            # 2023-2025 write "VIRTUAL SAFETY CAR ...", 2026 writes "VSC ..."
            if "VIRTUAL SAFETY CAR DEPLOYED" in msg or "VSC DEPLOYED" in msg:
                mode = "6"
            elif "VIRTUAL SAFETY CAR ENDING" in msg or "VSC ENDING" in msg:
                mode = "7"
            elif "SAFETY CAR DEPLOYED" in msg:
                mode = "4"
        elif flag == "RED":
            mode = "5"
        elif flag in ("GREEN", "CLEAR") and scope == "track":
            mode, yellow = None, set()
        elif flag in ("YELLOW", "DOUBLE YELLOW") and scope == "sector":
            yellow.add(m.get("sector"))
        elif flag == "CLEAR" and scope == "sector":
            yellow.discard(m.get("sector"))
        new = code()
        if new != cur:
            rows.append((t, new, m.get("message") or ""))
            cur = new
    return pd.DataFrame(rows, columns=["t", "code", "message"])


# ----------------------------------------------------------------------- laps

def _status_during(ts: pd.DataFrame, start: float, end: float) -> str:
    if np.isnan(start):
        return ""
    t, c = ts["t"].to_numpy(), ts["code"].tolist()
    i = int(np.searchsorted(t, start, side="right")) - 1
    seen = [c[max(i, 0)]]
    stop = end if not np.isnan(end) else start
    for j in range(i + 1, len(t)):
        if t[j] > stop:
            break
        if c[j] not in seen:
            seen.append(c[j])
    return "".join(seen)


LAP_COLS = ["driver", "lap", "lap_time_s", "s1_s", "s2_s", "s3_s", "compound", "tyre_age", "stint",
            "pit_in", "pit_out", "pit_in_t", "pit_out_t", "pit_exit_t", "track_status", "position",
            "lap_start_t", "lap_end_t", "era"]


DEFAULT_LANE_S = 22.0
PIT_LAG_MAX_S = 40.0  # OpenF1 pit stamps can lag the real exit by tens of seconds (2026: median ~15 s)


def _lane_s(pit: dict) -> float | None:
    lane = pit.get("lane_duration")
    if lane is None:
        lane = pit.get("pit_duration")
    return None if lane is None else float(lane)


def _pit_in_t(pit: dict, t0) -> float:
    """OpenF1 stamps a pit record with the moment the car leaves the pit lane; the
    entry is that minus the time spent in the lane (checked against GPS: entry within
    0.5 s on 2024 data, exit stamp ~3 s before the car rejoins the racing line)."""
    return to_t(pit["date"], t0) - float(_lane_s(pit) or 0.0)


def _resolve_pit_laps(pits: list[dict], laps: list[dict], t0) -> list[dict]:
    """Normalise pit records: fill a missing lane time with the race median (a zero-length
    window would be wrong) and re-number records whose ``lap_number`` cannot be right.

    OpenF1 sometimes stamps the wrong ``lap_number`` (2026 round 1: five first stops at about
    t=1200 s say lap 46) and 2026 stamps lag the real exit by up to ~40 s. The in-lap is
    the lap whose line crossing falls inside the stop, which is the lane window
    ``[date - lane - lag, date]``; when several fit, the one nearest the median lag.
    A re-numbered record never replaces one that already holds that (driver, lap).
    """
    lanes = [x for x in (_lane_s(p) for p in pits) if x is not None]
    median_lane = float(np.median(lanes)) if lanes else DEFAULT_LANE_S
    ends: dict[int, list[tuple[float, int]]] = {}
    by: dict[int, list[tuple[float, int]]] = {}
    for r in laps:
        if r.get("date_start"):
            by.setdefault(r["driver_number"], []).append((to_t(r["date_start"], t0), int(r["lap_number"])))
    for n, v in by.items():
        v.sort()
        ends[n] = [(v[i + 1][0] if i + 1 < len(v) else v[i][0] + 100.0, v[i][1]) for i in range(len(v))]
    out: list[dict] = []
    taken: dict[tuple[int, int], int] = {}
    for p in pits:
        p = dict(p)
        if _lane_s(p) is None:
            log.warning("pit record without lane duration (driver %s lap %s): using race median %.1fs",
                        p.get("driver_number"), p.get("lap_number"), median_lane)
            p["lane_duration"] = median_lane
        renumbered = False
        if p["driver_number"] in ends and p.get("date"):
            date = to_t(p["date"], t0)
            lane = float(_lane_s(p))
            lo = date - lane - PIT_LAG_MAX_S

            e = ends[p["driver_number"]]
            stated = next((end for end, num in e if num == p["lap_number"]), None)
            if stated is None or not lo <= stated <= date:
                mid = date - lane / 2 - 15.0
                cands = [(abs(end - mid), num) for end, num in e if lo <= end <= date]
                if cands:
                    p["lap_number"] = min(cands)[1]
                    renumbered = True
        key = (p["driver_number"], p["lap_number"])
        if key in taken:
            if renumbered:
                log.warning("pit record for driver %s re-numbered onto lap %s collides; dropped", key[0], key[1])
                continue
            log.warning("pit records collide on driver %s lap %s; keeping the one stamped there", key[0], key[1])
            out[taken[key]] = p
            continue
        taken[key] = len(out)
        out.append(p)
    return out


def laps_frame(laps: list[dict], stints: list[dict], pits: list[dict], positions: list[dict],
               track_status: pd.DataFrame, driver_codes: dict[int, str], t0: datetime,
               season: int) -> pd.DataFrame:
    era = era_for_season(season)
    pit_by = {(p["driver_number"], p["lap_number"]): p for p in _resolve_pit_laps(pits, laps, t0)}
    stints_by: dict[int, list[dict]] = {}
    for s in stints:
        stints_by.setdefault(s["driver_number"], []).append(s)
    pos_by: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for n in {p["driver_number"] for p in positions}:
        pr = sorted((p for p in positions if p["driver_number"] == n), key=lambda p: p["date"])
        pos_by[n] = (np.array([to_t(p["date"], t0) for p in pr]),
                     np.array([float(p["position"]) for p in pr]))

    out = []
    by_driver: dict[int, list[dict]] = {}
    for lap in laps:
        by_driver.setdefault(lap["driver_number"], []).append(lap)
    # The race start is shared by every car, so it is the last-resort lap-1 start.
    lap1 = [to_t(r["date_start"], t0) for r in laps if r["lap_number"] == 1 and r.get("date_start")]
    race_start = min(lap1) if lap1 else np.nan
    for n, dl in by_driver.items():
        dl = sorted(dl, key=lambda r: r["lap_number"])
        starts = [to_t(r["date_start"], t0) if r.get("date_start") else np.nan for r in dl]
        # OpenF1 sometimes has no date_start for lap 1. Fall back to (lap 2 start - lap 1 duration),
        # then to the earliest lap-1 start of any other car (the common race start).
        if dl and dl[0]["lap_number"] == 1 and np.isnan(starts[0]):
            d1 = _num(dl[0].get("lap_duration"))
            if len(dl) > 1 and not np.isnan(starts[1]) and not np.isnan(d1):
                starts[0] = starts[1] - d1
            else:
                starts[0] = race_start
        for i, r in enumerate(dl):
            lap = int(r["lap_number"])
            start = starts[i]
            dur = _num(r.get("lap_duration"))
            if not np.isnan(dur):
                end = start + dur
            elif i + 1 < len(dl):
                end = starts[i + 1]
            else:
                end = np.nan
            st = next((s for s in stints_by.get(n, [])
                       if s.get("lap_start") is not None and s["lap_start"] <= lap
                       and (s.get("lap_end") is None or lap <= s["lap_end"])), None)
            pit = pit_by.get((n, lap))
            prev = pit_by.get((n, lap - 1))
            pit_out = bool(r.get("is_pit_out_lap"))
            pos = np.nan
            if n in pos_by and not np.isnan(end):
                pt, pv = pos_by[n]
                k = int(np.searchsorted(pt, end, side="right")) - 1
                if k >= 0:
                    pos = pv[k]
            out.append({
                "driver": driver_codes.get(n, str(n)),
                "lap": lap,
                "lap_time_s": dur,
                "s1_s": _num(r.get("duration_sector_1")),
                "s2_s": _num(r.get("duration_sector_2")),
                "s3_s": _num(r.get("duration_sector_3")),
                "compound": (st.get("compound") or "UNKNOWN") if st else "UNKNOWN",
                "tyre_age": int(st["tyre_age_at_start"] or 0) + lap - st["lap_start"] if st else 0,
                "stint": int(st["stint_number"]) if st else 0,
                "pit_in": pit is not None,
                "pit_out": pit_out,
                "pit_in_t": _pit_in_t(pit, t0) if pit else np.nan,
                "pit_out_t": to_t(prev["date"], t0) if (prev and pit_out) else np.nan,
                "pit_exit_t": to_t(pit["date"], t0) if pit else np.nan,
                "track_status": _status_during(track_status, start, end),
                "position": pos,
                "lap_start_t": start,
                "lap_end_t": end,
                "era": era,
            })
    if not out:
        return pd.DataFrame({c: [] for c in LAP_COLS})
    return pd.DataFrame(out)[LAP_COLS]


# ------------------------------------------------------------------ telemetry

TELEMETRY_COLS = ["driver", "lap", "t", "dist_m", "x", "y", "speed", "throttle", "brake", "drs"]


def _merged(car_data: list[dict], location: list[dict], t0: datetime) -> pd.DataFrame:
    empty = pd.DataFrame({c: [] for c in ["t", "x", "y", "speed", "throttle", "brake", "drs"]})
    if not car_data or not location:
        return empty
    loc = pd.DataFrame(location)
    car = pd.DataFrame(car_data)
    loc = pd.DataFrame({"t": _ts(loc["date"], t0), "x": loc["x"].astype(float), "y": loc["y"].astype(float)})
    car = pd.DataFrame({
        "t": _ts(car["date"], t0), "speed": car["speed"].astype(float),
        "throttle": car["throttle"].astype(float), "brake": car["brake"].fillna(0).astype(float) > 0,
        "drs": car["drs"].astype(float) if "drs" in car else np.nan,
    })
    loc = loc.sort_values("t").drop_duplicates("t")
    car = car.sort_values("t").drop_duplicates("t")
    m = pd.merge_asof(loc, car, on="t", direction="nearest", tolerance=0.3)
    return m.dropna(subset=["speed"]).reset_index(drop=True)


BOUNDARY_GAP_S = 2.0
_NUM = ["x", "y", "speed", "throttle", "drs"]


def _lap_rows(m: pd.DataFrame, start: float, end: float) -> pd.DataFrame | None:
    """Rows of one lap with interpolated samples at the line crossings and dist_m from the line."""
    t = m["t"].to_numpy()
    lo, hi = np.searchsorted(t, start, side="left"), np.searchsorted(t, end, side="right")
    if hi <= lo:
        return None
    part = m.iloc[lo:hi]
    pieces = [part]
    for b in (start, end):
        if part["t"].isin([b]).any() or np.abs(t - b).min() > BOUNDARY_GAP_S:
            continue
        row = {"t": b}
        for c in _NUM:
            row[c] = float(np.interp(b, t, m[c].to_numpy(dtype=float)))
        row["brake"] = bool(m["brake"].to_numpy()[int(np.abs(t - b).argmin())])
        pieces.append(pd.DataFrame([row]))
    lap = pd.concat(pieces, ignore_index=True).sort_values("t", kind="stable").reset_index(drop=True)
    tt, v = lap["t"].to_numpy(), lap["speed"].to_numpy() / 3.6
    d = np.zeros(len(lap))
    if len(lap) > 1:
        d[1:] = np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(tt))
    lap["dist_m"] = d
    return lap


def telemetry_frame(car_data: list[dict], location: list[dict], laps_df: pd.DataFrame,
                    driver: str, t0: datetime) -> pd.DataFrame:
    m = _merged(car_data, location, t0)
    dl = laps_df[(laps_df["driver"] == driver) & laps_df["lap_start_t"].notna() & laps_df["lap_end_t"].notna()]
    parts = []
    if not m.empty:
        for r in dl.sort_values("lap_start_t").itertuples():
            lap = _lap_rows(m, r.lap_start_t, r.lap_end_t)
            if lap is not None:
                lap["lap"] = int(r.lap)
                lap["driver"] = driver
                parts.append(lap[TELEMETRY_COLS])
    if not parts:
        return pd.DataFrame({c: [] for c in TELEMETRY_COLS})
    return pd.concat(parts, ignore_index=True)


def lap_trace(car_data: list[dict], location: list[dict], lap: dict, t0: datetime) -> pd.DataFrame:
    m = _merged(car_data, location, t0)
    start = to_t(lap["date_start"], t0)
    rows = _lap_rows(m, start, start + float(lap["lap_duration"])) if not m.empty else None
    if rows is None:
        return pd.DataFrame({c: [] for c in ["dist_m", "t", "x", "y"]})
    rows["t"] = rows["t"] - start
    return rows[["dist_m", "t", "x", "y"]]


# --------------------------------------------------------------------- others

def results_frame(session_result: list[dict], drivers: list[dict], positions: list[dict] | None = None,
                  grid: list[dict] | None = None) -> pd.DataFrame:
    by_num = {d["driver_number"]: d for d in drivers}
    grid_by = {g["driver_number"]: g.get("position") for g in (grid or [])}
    rows = []
    if session_result:
        for r in sorted(session_result, key=lambda r: (r.get("position") is None, r.get("position") or 0)):
            if r.get("dns"):
                status = "DNS"
            elif r.get("dsq"):
                status = "DSQ"
            elif r.get("dnf"):
                status = "DNF"
            else:
                mm = re.match(r"\+(\d+)\s*LAP", str(r.get("gap_to_leader") or ""), re.IGNORECASE)
                status = f"+{mm.group(1)} Lap" if mm else "Finished"
            rows.append((r["driver_number"], status, _num(r.get("position"))))
    else:
        last: dict[int, tuple[str, float]] = {}
        for p in sorted(positions or [], key=lambda p: p["date"]):
            last[p["driver_number"]] = (p["date"], float(p["position"]))
        rows = [(n, "Finished", v[1]) for n, v in sorted(last.items(), key=lambda kv: kv[1][1])]
    out = []
    for n, status, pos in rows:
        d = by_num.get(n, {})
        col = str(d.get("team_colour") or "").strip().lstrip("#")
        g = grid_by.get(n)
        out.append({
            "driver": d.get("name_acronym") or str(n),
            "number": str(n),
            "team": d.get("team_name") or "",
            "team_color": f"#{col}" if col else "#888888",
            "status": status,
            "position": pos,
            "grid": _num(g),
        })
    cols = ["driver", "number", "team", "team_color", "status", "position", "grid"]
    return pd.DataFrame(out, columns=cols)


def weather_frame(weather: list[dict], t0: datetime) -> pd.DataFrame:
    cols = ["t", "air_c", "track_c", "humidity", "rain", "wind_speed"]
    if not weather:
        return pd.DataFrame({c: [] for c in cols})
    w = pd.DataFrame(weather)
    return pd.DataFrame({
        "t": _ts(w["date"], t0),
        "air_c": w["air_temperature"].astype(float),
        "track_c": w["track_temperature"].astype(float),
        "humidity": w["humidity"].astype(float),
        "rain": w["rainfall"].astype(float) > 0,
        "wind_speed": w["wind_speed"].astype(float),
    })


def race_control_frame(race_control: list[dict], t0: datetime) -> pd.DataFrame:
    return pd.DataFrame({
        "t": [to_t(m["date"], t0) for m in race_control],
        "category": [str(m.get("category") or "") for m in race_control],
        "text": [str(m.get("message") or "") for m in race_control],
    }, columns=["t", "category", "text"])


def corners_frame(circuit: dict, ref_x, ref_y, ref_dist) -> pd.DataFrame:
    """Project MultiViewer corner positions onto a reference lap path to get distance along the lap."""
    px, py, pd_ = (np.asarray(a, dtype=float) for a in (ref_x, ref_y, ref_dist))
    ax, ay = px[:-1], py[:-1]
    dx, dy = px[1:] - ax, py[1:] - ay
    seg2 = dx * dx + dy * dy
    rows = []
    for c in circuit.get("corners", []):
        cx, cy = c["trackPosition"]["x"], c["trackPosition"]["y"]
        u = np.where(seg2 > 0, ((cx - ax) * dx + (cy - ay) * dy) / np.where(seg2 > 0, seg2, 1), 0.0)
        u = np.clip(u, 0.0, 1.0)
        d2 = (ax + u * dx - cx) ** 2 + (ay + u * dy - cy) ** 2
        i = int(np.argmin(d2))
        rows.append({"number": int(c["number"]), "letter": c.get("letter") or "",
                     "dist_m": float(pd_[i] + u[i] * (pd_[i + 1] - pd_[i]))})
    df = pd.DataFrame(rows, columns=["number", "letter", "dist_m"])
    return df.sort_values("number").reset_index(drop=True)
