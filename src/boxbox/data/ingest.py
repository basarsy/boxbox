import logging
from datetime import datetime, timedelta

import pandas as pd

from boxbox.data import store
from boxbox.data.openf1 import OpenF1Client, find_session
from boxbox.data.quality import check_telemetry
from boxbox.data.store import RaceKey
from boxbox.data.transform import (
    _status_during,
    corners_frame,
    lap_trace,
    laps_frame,
    race_control_frame,
    results_frame,
    telemetry_frame,
    track_status_frame,
    weather_frame,
)

log = logging.getLogger("boxbox")
CHUNK_S = 900


def _fmt(dt: datetime) -> str:
    return dt.replace(tzinfo=None).isoformat(timespec="milliseconds")


def _window(client: OpenF1Client, endpoint: str, session_key: int, driver: int,
            start: datetime, end: datetime) -> list[dict]:
    """Fetch a driver's records in fixed-size chunks to keep responses small."""
    out: list[dict] = []
    t = start
    while t < end:
        out += client.get(endpoint, {"session_key": session_key, "driver_number": driver,
                                     "date>": _fmt(t), "date<": _fmt(t + timedelta(seconds=CHUNK_S))})
        t += timedelta(seconds=CHUNK_S)
    return out


def _quali_ref(client: OpenF1Client, quali: dict) -> pd.DataFrame:
    laps = [lp for lp in client.get("laps", {"session_key": quali["session_key"]})
            if lp.get("lap_duration") and lp.get("date_start")]
    if not laps:
        raise LookupError("no timed qualifying laps")
    best = min(laps, key=lambda lp: lp["lap_duration"])
    start = datetime.fromisoformat(best["date_start"])
    end = start + timedelta(seconds=best["lap_duration"])
    n = best["driver_number"]
    car = _window(client, "car_data", quali["session_key"], n, start, end + timedelta(seconds=1))
    loc = _window(client, "location", quali["session_key"], n, start, end + timedelta(seconds=1))
    return lap_trace(car, loc, best, start - timedelta(seconds=0))[["dist_m", "t"]]


def warn_missing_telemetry(key: RaceKey, laps_df: pd.DataFrame, tel: pd.DataFrame) -> None:
    """Warn about drivers who completed laps but have no telemetry (e.g. no location feed)."""
    timed = laps_df.dropna(subset=["lap_start_t", "lap_end_t"])
    have = set(tel["driver"]) if len(tel) else set()
    for code in sorted(set(timed["driver"]) - have):
        log.warning("no location telemetry for %s in %s/%s; the car will not appear in the replay",
                    code, key.season, key.round)


def refresh_track_status(key: RaceKey, client: OpenF1Client | None = None) -> bool:
    """Rebuild a stored race's track status from fresh race-control messages, without re-downloading telemetry.

    Rewrites track_status, race_control and the laps table's per-lap status codes; returns whether anything
    changed. Run `boxbox build` for the race afterwards so laps_flagged and the replay pick it up.
    """
    client = client or OpenF1Client()
    race = find_session(client, key, "Race")
    if race is None:
        raise LookupError(f"race session for {key.season}/{key.round} not found")
    t0 = datetime.fromisoformat(race["date_start"])
    rc = client.get("race_control", {"session_key": race["session_key"]})
    ts = track_status_frame(rc, t0)
    laps = store.read_table(key, "laps")
    codes = [_status_during(ts, s, e) for s, e in zip(laps["lap_start_t"], laps["lap_end_t"], strict=True)]
    old = store.read_table(key, "track_status")
    if old["code"].astype(str).tolist() == ts["code"].tolist() and laps["track_status"].tolist() == codes:
        return False
    laps["track_status"] = codes
    store.write_table(key, "laps", laps)
    store.write_table(key, "track_status", ts)
    store.write_table(key, "race_control", race_control_frame(rc, t0))
    return True


def ingest_race(key: RaceKey, force: bool = False, client: OpenF1Client | None = None) -> RaceKey | None:
    if not force and (store.race_dir(key) / "meta.json").exists():
        return key
    client = client or OpenF1Client()
    race = find_session(client, key, "Race")
    if race is None:
        log.warning("SKIP %s/%s: race session not found or cancelled", key.season, key.round)
        return None
    sk = race["session_key"]
    t0 = datetime.fromisoformat(race["date_start"])
    q = {"session_key": sk}

    drivers = client.get("drivers", q)
    codes = {d["driver_number"]: d["name_acronym"] for d in drivers}
    rc = client.get("race_control", q)
    positions = client.get("position", q)
    ts = track_status_frame(rc, t0)
    laps_df = laps_frame(client.get("laps", q), client.get("stints", q), client.get("pit", q),
                         positions, ts, codes, t0, key.season)
    if laps_df.empty:
        log.warning("SKIP %s/%s: no laps", key.season, key.round)
        return None

    quali = find_session(client, key, "Qualifying")
    grid = client.get("starting_grid", q)
    if not grid and quali:
        grid = client.get("session_result", {"session_key": quali["session_key"]})
    results = results_frame(client.get("session_result", q), drivers, positions=positions, grid=grid)

    # Telemetry, corners and quali_ref failures abort the race (no meta.json), so a later run retries it.
    # Only a missing/cancelled Qualifying session (or one without timed laps) is tolerated.
    num_of = {v: k for k, v in codes.items()}
    try:
        tel_parts = []
        for code, dl in laps_df.groupby("driver"):
            dl = dl.dropna(subset=["lap_start_t", "lap_end_t"])
            if dl.empty or code not in num_of:
                continue
            n = num_of[code]
            start = t0 + timedelta(seconds=float(dl["lap_start_t"].min()))
            end = t0 + timedelta(seconds=float(dl["lap_end_t"].max()))
            car = _window(client, "car_data", sk, n, start, end)
            loc = _window(client, "location", sk, n, start, end)
            tel_parts.append(telemetry_frame(car, loc, laps_df, code, t0))
        tel = pd.concat(tel_parts, ignore_index=True)
        check_telemetry(tel)  # a defective race is skipped, so nothing is stored and it is retried
        warn_missing_telemetry(key, laps_df, tel)

        # corners: project MultiViewer corner positions onto the fastest clean race lap's path
        clean = laps_df[~laps_df["pit_in"] & ~laps_df["pit_out"] & (laps_df["lap"] > 1)].dropna(subset=["lap_time_s"])
        best = clean.loc[clean["lap_time_s"].idxmin()]
        ref = tel[(tel["driver"] == best["driver"]) & (tel["lap"] == best["lap"])]
        if ref.empty:
            raise ValueError(f"no location telemetry for the fastest lap ({best['driver']} lap {int(best['lap'])}); "
                             "OpenF1's location feed for this race is incomplete")
        corners = corners_frame(client.circuit(race["circuit_key"], key.season), ref["x"], ref["y"], ref["dist_m"])
        if corners.empty:
            # MultiViewer has no map for some circuits (e.g. new venues); the replay works without corner labels
            log.warning("no corner map for circuit %s in %s/%s; replay will have no corner labels",
                        race["circuit_key"], key.season, key.round)

        quali_ref = None
        if quali:
            try:
                quali_ref = _quali_ref(client, quali)
            except LookupError as e:
                log.warning("quali_ref unavailable for %s: %s", key, e)
    except Exception as e:  # noqa: BLE001 - any failure aborts the race so it is retried
        log.warning("SKIP %s/%s: %s: %s", key.season, key.round, type(e).__name__, e)
        return None
    if quali_ref is None:
        log.warning("no qualifying reference for %s; writing empty quali_ref", key)
        quali_ref = pd.DataFrame({"dist_m": pd.Series(dtype=float), "t": pd.Series(dtype=float)})

    store.write_table(key, "laps", laps_df)
    store.write_table(key, "telemetry", tel)
    store.write_table(key, "results", results)
    store.write_table(key, "track_status", ts)
    store.write_table(key, "weather", weather_frame(client.get("weather", q), t0))
    store.write_table(key, "race_control", race_control_frame(rc, t0))
    store.write_table(key, "corners", corners)
    store.write_table(key, "quali_ref", quali_ref)
    meetings = client.get("meetings", {"meeting_key": race["meeting_key"]})
    name = meetings[0]["meeting_name"] if meetings else f"{key.season} round {key.round}"
    store.write_json(key, "meta", {
        "name": name,
        "total_laps": int(laps_df["lap"].max()),
        "drivers": [{"code": r.driver, "number": r.number, "team": r.team, "color": r.team_color}
                    for r in results.itertuples()],
    })
    return key


def ingest_seasons(seasons: list[int], force: bool = False, client: OpenF1Client | None = None) -> None:
    client = client or OpenF1Client()
    for season in seasons:
        meetings = [m for m in client.get("meetings", {"year": season}) if "testing" not in m["meeting_name"].lower()]
        for rnd in range(1, len(meetings) + 1):
            try:
                if ingest_race(RaceKey(season, rnd), force=force, client=client):
                    print(f"OK {season}/{rnd}")
                else:
                    print(f"SKIP {season}/{rnd}: not ingested, see the warning above")
            except Exception as e:  # noqa: BLE001 - any failure aborts the race so it is retried
                print(f"SKIP {season}/{rnd}: {e}")
