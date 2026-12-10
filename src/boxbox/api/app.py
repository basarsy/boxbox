"""Replay API: serves stored, built race data to the viewer."""

import math

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from boxbox.data import store
from boxbox.data.store import RaceKey
from boxbox.features.circle import TWO_PI, ReferenceLap, angle_at
from boxbox.features.track_layout import layout_from_dict

MAX_WINDOW_S = 120.0
FRAME_COLS = ["angle", "lap", "x", "y", "in_pit", "laps_down", "retired", "stale"]


def clean(o):
    """Recursively make a structure JSON-safe: numpy -> python, NaN/inf -> None."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    return o


def _col(s: pd.Series) -> list:
    return clean(s.astype(object).where(s.notna(), None).tolist())


class _Race:
    """Lazy per-race table cache."""

    def __init__(self, key: RaceKey):
        self.key = key
        self._c: dict = {}

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._c:
            self._c[name] = store.read_table(self.key, name)
        return self._c[name]

    def json(self, name: str):
        if name not in self._c:
            self._c[name] = store.read_json(self.key, name)
        return self._c[name]


def _ref_for_lap(refs: pd.DataFrame, lap: int) -> ReferenceLap | None:
    r = refs[refs["lap"] == lap]
    if r.empty:
        return None
    return ReferenceLap(
        dist_m=r["dist_m"].to_numpy(float), t_s=r["t_s"].to_numpy(float),
        total_s=float(r["total_s"].iloc[0]),
    )


def _circle(race: _Race, lap: int) -> dict:
    ref = _ref_for_lap(race.table("refs"), lap)
    if ref is None:
        raise HTTPException(404, f"no reference for lap {lap}")
    layout = layout_from_dict(race.json("layout"))
    scale = ref.dist_m[-1] / layout.lap_length_m if layout.lap_length_m else 1.0

    def ang(d: float) -> float:
        return float(angle_at(ref, np.array([d * scale]))[0])

    def end_ang(d: float) -> float:
        # the ring closes: a boundary at the lap end is 2 pi, not 0
        return TWO_PI if d * scale >= ref.dist_m[-1] - 1e-9 else ang(d)

    pit = {"entry_angle": None, "exit_angle": None}
    if not (math.isnan(layout.pit_entry_m) or math.isnan(layout.pit_exit_m)):
        pit = {"entry_angle": ang(layout.pit_entry_m), "exit_angle": ang(layout.pit_exit_m)}
    return clean({
        "total_s": ref.total_s,
        "corners": [
            {"number": c.number, "letter": c.letter, "angle": ang(c.dist_m)}
            for c in layout.corners
        ],
        "sectors": [
            {"index": s.index, "start_angle": ang(s.start_m), "end_angle": end_ang(s.end_m),
             "kind": s.kind}
            for s in layout.mini_sectors
        ],
        "pit": pit,
        "drs": [{"start_angle": ang(a), "end_angle": end_ang(b)} for a, b in layout.drs_zones],
    })


def _frames(race: _Race, t0: float, t1: float) -> dict:
    fr = race.table("frames")
    w = fr[(fr["t"] >= t0) & (fr["t"] <= t1)]
    ts = np.sort(w["t"].unique())
    cars = {}
    for code, g in w.groupby("driver", sort=True):
        g = g.set_index("t").reindex(ts)
        cars[code] = {c: _col(g[c]) for c in FRAME_COLS}
    return clean({"t": ts, "cars": cars})


def _fmt_lapped(k: int) -> str:
    return f"+{k}L"


def _tower(race: _Race, t: float) -> list[dict]:
    laps = race.table("laps_flagged")
    fr = race.table("frames")
    results = race.table("results")
    grid = dict(zip(results["driver"], results["grid"], strict=False))
    upto = fr[fr["t"] <= t]
    last = upto.sort_values("t", kind="stable").groupby("driver").tail(1).set_index("driver")

    info = {}
    for code, g in laps.groupby("driver"):
        done = g[g["lap_end_t"].notna() & (g["lap_end_t"] <= t)]
        n = int(done["lap"].max()) if len(done) else 0
        cur = g[g["lap_start_t"] <= t].sort_values("lap")
        cur = cur.iloc[-1] if len(cur) else g.sort_values("lap").iloc[0]
        stops = int((g["pit_in"].fillna(False).astype(bool) & (g["pit_in_t"] <= t)).sum())
        row = last.loc[code] if code in last.index else None
        out = row is not None and bool(upto[upto["driver"] == code]["retired"].any())
        info[code] = {
            "n": n,
            "cross": dict(zip(done["lap"], done["lap_end_t"], strict=False)),
            "compound": cur["compound"], "tyre_age": cur["tyre_age"], "stops": stops,
            "out": out,
            "pit": bool(row["in_pit"]) if row is not None else False,
            "down": int(row["laps_down"]) if row is not None else 0,
        }
    order = sorted(
        info,
        key=lambda c: (-info[c]["n"], info[c]["cross"].get(info[c]["n"], 0.0), grid.get(c, 99)),
    )
    lead = order[0]
    leader_n = info[lead]["n"]
    rows = []
    for i, code in enumerate(order):
        d = info[code]
        n = d["n"]
        gap = interval = None
        if n > 0:
            lapped = (leader_n - n) if d["out"] else d["down"]
            if i == 0:
                gap = 0.0
            elif lapped > 0:
                gap = _fmt_lapped(lapped)
            elif n in info[lead]["cross"]:
                gap = d["cross"][n] - info[lead]["cross"][n]
            if i > 0:
                a = info[order[i - 1]]
                a_lapped = (leader_n - a["n"]) if a["out"] else a["down"]
                b_lapped = (leader_n - n) if d["out"] else d["down"]
                if b_lapped > a_lapped:
                    interval = _fmt_lapped(b_lapped - a_lapped)
                elif n in a["cross"]:
                    interval = d["cross"][n] - a["cross"][n]
        rows.append({
            "position": i + 1, "driver": code, "gap_to_leader_s": gap, "interval_s": interval,
            "compound": d["compound"], "tyre_age": d["tyre_age"], "stops": d["stops"],
            "status": "OUT" if d["out"] else ("PIT" if d["pit"] else "RUN"),
        })
    return clean(rows)


def _timeline(race: _Race) -> dict:
    ts = race.table("track_status").sort_values("t", kind="stable")
    end = float(race.table("frames")["t"].max())
    t_list = ts["t"].tolist()
    status = [
        {"t0": float(t0), "t1": float(t_list[i + 1]) if i + 1 < len(t_list) else end,
         "code": str(code)}
        for i, (t0, code) in enumerate(zip(t_list, ts["code"], strict=True))
    ]
    wx = race.table("weather")
    weather = [
        {"t": r.t, "air_c": r.air_c, "track_c": r.track_c, "rain": bool(r.rain)}
        for r in wx.itertuples()
    ]
    rc = race.table("race_control")
    messages = [{"t": r.t, "text": r.text} for r in rc.itertuples()]
    return clean({"track_status": status, "weather": weather, "messages": messages})


def create_app() -> FastAPI:
    app = FastAPI(title="boxbox replay")
    app.add_middleware(
        CORSMiddleware, allow_origins=["http://localhost:5173"],
        allow_methods=["*"], allow_headers=["*"],
    )
    cache: dict[RaceKey, _Race] = {}

    def race_for(season: int, rnd: int) -> _Race:
        key = RaceKey(season, rnd)
        if key not in cache:
            d = store.race_dir(key)
            if not (d / "meta.json").exists() or not (d / "frames.parquet").exists():
                raise HTTPException(404, "unknown race")
            cache[key] = _Race(key)
        return cache[key]

    @app.get("/api/races")
    def races():
        out = []
        for k in store.list_races():
            if (store.race_dir(k) / "frames.parquet").exists():
                out.append({"season": k.season, "round": k.round,
                            "name": store.read_json(k, "meta").get("name")})
        return clean(out)

    @app.get("/api/races/{season}/{rnd}")
    def race(season: int, rnd: int):
        r = race_for(season, rnd)
        meta = dict(r.json("meta"))
        meta["layout"] = r.json("layout")
        meta["total_laps"] = meta.get("total_laps")
        return clean(meta)

    @app.get("/api/races/{season}/{rnd}/circle/{lap}")
    def circle(season: int, rnd: int, lap: int):
        return _circle(race_for(season, rnd), lap)

    @app.get("/api/races/{season}/{rnd}/frames")
    def frames(season: int, rnd: int, t0: float = Query(...), t1: float = Query(...)):
        r = race_for(season, rnd)
        if t1 < t0 or t1 - t0 > MAX_WINDOW_S:
            raise HTTPException(422, f"window must be 0..{MAX_WINDOW_S:g} s")
        return _frames(r, t0, t1)

    @app.get("/api/races/{season}/{rnd}/tower")
    def tower(season: int, rnd: int, t: float = Query(...)):
        return _tower(race_for(season, rnd), t)

    @app.get("/api/races/{season}/{rnd}/timeline")
    def timeline(season: int, rnd: int):
        return _timeline(race_for(season, rnd))

    return app
