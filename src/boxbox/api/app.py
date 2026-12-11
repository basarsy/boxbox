"""Replay API: serves stored, built race data to the viewer."""

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from boxbox.data import store
from boxbox.data.store import RaceKey
from boxbox.features.circle import TWO_PI, ReferenceLap, angle_at
from boxbox.features.track_layout import layout_from_dict

MAX_WINDOW_S = 125.0  # viewer asks for 120 s windows plus 1 s overlap (web/src/playback/windows.ts)
START_PROGRESS = 0.03  # lap fraction the leader must cover before the tower orders by progress
MAX_CACHED_RACES = 3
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


@dataclass
class _Driver:
    f_t: np.ndarray
    f_in_pit: np.ndarray
    f_down: np.ndarray
    f_prog: np.ndarray
    retired_t: float
    end_t: np.ndarray
    end_lap: np.ndarray
    cross: dict
    start_t: np.ndarray
    compound: list
    tyre_age: list
    pit_in_t: np.ndarray
    has_frames: bool = True


@dataclass
class _Index:
    frames_by_t: pd.DataFrame
    frame_t: np.ndarray
    drivers: dict
    grid: dict


class _Race:
    """Lazy per-race table cache."""

    def __init__(self, key: RaceKey):
        self.key = key
        self._c: dict = {}

    def table(self, name: str) -> pd.DataFrame:
        if name not in self._c:
            self._c[name] = store.read_table(self.key, name)
        return self._c[name]

    def index(self) -> _Index:
        if "_index" not in self._c:
            self._c["_index"] = self._build_index()
        return self._c["_index"]

    def _build_index(self) -> _Index:
        fr = self.table("frames").sort_values("t", kind="stable").reset_index(drop=True)
        laps = self.table("laps_flagged")
        res = self.table("results")
        fdrv = {code: g for code, g in fr.groupby("driver")}
        drivers = {}
        for code, g in laps.groupby("driver"):
            f = fdrv.get(code)
            if f is None:
                f = fr.iloc[0:0]
            ret = f.loc[f["retired"].astype(bool), "t"]
            g = g.sort_values("lap", kind="stable")
            done = g[g["lap_end_t"].notna()].sort_values("lap_end_t", kind="stable")
            st = g.sort_values("lap_start_t", kind="stable")
            st = st[st["lap_start_t"].notna()]
            if st.empty:
                st = g
            pit = g[g["pit_in"].fillna(False).astype(bool) & g["pit_in_t"].notna()]
            drivers[code] = _Driver(
                f_t=f["t"].to_numpy(float),
                f_in_pit=f["in_pit"].to_numpy(bool),
                f_down=f["laps_down"].to_numpy(int),
                f_prog=((f["lap"] - 1) + f["angle"] / TWO_PI).to_numpy(float),
                retired_t=float(ret.min()) if len(ret) else math.inf,
                end_t=done["lap_end_t"].to_numpy(float),
                end_lap=done["lap"].to_numpy(int),
                cross=dict(zip(done["lap"].astype(int), done["lap_end_t"], strict=True)),
                start_t=st["lap_start_t"].to_numpy(float) if st["lap_start_t"].notna().all()
                else np.zeros(len(st)),
                compound=st["compound"].tolist(),
                tyre_age=st["tyre_age"].tolist(),
                pit_in_t=np.sort(pit["pit_in_t"].to_numpy(float)),
                has_frames=len(f) > 0,
            )
        for code in res["driver"] if len(drivers) else []:  # did-not-start cars have no laps at all
            if code not in drivers:
                drivers[code] = _Driver(
                    f_t=np.zeros(0), f_in_pit=np.zeros(0, bool), f_down=np.zeros(0, int),
                    f_prog=np.zeros(0), retired_t=math.inf, end_t=np.zeros(0),
                    end_lap=np.zeros(0, int), cross={}, start_t=np.zeros(1), compound=[None],
                    tyre_age=[None], pit_in_t=np.zeros(0), has_frames=False,
                )
        grid = dict(zip(res["driver"], res["grid"], strict=False))
        return _Index(fr, fr["t"].to_numpy(float), drivers, grid)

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
    ix = race.index()
    lo = np.searchsorted(ix.frame_t, t0, side="left")
    hi = np.searchsorted(ix.frame_t, t1, side="right")
    w = ix.frames_by_t.iloc[lo:hi]
    ts = np.sort(w["t"].unique())
    cars = {}
    for code, g in w.groupby("driver", sort=True):
        g = g.drop_duplicates("t", keep="first").set_index("t").reindex(ts)
        cars[code] = {c: _col(g[c]) for c in FRAME_COLS}
    return clean({"t": ts, "cars": cars})


def _fmt_lapped(k: int) -> str:
    return f"+{k}L"


def _grid_slot(g) -> int | None:
    return None if g is None or pd.isna(g) else int(g)


def _tower(race: _Race, t: float) -> list[dict]:
    ix = race.index()
    info = {}
    for code, d in ix.drivers.items():
        k = int(np.searchsorted(d.end_t, t, side="right"))
        n = int(d.end_lap[k - 1]) if k else 0
        j = max(int(np.searchsorted(d.start_t, t, side="right")) - 1, 0)
        i = int(np.searchsorted(d.f_t, t, side="right")) - 1
        info[code] = {
            "n": n,
            "cross": d.cross,
            "compound": d.compound[j], "tyre_age": d.tyre_age[j],
            "stops": int(np.searchsorted(d.pit_in_t, t, side="right")),
            "out": d.retired_t <= t or not d.has_frames,
            "dns": not d.has_frames,
            "pit": bool(d.f_in_pit[i]) if i >= 0 else False,
            "down": int(d.f_down[i]) if i >= 0 else 0,
            "prog": float(d.f_prog[i]) if i >= 0 else 0.0,
        }
    if not info:
        return []
    grid = ix.grid
    # Retired cars rank below every running car. Order by track progress (lap + circle
    # angle) so overtakes and pit stops show as they happen, as in OpenF1's live
    # positions; on the grid, before the field has spread out, fall back to grid order.
    started = max(d["prog"] for d in info.values()) >= START_PROGRESS
    order = sorted(
        info,
        key=lambda c: (info[c]["out"], info[c]["dns"], -info[c]["prog"] if started else 0.0, grid.get(c, 99), c),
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
                if gap < 0:  # order is by progress, crossings disagree after a pass since the line
                    gap = None
            if i > 0:
                a = info[order[i - 1]]
                a_lapped = (leader_n - a["n"]) if a["out"] else a["down"]
                b_lapped = (leader_n - n) if d["out"] else d["down"]
                if b_lapped > a_lapped:
                    interval = _fmt_lapped(b_lapped - a_lapped)
                elif n in a["cross"]:
                    interval = d["cross"][n] - a["cross"][n]
                    if interval < 0:
                        interval = None
        rows.append({
            "position": i + 1, "driver": code, "gap_to_leader_s": gap, "interval_s": interval,
            "compound": d["compound"], "tyre_age": d["tyre_age"], "stops": d["stops"],
            "status": "OUT" if d["out"] else ("PIT" if d["pit"] else "RUN"),
            "grid": _grid_slot(ix.grid.get(code)),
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
        {"t": r.t, "air_c": r.air_c, "track_c": r.track_c, "rain": False if pd.isna(r.rain) else bool(r.rain)}
        for r in wx.itertuples()
    ]
    rc = race.table("race_control")
    messages = [{"t": r.t, "text": r.text} for r in rc.itertuples()]
    lf = race.table("laps_flagged").dropna(subset=["lap_start_t"])
    starts = lf.groupby("lap")["lap_start_t"].min().sort_index()
    laps = [{"lap": int(n), "t": float(t)} for n, t in starts.items()]
    return clean({"track_status": status, "weather": weather, "messages": messages, "laps": laps})


def create_app() -> FastAPI:
    app = FastAPI(title="boxbox replay")
    app.add_middleware(
        CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"], allow_headers=["*"],
    )
    cache: OrderedDict[RaceKey, tuple[float, _Race]] = OrderedDict()
    app.state.race_cache = cache

    def race_for(season: int, rnd: int) -> _Race:
        key = RaceKey(season, rnd)
        d = store.race_dir(key)
        if not (d / "meta.json").exists() or not (d / "frames.parquet").exists():
            raise HTTPException(404, "unknown race")
        mtime = (d / "frames.parquet").stat().st_mtime_ns
        hit = cache.get(key)
        if hit is None or hit[0] != mtime:
            hit = cache[key] = (mtime, _Race(key))
        cache.move_to_end(key)
        while len(cache) > MAX_CACHED_RACES:
            cache.popitem(last=False)
        return hit[1]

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
        ft = r.index().frame_t
        meta["frames_t0"] = float(ft[0])
        meta["frames_t1"] = float(ft[-1])
        return clean(meta)

    @app.get("/api/races/{season}/{rnd}/circle/{lap}")
    def circle(season: int, rnd: int, lap: int):
        return _circle(race_for(season, rnd), lap)

    @app.get("/api/races/{season}/{rnd}/frames")
    def frames(season: int, rnd: int, t0: float = Query(...), t1: float = Query(...)):
        r = race_for(season, rnd)
        if not (math.isfinite(t0) and math.isfinite(t1)):
            raise HTTPException(422, "t0 and t1 must be finite")
        if t1 < t0 or t1 - t0 > MAX_WINDOW_S:
            raise HTTPException(422, f"window must be 0..{MAX_WINDOW_S:g} s")
        return _frames(r, t0, t1)

    @app.get("/api/races/{season}/{rnd}/tower")
    def tower(season: int, rnd: int, t: float = Query(...)):
        if not math.isfinite(t):
            raise HTTPException(422, "t must be finite")
        return _tower(race_for(season, rnd), t)

    @app.get("/api/races/{season}/{rnd}/timeline")
    def timeline(season: int, rnd: int):
        return _timeline(race_for(season, rnd))

    return app
