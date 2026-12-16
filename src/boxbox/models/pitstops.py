"""One row per pit stop with the time it cost (design: docs/specs/2026-12-16-pitloss-model-design.md).

``loss`` over the in-lap L and out-lap L+1 is the time lost against the field, net of the driver's own pace:
``sum_l (t_l - field_l - offset)``. ``field_l`` is the median lap of cars not on an in- or out-lap, and
``offset`` is the driver's median ``t - field`` over racing laps in ``[L - REF_BEFORE, L + REF_AFTER]``.

A pit flag alone is not a stop: the safety car sometimes leads the whole field through the pit lane, and
OpenF1 then also bumps ``stint``. A stop must change tyres, judged between L-1 and L+1 because some races
already label the in-lap with the new set.

A field-relative loss means nothing while the field's own pace jumps (a drying or wetting track): such stops
get ``reason == "transition"``. They keep their ``loss_s`` so they can be reported, but the model never trains
on them. Compound labels alone miss these (Spa 2025: inters to slicks, labelled MEDIUM on both sides).

A stop entered under green whose in-lap or out-lap also ran under a safety car or VSC gets ``reason == "mixed"``
for the same reason: the field slowed for part of the stop, so the loss is not a green loss. Kept, never trained on.
"""

import numpy as np
import pandas as pd

from boxbox.data.store import RaceKey, read_json, read_table
from boxbox.models.dataset import assign_tracks, race_id

REF_BEFORE = 5
REF_AFTER = 6
MIN_REF_LAPS = 2
WET = ("INTERMEDIATE", "WET")
JUMP_S = 3.0  # field-median change between consecutive green laps that marks a grip transition
JUMP_BEFORE, JUMP_AFTER = 2, 3

COLUMNS = ["driver", "lap", "status", "loss_s", "lane_s", "reason"]


def _status(code: str) -> str:
    if "5" in code:
        return "red"
    if "4" in code:
        return "sc"
    if "6" in code or "7" in code:
        return "vsc"
    return "green"


def _entry_status(lap_end_t: float, lap_codes: str, status: pd.DataFrame) -> str:
    """Track status when the car enters the pits (the in-lap's end); the lap's own codes when the time is unknown."""
    if np.isfinite(lap_end_t) and len(status):
        ts = status.sort_values("t")
        i = int(np.searchsorted(ts["t"].to_numpy(dtype=float), lap_end_t, side="right")) - 1
        if i >= 0:
            return _status(str(ts["code"].iloc[i]))
        return "green"
    return _status(lap_codes)


def _tyre_change(by_lap: pd.DataFrame, lap: int) -> bool:
    before = by_lap.loc[lap - 1] if lap - 1 in by_lap.index else by_lap.loc[lap]
    step = 2 if lap - 1 in by_lap.index else 1
    after = by_lap.loc[lap + 1]
    return bool(after["compound"] != before["compound"] or after["tyre_age"] < before["tyre_age"] + step)


def _transition(by_lap: pd.DataFrame, lap: int, green_field: pd.Series) -> bool:
    """Wet tyres on either side of the stop, or the field's green pace jumping near it."""
    sides = [by_lap.loc[x, "compound"] for x in (lap - 1, lap + 1) if x in by_lap.index]
    if any(str(c) in WET for c in sides):
        return True
    w = green_field.reindex(range(lap - JUMP_BEFORE, lap + JUMP_AFTER + 1)).dropna()
    return bool(len(w) > 1 and w.diff().abs().max() > JUMP_S)


def measure_stops(laps: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame:
    """Every flagged in-lap of one race. Real, measurable stops have ``reason`` "ok" (or "transition") and a ``loss_s``."""
    laps = laps.copy()
    laps["track_status"] = laps["track_status"].fillna("").astype(str)
    timed = laps["lap_time_s"].notna()
    racing = ~laps["is_in_lap"] & ~laps["is_out_lap"] & timed
    field = laps[racing].groupby("lap")["lap_time_s"].median()
    laps["rel"] = laps["lap_time_s"] - laps["lap"].map(field)
    ref_ok = racing & ~laps["is_lap1"] & ~laps["is_sc_vsc"] & ~laps["track_status"].str.contains("5")
    green_field = laps[ref_ok].groupby("lap")["lap_time_s"].median()

    out = []
    for drv, mine in laps.groupby("driver"):
        by_lap = mine.set_index("lap")
        for lap in mine.loc[mine["is_in_lap"], "lap"]:
            row = by_lap.loc[lap]
            nxt = by_lap.loc[lap + 1] if lap + 1 in by_lap.index else None
            codes = row["track_status"] + ("" if nxt is None else nxt["track_status"])
            st = _entry_status(float(row["lap_end_t"]), row["track_status"], status)
            if "5" in codes:
                st = "red"
            rec = {"driver": drv, "lap": int(lap), "status": st, "loss_s": np.nan,
                   "lane_s": float(row["pit_exit_t"] - row["pit_in_t"])}
            if st == "red":
                reason = "red"
            elif lap == 1:
                reason = "lap1"
            elif nxt is None or not nxt["is_out_lap"] or not np.isfinite(nxt["lap_time_s"]) or not np.isfinite(row["lap_time_s"]):
                reason = "no_out_lap"
            elif not _tyre_change(by_lap, lap):
                reason = "no_tyre_change"
            elif lap not in field.index or lap + 1 not in field.index:
                reason = "no_field"
            else:
                ref = mine[ref_ok[mine.index] & mine["lap"].between(lap - REF_BEFORE, lap + REF_AFTER)]
                if len(ref) < MIN_REF_LAPS:
                    reason = "no_reference"
                else:
                    off = float(ref["rel"].median())
                    rec["loss_s"] = float(row["lap_time_s"] - field[lap] - off + nxt["lap_time_s"] - field[lap + 1] - off)
                    if _transition(by_lap, lap, green_field):
                        reason = "transition"
                    elif st == "green" and any(c in codes for c in "467"):
                        reason = "mixed"
                    else:
                        reason = "ok"
            rec["reason"] = reason
            out.append(rec)
    return pd.DataFrame(out, columns=COLUMNS)


def pit_stops(races: list[RaceKey]) -> pd.DataFrame:
    """``measure_stops`` over many races, with race, season, round, track (as in ``dataset.load_rows``) and era."""
    races = sorted(races)
    metas = {k: read_json(k, "meta") for k in races}
    tracks = assign_tracks([(metas[k]["name"], read_json(k, "layout").get("lap_length_m")) for k in races])
    frames = []
    for k, track in zip(races, tracks, strict=True):
        laps = read_table(k, "laps_flagged")
        s = measure_stops(laps, read_table(k, "track_status"))
        s.insert(0, "race", race_id(k))
        s["season"], s["round"], s["track"] = k.season, k.round, track
        s["era"] = laps["era"].iloc[0] if len(laps) else None
        frames.append(s)
    return pd.concat(frames, ignore_index=True)
