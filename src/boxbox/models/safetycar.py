"""Safety car / VSC / red flag model (design: docs/specs/2026-12-16-safetycar-model-design.md).

A *period* is a run of track status 4 (SC), 6/7 (VSC) or 5 (red). Periods less than ``CHAIN_GAP_S`` apart form a
*chain* (VSC -> SC, SC -> red, red -> restart SC): only the first one is a new event, the rest are escalations.
An *at-risk lap* is a leader lap at whose start no period is running (or on which a new chain starts).
"""

import numpy as np
import pandas as pd

from boxbox.data.store import RaceKey, read_json, read_table
from boxbox.models.dataset import assign_tracks, race_id

KINDS = ("sc", "vsc", "red")
CODE_KIND = {"4": "sc", "6": "vsc", "7": "vsc", "5": "red"}
CHAIN_GAP_S = 5.0
RESTART_LAPS = 3
WET = ("INTERMEDIATE", "WET")

PERIOD_COLUMNS = ["kind", "t0", "t1", "lap0", "lap1", "chain", "first"]


def _leader_starts(laps: pd.DataFrame) -> pd.Series:
    return laps.groupby("lap")["lap_start_t"].min().dropna().sort_index()


def _lap_at(starts: pd.Series, t: float) -> int:
    i = int(np.searchsorted(starts.to_numpy(dtype=float), t, side="right")) - 1
    return int(starts.index[max(i, 0)])


def periods(status: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """SC / VSC / red periods of one race with their leader laps and chains."""
    starts = _leader_starts(laps)
    n_laps = int(laps["lap"].max())
    ts = status.sort_values("t", kind="stable")
    runs: list[list] = []  # [kind, t0, t1]
    cur = None
    for t, code in zip(ts["t"].to_numpy(dtype=float), ts["code"].astype(str), strict=True):
        kind = CODE_KIND.get(code)
        if kind == cur:
            continue
        if cur is not None:
            runs[-1][2] = t
        if kind is not None:
            runs.append([kind, t, np.nan])
        cur = kind
    rows, chain, prev_t1 = [], -1, np.nan
    for kind, t0, t1 in runs:
        if t0 < 0:
            continue
        new_chain = not (np.isfinite(prev_t1) and t0 - prev_t1 < CHAIN_GAP_S)
        chain += new_chain
        lap1 = _lap_at(starts, t1) if np.isfinite(t1) else n_laps
        rows.append([kind, t0, t1, _lap_at(starts, t0), lap1, chain, new_chain])
        prev_t1 = t1
    out = pd.DataFrame(rows, columns=PERIOD_COLUMNS)
    return out.astype({"lap0": int, "lap1": int, "chain": int, "first": bool})


def risk_laps(status: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """One row per at-risk leader lap: ``lap``, ``wet``, ``restart`` and ``y`` (the kind of a new chain, or "none")."""
    per = periods(status, laps)
    starts = _leader_starts(laps)
    n_laps = int(laps["lap"].max())
    chain_end = per.groupby("chain")["lap1"].max() if len(per) else pd.Series(dtype=int)
    first = per[per["first"]]
    wet_laps = set(laps.loc[laps["compound"].isin(WET) & laps["lap_time_s"].notna(), "lap"].astype(int))
    rows = []
    for lap in range(1, n_laps + 1):
        new = first[first["lap0"] == lap]
        s = starts.get(lap, np.nan)
        if np.isfinite(s):
            running = bool(((per["t0"] <= s) & ((per["t1"] > s) | per["t1"].isna())).any())
        else:
            running = bool(((per["lap0"] < lap) & (per["lap1"] >= lap)).any())
        if running and new.empty:
            continue
        ended = chain_end[chain_end < lap]
        since = lap - int(ended.max()) if len(ended) else None
        rows.append({"lap": lap, "wet": lap in wet_laps,
                     "restart": since is not None and 1 <= since <= RESTART_LAPS,
                     "y": new["kind"].iloc[0] if len(new) else "none"})
    return pd.DataFrame(rows, columns=["lap", "wet", "restart", "y"])


def event_tables(races: list[RaceKey]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(risk, per) over many races, each with race, season, round, track (as ``dataset.load_rows``) and era."""
    races = sorted(races)
    metas = {k: read_json(k, "meta") for k in races}
    tracks = assign_tracks([(metas[k]["name"], read_json(k, "layout").get("lap_length_m")) for k in races])
    risks, pers = [], []
    for k, track in zip(races, tracks, strict=True):
        laps = read_table(k, "laps_flagged")
        status = read_table(k, "track_status")
        info = {"race": race_id(k), "season": k.season, "round": k.round, "track": track,
                "era": laps["era"].iloc[0]}
        r = risk_laps(status, laps).assign(**info, n_laps=int(laps["lap"].max()))
        p = periods(status, laps).assign(**info)
        p["chain"] = p["race"] + ":" + p["chain"].astype(str)
        risks.append(r)
        pers.append(p)
    return pd.concat(risks, ignore_index=True), pd.concat(pers, ignore_index=True)
