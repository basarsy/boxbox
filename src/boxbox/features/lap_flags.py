"""Lap flags: mark which laps are clean without dropping any."""

import numpy as np
import pandas as pd


def _has_code(status: pd.Series, codes: str) -> pd.Series:
    s = status.fillna("").astype(str)
    return s.apply(lambda v: any(c in v for c in codes)).astype(bool)


def flag_laps(laps: pd.DataFrame, traffic_gap_s: float = 1.0) -> pd.DataFrame:
    """Return ``laps`` plus boolean flags, ``gap_ahead_s`` and ``is_clean``.

    ``gap_ahead_s`` is this lap's ``lap_end_t`` minus the previous car's
    ``lap_end_t`` on the same lap number (leader: inf). Laps whose
    ``lap_end_t`` is NaN get ``gap_ahead_s`` NaN and ``is_traffic`` False, and
    are ignored when finding the previous car for other laps.
    """
    out = laps.copy()
    out["is_in_lap"] = out["pit_in"].fillna(False).astype(bool)
    out["is_out_lap"] = out["pit_out"].fillna(False).astype(bool)
    out["is_lap1"] = out["lap"] == 1
    out["is_sc_vsc"] = _has_code(out["track_status"], "467")
    out["is_red"] = _has_code(out["track_status"], "5")
    out["is_yellow"] = _has_code(out["track_status"], "2")

    end = out["lap_end_t"].astype(float)
    prev = (
        end.dropna().groupby(out["lap"]).transform(lambda s: s.sort_values().shift(1))
        if end.notna().any()
        else pd.Series(dtype=float)
    )
    prev = prev.reindex(out.index)
    gap = (end - prev).astype(float)
    # leader of a lap (valid end time, no previous car) gets inf
    gap[end.notna() & prev.isna()] = np.inf
    out["gap_ahead_s"] = gap
    out["is_traffic"] = (gap < traffic_gap_s).fillna(False).astype(bool)

    flags = ["is_in_lap", "is_out_lap", "is_lap1", "is_sc_vsc", "is_red", "is_yellow", "is_traffic"]
    out["is_clean"] = ~out[flags].any(axis=1) & out["lap_time_s"].notna()
    return out
