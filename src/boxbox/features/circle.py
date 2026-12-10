"""Time-based circle mapping: arc length is proportional to time on a reference lap."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TWO_PI = 2 * np.pi


@dataclass(frozen=True)
class ReferenceLap:
    dist_m: np.ndarray  # strictly increasing, from 0 to lap length
    t_s: np.ndarray  # monotonic cumulative time, 0 to total_s
    total_s: float


def _build(dist: np.ndarray, t: np.ndarray, total_s: float) -> ReferenceLap:
    dist = np.asarray(dist, dtype=float)
    t = np.asarray(t, dtype=float)
    ok = np.isfinite(dist) & np.isfinite(t)
    dist, t = dist[ok], t[ok]
    order = np.argsort(dist, kind="stable")
    dist, t = dist[order], t[order]
    dist, idx = np.unique(dist, return_index=True)  # drop duplicate dist samples
    t = np.maximum.accumulate(t[idx] - t[idx][0])
    # strictly monotonic time: drop samples that do not advance
    keep = np.concatenate([[True], np.diff(t) > 0])
    dist, t = dist[keep], t[keep]
    if len(dist) < 2 or t[-1] <= 0:
        raise ValueError("reference lap needs at least two distinct samples")
    return ReferenceLap(dist_m=dist, t_s=t * (total_s / t[-1]), total_s=float(total_s))


def fallback_from_quali(quali_ref: pd.DataFrame, factor: float = 1.08) -> ReferenceLap:
    """Pole lap shape with time scaled by ``factor``."""
    t = quali_ref["t"].to_numpy(dtype=float)
    total = float((t.max() - t.min()) * factor)
    return _build(quali_ref["dist_m"].to_numpy(), t, total)


def _lap_shape(telemetry: pd.DataFrame, driver, lap, total_s: float) -> ReferenceLap:
    tl = telemetry[(telemetry["driver"] == driver) & (telemetry["lap"] == lap)]
    return _build(tl["dist_m"].to_numpy(), tl["t"].to_numpy(), total_s)


def reference_lap(
    laps_flagged: pd.DataFrame,
    telemetry: pd.DataFrame,
    upto_lap: int,
    fallback: ReferenceLap,
    counts: pd.Series | None = None,
) -> ReferenceLap:
    """Reference from clean laps with ``lap < upto_lap`` only; else ``fallback``."""
    c = laps_flagged[laps_flagged["is_clean"] & (laps_flagged["lap"] < upto_lap)]
    if c.empty:
        return fallback
    total = float(c["lap_time_s"].median())
    order = (c["lap_time_s"] - total).abs().argsort(kind="stable")
    if counts is None:
        counts = telemetry.groupby(["driver", "lap"]).size()
    for i in order:
        row = c.iloc[i]
        if counts.get((row["driver"], row["lap"]), 0) >= 2:
            try:
                return _lap_shape(telemetry, row["driver"], row["lap"], total)
            except ValueError:
                continue
    return fallback


def reference_laps_by_lap(
    laps_flagged: pd.DataFrame, telemetry: pd.DataFrame, quali_ref: pd.DataFrame
) -> dict[int, ReferenceLap]:
    """One reference per lap 1..total_laps.

    If ``quali_ref`` is empty, the fallback is the first clean lap of the race
    itself (a documented exception to the no-future-data rule, used only when
    qualifying data is missing). Raises ValueError if there is none either.
    """
    if len(quali_ref):
        fb = fallback_from_quali(quali_ref)
    else:
        clean = laps_flagged[laps_flagged["is_clean"]].sort_values(["lap", "driver"])
        if clean.empty:
            raise ValueError("no qualifying reference and no clean race laps")
        first = clean.iloc[0]
        fb = _lap_shape(telemetry, first["driver"], first["lap"], float(first["lap_time_s"]))
    total_laps = int(laps_flagged["lap"].max())
    counts = telemetry.groupby(["driver", "lap"]).size()
    return {
        k: reference_lap(laps_flagged, telemetry, k, fb, counts) for k in range(1, total_laps + 1)
    }


def angle_at(ref: ReferenceLap, dist_m: np.ndarray) -> np.ndarray:
    """Angle in [0, 2pi) = 2pi * t(dist) / total_s; dist wraps modulo lap length."""
    length = ref.dist_m[-1]
    d = np.mod(np.asarray(dist_m, dtype=float), length)
    a = TWO_PI * np.interp(d, ref.dist_m, ref.t_s) / ref.total_s
    return np.mod(a, TWO_PI)


def ghost_angle(ref: ReferenceLap, angle: float, seconds_behind: float) -> float:
    return float((angle - TWO_PI * seconds_behind / ref.total_s) % TWO_PI)
