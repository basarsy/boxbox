"""Per-car replay frames on a fixed time grid, positions mapped onto the time-based circle."""

import numpy as np
import pandas as pd

from boxbox.features.circle import TWO_PI, ReferenceLap, angle_at

XY_TO_M = 0.1  # OpenF1 x/y are decimetres


def _is_classified(status) -> bool:
    s = "" if status is None or (isinstance(status, float) and np.isnan(status)) else str(status)
    return s in ("Finished", "Lapped") or s.startswith("+")


def _grid(laps: pd.DataFrame, results: pd.DataFrame, hz: float) -> np.ndarray:
    start = float(laps.loc[laps["lap"] == 1, "lap_start_t"].min())
    winner = results.loc[results["position"] == 1, "driver"]
    end = float("nan")
    if len(winner):
        w = laps[laps["driver"] == winner.iloc[0]]["lap_end_t"].dropna()
        if len(w):
            end = float(w.max())
    if np.isnan(end):
        end = float(laps["lap_end_t"].max())
    n = int(np.floor((end - start) * hz + 1e-9)) + 1
    return start + np.arange(n) / hz


def _pit_mask(laps_d: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """in_pit: [pit_in_t of an in-lap, pit_out_t of the following out-lap]."""
    mask = np.zeros(len(grid), dtype=bool)
    outs = laps_d[laps_d["pit_out"].fillna(False).astype(bool)].set_index("lap")["pit_out_t"]
    for row in laps_d[laps_d["pit_in"].fillna(False).astype(bool)].itertuples():
        if pd.isna(row.pit_in_t):
            continue
        end = outs.get(row.lap + 1, np.nan)
        end = np.inf if pd.isna(end) else float(end)
        mask |= (grid >= row.pit_in_t) & (grid < end)
    return mask


def _lerp(v: np.ndarray, lo: np.ndarray, hi: np.ndarray, w: np.ndarray) -> np.ndarray:
    return v[lo] * (1 - w) + v[hi] * w


def _lap_length(telemetry: pd.DataFrame) -> float:
    """Median over laps of the largest ``dist_m`` (telemetry stops just short of the line)."""
    g = telemetry.groupby(["driver", "lap"])["dist_m"]
    full = g.max()[g.size() >= 10]
    return float(np.median(full if len(full) else g.max()))


def _angles(
    lap: np.ndarray, dist: np.ndarray, refs: dict[int, ReferenceLap], length: float
) -> np.ndarray:
    """Angle of each row against its lap's reference; ``dist`` is rescaled so that the
    lap length maps exactly onto the reference's own length (full turn)."""
    lo, hi = min(refs), max(refs)
    key = np.clip(lap, lo, hi)
    out = np.empty(len(dist))
    for k in np.unique(key):
        m = key == k
        ref = refs[int(k)]
        out[m] = angle_at(ref, dist[m] * (ref.dist_m[-1] / length))
    return out


def build_frames(
    telemetry: pd.DataFrame,
    laps_flagged: pd.DataFrame,
    results: pd.DataFrame,
    refs: dict[int, ReferenceLap],
    hz: float = 4.0,
    hold_s: float = 2.0,
) -> pd.DataFrame:
    """One row per (grid time, driver).

    Positions are linearly interpolated between telemetry samples at most ``hold_s``
    apart; across a longer gap the car holds its last position and is ``stale``.
    ``lap`` is derived from cumulative distance, so it changes in the same frame as the
    angle wraps. A car that stops reporting and is not classified-running is emitted
    once with ``retired=True`` and then dropped. The final frame of a car that completes
    the last lap lies on the line and reads ``lap = total_laps + 1``, angle 0.
    """
    grid = _grid(laps_flagged, results, hz)
    length = _lap_length(telemetry)
    status = dict(zip(results["driver"], results["status"], strict=False))

    parts, progress = [], []
    for code, tel in telemetry.groupby("driver", sort=True):
        tel = tel.sort_values("t")
        ts = tel["t"].to_numpy(float)
        ts, uniq = np.unique(ts, return_index=True)
        tel = tel.iloc[uniq]
        n = len(ts)
        cum = np.maximum.accumulate(
            (tel["lap"].to_numpy(float) - 1) * length + tel["dist_m"].to_numpy(float)
        )
        hi = np.searchsorted(ts, grid, side="left")
        exact = (hi < n) & (ts[np.minimum(hi, n - 1)] == grid)
        lo_i = hi - 1
        hi_i = hi.copy()
        w = np.zeros(len(grid))
        stale = np.zeros(len(grid), dtype=bool)

        before = hi == 0
        after = hi >= n
        mid = ~before & ~after & ~exact
        lo_i[before] = 0
        hi_i[before] = 0
        stale[before] = True
        lo_i[after] = n - 1
        hi_i[after] = n - 1
        stale[after] = True
        lo_i[exact] = hi[exact]
        mm = np.flatnonzero(mid)
        gap = ts[hi_i[mm]] - ts[lo_i[mm]]
        ok = gap <= hold_s
        hold = mm[~ok]
        hi_i[hold] = lo_i[hold]
        stale[hold] = True
        live = mm[ok]
        w[live] = (grid[live] - ts[lo_i[live]]) / (ts[hi_i[live]] - ts[lo_i[live]])

        c = _lerp(cum, lo_i, hi_i, w)
        lap = (np.floor(c / length + 1e-12).astype(int) + 1).clip(min=1)
        dist = np.clip(c - (lap - 1) * length, 0.0, None)
        angle = _angles(lap, dist, refs, length)
        x = _lerp(tel["x"].to_numpy(float), lo_i, hi_i, w) * XY_TO_M
        y = _lerp(tel["y"].to_numpy(float), lo_i, hi_i, w) * XY_TO_M

        classified = _is_classified(status.get(code, "Finished"))
        retired = np.zeros(len(grid), dtype=bool)
        keep = np.ones(len(grid), dtype=bool)
        if not classified:
            past = np.flatnonzero(grid > ts[-1])
            if len(past):
                retired[past[0]] = True
                keep[past[0] + 1 :] = False

        prog = (lap - 1) + angle / TWO_PI
        prog[~keep | retired] = np.nan
        progress.append(prog)
        laps_d = laps_flagged[laps_flagged["driver"] == code]
        parts.append(pd.DataFrame({
            "t": grid, "driver": code, "lap": lap, "dist_m": dist, "angle": angle,
            "x": x, "y": y, "in_pit": _pit_mask(laps_d, grid) & ~retired,
            "retired": retired, "stale": stale | retired, "_keep": keep,
        }))

    if not parts:
        raise ValueError("no telemetry")
    leader = np.nanmax(np.vstack(progress), axis=0)
    for df, prog in zip(parts, progress, strict=True):
        down = np.floor(leader - prog + 1e-9)
        df["laps_down"] = np.nan_to_num(down, nan=0.0).clip(min=0).astype(int)
    out = pd.concat(parts, ignore_index=True)
    out = out[out.pop("_keep")]
    out = out.sort_values(["t", "driver"], kind="stable").reset_index(drop=True)
    return out[
        ["t", "driver", "lap", "dist_m", "angle", "x", "y",
         "in_pit", "laps_down", "retired", "stale"]
    ]
