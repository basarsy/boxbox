"""Per-car replay frames on a fixed time grid, positions mapped onto the time-based circle."""

import numpy as np
import pandas as pd

from boxbox.features.circle import TWO_PI, ReferenceLap, angle_at

PIT_CAP_S = 40.0  # last-resort bound on a stop with neither an exit stamp nor an out-lap
GRID_TAIL_S = 120.0  # most the grid runs past the winner's finish, for the cars behind
XY_TO_M = 0.1  # OpenF1 x/y are decimetres


def _is_classified(status) -> bool:
    s = "" if status is None or (isinstance(status, float) and np.isnan(status)) else str(status)
    return s in ("Finished", "Lapped") or s.startswith("+")


def _grid(laps: pd.DataFrame, results: pd.DataFrame, hz: float) -> np.ndarray:
    start = float(laps.loc[laps["lap"] == 1, "lap_start_t"].min())
    winner = results.loc[results["position"] == 1, "driver"]
    win_end = float("nan")
    if len(winner):
        w = laps[laps["driver"] == winner.iloc[0]]["lap_end_t"].dropna()
        if len(w):
            win_end = float(w.max())
    if np.isnan(win_end):
        end = float(laps["lap_end_t"].max())
    else:
        # run on until the last classified car has crossed the line, but not indefinitely
        running = results.loc[results["status"].map(_is_classified), "driver"]
        ends = laps[laps["driver"].isin(running)]["lap_end_t"].dropna()
        end = min(float(ends.max()), win_end + GRID_TAIL_S) if len(ends) else win_end
        end = max(end, win_end)
    n = int(np.floor((end - start) * hz + 1e-9)) + 1
    return start + np.arange(n) / hz


def _pit_mask(laps_d: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    """in_pit: [pit_in_t, exit stamp] of each in-lap. Never open-ended: without an exit
    stamp it ends at the next out-lap's pit_out_t, else ``PIT_CAP_S`` after entry."""
    mask = np.zeros(len(grid), dtype=bool)
    outs = laps_d[laps_d["pit_out"].fillna(False).astype(bool)].set_index("lap")["pit_out_t"]
    for row in laps_d[laps_d["pit_in"].fillna(False).astype(bool)].itertuples():
        if pd.isna(row.pit_in_t):
            continue
        exit_t = getattr(row, "pit_exit_t", np.nan)
        if pd.isna(exit_t):
            exit_t = outs.get(row.lap + 1, np.nan)
        end = row.pit_in_t + PIT_CAP_S if pd.isna(exit_t) else float(exit_t)
        mask |= (grid >= row.pit_in_t) & (grid <= max(end, row.pit_in_t))
    return mask


def _pit_geometry(laps_d: pd.DataFrame, lap: np.ndarray, dist: np.ndarray,
                  entry_m: float, exit_m: float) -> np.ndarray:
    mask = np.zeros(len(lap), dtype=bool)
    if not np.isnan(entry_m):
        ins = laps_d.loc[laps_d["pit_in"].fillna(False).astype(bool), "lap"].to_numpy()
        mask |= np.isin(lap, ins) & (dist >= entry_m)
    if not np.isnan(exit_m):
        outs = laps_d.loc[laps_d["pit_out"].fillna(False).astype(bool), "lap"].to_numpy()
        mask |= np.isin(lap, outs) & (dist <= exit_m)
    return mask


def _lerp(v: np.ndarray, lo: np.ndarray, hi: np.ndarray, w: np.ndarray) -> np.ndarray:
    return v[lo] * (1 - w) + v[hi] * w


def _lap_distances(tel: pd.DataFrame, laps_d: pd.DataFrame, default: float = 1.0) -> np.ndarray:
    """Per-sample length D_k of the sample's own lap.

    Telemetry stops one sample short of the line and the next lap starts one sample past
    it, so D_k = (last dist) + (median per-sample step) - (first dist of the next lap).
    Laps that were never completed (no lap_end_t) are cut short, so they use the median
    D of the car's completed laps instead.
    """
    g = tel.groupby("lap")["dist_m"]
    last, first = g.max(), g.min()
    step = tel["dist_m"].groupby(tel["lap"]).diff().groupby(tel["lap"]).median().fillna(0.0)
    nxt = first.reindex(last.index + 1).to_numpy()
    d = last + step.reindex(last.index)
    d = d - pd.Series(np.nan_to_num(nxt, nan=0.0), index=last.index)
    d = np.maximum(d, last)
    done = set(laps_d.loc[laps_d["lap_end_t"].notna(), "lap"])
    ok = d[d.index.isin(done)]
    fallback = float(ok.median()) if len(ok) else float(d.max())
    d = d.where(d.index.isin(done), np.maximum(d, fallback))
    # a lap with one sample (or none usable) has no measurable length: never divide by it
    good = d[np.isfinite(d) & (d > 0)]
    d = d.where(np.isfinite(d) & (d > 0), float(good.median()) if len(good) else default)
    return d.reindex(tel["lap"]).to_numpy(float)


def _angles(lap: np.ndarray, frac: np.ndarray, refs: dict[int, ReferenceLap]) -> np.ndarray:
    """Angle of each row against its lap's reference; ``frac`` is the fraction of the
    row's own lap covered, so a whole lap always maps onto a full turn."""
    lo, hi = min(refs), max(refs)
    key = np.clip(lap, lo, hi)
    out = np.empty(len(frac))
    for k in np.unique(key):
        m = key == k
        ref = refs[int(k)]
        out[m] = angle_at(ref, frac[m] * ref.dist_m[-1])
    return out


def build_frames(
    telemetry: pd.DataFrame,
    laps_flagged: pd.DataFrame,
    results: pd.DataFrame,
    refs: dict[int, ReferenceLap],
    hz: float = 4.0,
    hold_s: float = 2.0,
    pit_entry_m: float = float("nan"),
    pit_exit_m: float = float("nan"),
) -> pd.DataFrame:
    """One row per (grid time, driver).

    Positions are linearly interpolated between telemetry samples at most ``hold_s``
    apart; across a longer gap the car holds its last position and is ``stale``.
    Progress is measured per lap: ``(lap - 1) + dist_m / D_k`` where D_k is that lap's own
    distance, so laps of differing measured length neither freeze nor jump at the line.
    ``lap`` is derived from this progress, so it changes in the same frame as the angle
    wraps. A car that stops reporting and is not classified-running is emitted once with
    ``retired=True`` and then dropped. Where two telemetry rows share a ``t`` (lap
    boundaries), the first in stable ``t`` order is kept.

    ``in_pit`` is the OpenF1 pit window (entry to exit stamp), unioned with a geometric one when
    ``pit_entry_m``/``pit_exit_m`` are given: an in-lap past the pit entry, or an out-lap before
    the pit exit. OpenF1's stamps can lag the real stop by tens of seconds.
    """
    grid = _grid(laps_flagged, results, hz)
    status = dict(zip(results["driver"], results["status"], strict=False))
    default_d = float(telemetry.groupby(["driver", "lap"])["dist_m"].max().median())
    if not default_d > 0:
        default_d = 1.0

    parts, progress = [], []
    for code, tel in telemetry.groupby("driver", sort=True):
        tel = tel.sort_values("t", kind="stable")
        ts = tel["t"].to_numpy(float)
        ts, uniq = np.unique(ts, return_index=True)
        tel = tel.iloc[uniq]
        n = len(ts)
        laps_d = laps_flagged[laps_flagged["driver"] == code]
        d_k = _lap_distances(tel, laps_d, default_d)
        cum = np.maximum.accumulate(
            (tel["lap"].to_numpy(float) - 1)
            + np.clip(tel["dist_m"].to_numpy(float) / d_k, 0.0, 1.0)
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
        lap = (np.floor(c + 1e-9).astype(int) + 1).clip(min=1)
        frac = np.clip(c - (lap - 1), 0.0, 1.0)
        dist = frac * _lerp(d_k, lo_i, hi_i, w)
        angle = _angles(lap, frac, refs)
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
        done = laps_d.dropna(subset=["lap_end_t"])
        if classified and len(done):
            # a car that has taken the flag has covered its full laps, even though its
            # last telemetry sample sits just short of the line
            fin = grid >= float(done["lap_end_t"].max())
            prog[fin] = np.maximum(prog[fin], float(done["lap"].max()))
        prog[~keep | retired] = np.nan
        progress.append(prog)
        parts.append(pd.DataFrame({
            "t": grid, "driver": code, "lap": lap, "dist_m": dist, "angle": angle,
            "x": x, "y": y,
            "in_pit": (_pit_mask(laps_d, grid) | _pit_geometry(laps_d, lap, dist, pit_entry_m, pit_exit_m))
            & ~retired,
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
