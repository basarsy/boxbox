"""Track layout: mini-sectors, corners, pit lane, DRS zones and centreline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PIT_DEVIATION_M = 10.0  # pit lanes run ~15 m or more from the racing line; racing lines differ by < 6 m
PIT_MIN_RUN = 3  # consecutive off-track samples needed to call a pit lane
DRS_OPEN_CODE = 10
DRS_BIN_M = 5.0
DRS_FLOOR_FRACTION = 0.2  # below this in the busiest bin there is no DRS zone at all
DRS_MERGE_GAP_M = 50.0
DRS_MIN_ZONE_M = 50.0
DRS_MIN_FRACTION = 0.5  # of the busiest bin: DRS only opens for cars within 1 s, so absolute rates are low


@dataclass
class Corner:
    number: int
    letter: str
    dist_m: float


@dataclass
class MiniSector:
    index: int
    start_m: float
    end_m: float
    kind: str  # slow | medium | fast | straight | traction


@dataclass
class TrackLayout:
    lap_length_m: float
    centre_dist: np.ndarray
    centre_x: np.ndarray  # metres
    centre_y: np.ndarray  # metres
    corners: list[Corner]
    mini_sectors: list[MiniSector]
    pit_entry_m: float
    pit_exit_m: float
    drs_zones: list[tuple[float, float]]


def _sector_kind(seg: pd.DataFrame) -> str:
    if seg.empty:
        return "medium"
    if (seg["throttle"] >= 98).mean() >= 0.8:
        return "straight"
    vmin = seg["speed"].min()
    if vmin < 120:
        return "slow"
    return "medium" if vmin < 200 else "fast"


def _mini_sectors(ref: pd.DataFrame, length: float, n: int) -> list[MiniSector]:
    edges = np.linspace(0.0, length, n + 1)
    edges[-1] = length
    raw = []
    for i in range(n):
        lo, hi = edges[i], edges[i + 1]
        mask = (ref["dist_m"] >= lo) & (
            (ref["dist_m"] <= hi) if i == n - 1 else (ref["dist_m"] < hi)
        )
        raw.append(_sector_kind(ref[mask]))
    kinds = list(raw)
    for i in range(1, n):
        if raw[i - 1] == "slow" and raw[i] != "straight" and raw[i] != "slow":
            kinds[i] = "traction"
    return [MiniSector(i, float(edges[i]), float(edges[i + 1]), kinds[i]) for i in range(n)]


def _deviation(lap: pd.DataFrame, cx: np.ndarray, cy: np.ndarray, scale: float) -> tuple:
    """Distance of each lap sample (metres) to the centreline polyline, plus its ``dist_m``.

    Distances are to the line segments, not just the vertices, so a coarsely sampled
    centreline does not add phantom deviation. Samples or vertices with NaN x/y are dropped.
    """
    x = lap["x"].to_numpy(float) * scale
    y = lap["y"].to_numpy(float) * scale
    d = lap["dist_m"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(d)
    x, y, d = x[ok], y[ok], d[ok]
    v = np.isfinite(cx) & np.isfinite(cy)
    ax, ay = cx[v][:-1], cy[v][:-1]
    bx, by = cx[v][1:], cy[v][1:]
    if len(ax) == 0 or len(x) == 0:
        return d, np.full(len(d), np.inf)
    ex, ey = bx - ax, by - ay
    len2 = ex * ex + ey * ey
    px, py = x[:, None] - ax[None, :], y[:, None] - ay[None, :]
    u = np.divide(px * ex + py * ey, len2, out=np.zeros_like(px), where=len2 > 0)
    u = np.clip(u, 0.0, 1.0)
    dev = np.sqrt((px - u * ex) ** 2 + (py - u * ey) ** 2).min(axis=1)
    return d, dev


def _pit_points(in_laps, out_laps, cx, cy, scale) -> tuple[float, float]:
    """Entry = start of the run of off-track samples that lasts to the end of an in-lap;
    exit = end of the run of off-track samples at the start of an out-lap."""
    entries, exits = [], []
    for lap in in_laps:
        if lap.empty:
            continue
        dist, dev = _deviation(lap, cx, cy, scale)
        near = np.flatnonzero(dev <= PIT_DEVIATION_M)
        k = (near[-1] + 1) if near.size else 0
        if len(dist) - k >= PIT_MIN_RUN:
            entries.append(dist[k])
    for lap in out_laps:
        if lap.empty:
            continue
        dist, dev = _deviation(lap, cx, cy, scale)
        near = np.flatnonzero(dev <= PIT_DEVIATION_M)
        k = near[0] if near.size else len(dist)
        if k >= PIT_MIN_RUN and k < len(dist):
            exits.append(dist[k])
    return (
        float(np.median(entries)) if entries else float("nan"),
        float(np.median(exits)) if exits else float("nan"),
    )


def _drs_zones(drs_laps: list[pd.DataFrame], length: float) -> list[tuple[float, float]]:
    frames = [f for f in drs_laps if not f.empty]
    if not frames:
        return []
    df = pd.concat(frames)
    drs = pd.to_numeric(df["drs"], errors="coerce")
    if drs.notna().sum() == 0:
        return []
    bins = (df["dist_m"].to_numpy(float) // DRS_BIN_M).astype(int)
    is_open = (drs >= DRS_OPEN_CODE).to_numpy(float)
    nb = int(bins.max()) + 1
    total = np.bincount(bins, minlength=nb)
    opened = np.bincount(bins, weights=is_open, minlength=nb)
    frac = np.divide(opened, total, out=np.zeros(nb), where=total > 0)
    flags = (frac >= DRS_MIN_FRACTION * frac.max()) if frac.max() >= DRS_FLOOR_FRACTION else np.zeros(nb, dtype=bool)
    zones: list[tuple[float, float]] = []
    start = None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            zones.append((start * DRS_BIN_M, i * DRS_BIN_M))
            start = None
    if start is not None:
        zones.append((start * DRS_BIN_M, min(nb * DRS_BIN_M, length)))
    merged: list[tuple[float, float]] = []
    for a, b in zones:  # close small holes left by sparse samples, then drop slivers
        if merged and a - merged[-1][1] <= DRS_MERGE_GAP_M:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if b - a >= DRS_MIN_ZONE_M]


def build_layout(
    ref_lap: pd.DataFrame,
    corners: pd.DataFrame,
    in_laps: list[pd.DataFrame],
    out_laps: list[pd.DataFrame],
    drs_laps: list[pd.DataFrame],
    n_mini: int = 25,
    xy_scale: float = 0.1,
) -> TrackLayout:
    """Build a layout. ``xy_scale`` converts input x/y to metres (OpenF1: 0.1)."""
    ref = ref_lap.sort_values("dist_m").reset_index(drop=True)
    length = float(ref["dist_m"].max())
    cx = ref["x"].to_numpy(float) * xy_scale
    cy = ref["y"].to_numpy(float) * xy_scale
    pit_in, pit_out = _pit_points(in_laps, out_laps, cx, cy, xy_scale)
    corner_list = [
        Corner(int(r.number), "" if pd.isna(r.letter) else str(r.letter), float(r.dist_m))
        for r in corners.itertuples()
    ]
    return TrackLayout(
        lap_length_m=length,
        centre_dist=ref["dist_m"].to_numpy(float),
        centre_x=cx,
        centre_y=cy,
        corners=corner_list,
        mini_sectors=_mini_sectors(ref, length, n_mini),
        pit_entry_m=pit_in,
        pit_exit_m=pit_out,
        drs_zones=_drs_zones(drs_laps, length),
    )


def _f(v: float) -> float | None:
    return None if v is None or np.isnan(v) else float(v)


def layout_to_dict(l: TrackLayout) -> dict:
    return {
        "lap_length_m": float(l.lap_length_m),
        "centre_dist": l.centre_dist.tolist(),
        "centre_x": l.centre_x.tolist(),
        "centre_y": l.centre_y.tolist(),
        "corners": [
            {"number": c.number, "letter": c.letter, "dist_m": c.dist_m} for c in l.corners
        ],
        "mini_sectors": [
            {"index": s.index, "start_m": s.start_m, "end_m": s.end_m, "kind": s.kind}
            for s in l.mini_sectors
        ],
        "pit_entry_m": _f(l.pit_entry_m),
        "pit_exit_m": _f(l.pit_exit_m),
        "drs_zones": [[a, b] for a, b in l.drs_zones],
    }


def layout_from_dict(d: dict) -> TrackLayout:
    nan = float("nan")
    return TrackLayout(
        lap_length_m=float(d["lap_length_m"]),
        centre_dist=np.asarray(d["centre_dist"], float),
        centre_x=np.asarray(d["centre_x"], float),
        centre_y=np.asarray(d["centre_y"], float),
        corners=[Corner(**c) for c in d["corners"]],
        mini_sectors=[MiniSector(**s) for s in d["mini_sectors"]],
        pit_entry_m=nan if d["pit_entry_m"] is None else float(d["pit_entry_m"]),
        pit_exit_m=nan if d["pit_exit_m"] is None else float(d["pit_exit_m"]),
        drs_zones=[(float(a), float(b)) for a, b in d["drs_zones"]],
    )
