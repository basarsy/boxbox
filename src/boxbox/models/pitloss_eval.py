"""Baselines, metrics and walk-forward scoring for the pit-loss model (design §Evaluation).

Each scored stop is predicted at its own in-lap ``D`` from training races plus the stops of the same race whose
loss is already known (in-lap ``<= D - 7``: the loss uses the driver's pace up to six laps after the stop).
"""

import numpy as np
import pandas as pd

from boxbox.data.store import RaceKey
from boxbox.models.pitloss import PitLossModel
from boxbox.models.split import assert_no_leakage, train_races

KNOWN_AFTER_LAPS = 7
MIN_RACE_GREEN = 3
GARAGE_S = 120.0
CRPS_LEVELS = np.linspace(0.05, 0.95, 19)
EVAL_LEVELS = np.concatenate([[0.05, 0.25, 0.5, 0.75, 0.95], CRPS_LEVELS])


def known_before(race_stops: pd.DataFrame, decision_lap: int) -> pd.DataFrame:
    return race_stops[race_stops["lap"] <= decision_lap - KNOWN_AFTER_LAPS]


def crps_from_quantiles(y: float, qs: np.ndarray, levels: np.ndarray) -> float:
    """Twice the mean pinball loss over ``levels``: a quantile-grid approximation of the CRPS."""
    u = y - np.asarray(qs, dtype=float)
    return float(2 * np.mean(np.maximum(levels * u, (levels - 1) * u)))


def b0(train: pd.DataFrame, status: str) -> float:
    """B0: the median training stop with this status."""
    return float(train.loc[train["status"] == status, "loss_s"].median())


def _ratio(train: pd.DataFrame, status: str) -> float:
    return 1.0 if status == "green" else b0(train, status) / b0(train, "green")


def b1(train: pd.DataFrame, track: str, status: str, known: pd.DataFrame) -> float:
    """B1: the race's median known green stop (if >= 3), else the track's median green stop, else the global one;
    times the pooled status ratio for SC/VSC."""
    kg = known.loc[known["status"] == "green", "loss_s"] if len(known) else pd.Series(dtype=float)
    green = train[train["status"] == "green"]
    if len(kg) >= MIN_RACE_GREEN:
        base = float(kg.median())
    elif (green["track"] == track).any():
        base = float(green.loc[green["track"] == track, "loss_s"].median())
    else:
        base = float(green["loss_s"].median())
    return base * _ratio(train, status)


def _race_green_median(stops: pd.DataFrame) -> pd.Series:
    g = stops[stops["status"] == "green"].groupby("race")["loss_s"]
    m = g.median()
    return m[g.size() >= MIN_RACE_GREEN]


def _baseline_tables(train: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Quantiles of what each baseline gets wrong in training, so B0/B1 have intervals and a CRPS too."""
    med = train["race"].map(_race_green_median(train))
    out = {"B0": {}, "B1": {}}
    for st in ("green", "vsc", "sc"):
        s = train["status"] == st
        loss = train.loc[s, "loss_s"]
        out["B0"][st] = np.quantile(loss, EVAL_LEVELS) - b0(train, st) if s.any() else np.zeros(len(EVAL_LEVELS))
        r = (loss - _ratio(train, st) * med[s]).dropna()
        out["B1"][st] = np.quantile(r, EVAL_LEVELS) if len(r) else out["B0"][st]
    for tabs in out.values():  # centre each table so the baseline's median prediction is its point
        for st, q in tabs.items():
            tabs[st] = q - q[2]
    return out


SCORED = ("ok", "transition", "mixed")


def _scored(race: pd.DataFrame) -> pd.DataFrame:
    """The race's measurable stops (normal and transition) minus garage work: a residual over the race's own
    median normal green stop (or transition one, if it has none) above ``GARAGE_S``."""
    sc = race[race["reason"].isin(SCORED)]
    g = sc.loc[(sc["status"] == "green") & (sc["reason"] == "ok"), "loss_s"]
    if not len(g):
        g = sc.loc[sc["status"] == "green", "loss_s"]
    if len(g):
        sc = sc[sc["loss_s"] - g.median() <= GARAGE_S]
    return sc


def _keys(stops: pd.DataFrame) -> list[RaceKey]:
    return sorted(RaceKey(int(s), int(r)) for s, r in stops[["season", "round"]].drop_duplicates().itertuples(index=False))


def _row(stop, method: str, qs: np.ndarray) -> dict:
    y, q = float(stop.loss_s), qs
    return {"race": stop.race, "track": stop.track, "status": stop.status, "kind": stop.reason, "lap": int(stop.lap), "y": y,
            "method": method, "pred": float(q[2]), "crps": crps_from_quantiles(y, q[5:], CRPS_LEVELS),
            "in50": bool(q[1] <= y <= q[3]), "in90": bool(q[0] <= y <= q[4])}


def evaluate_pitloss(stops: pd.DataFrame, test: list[RaceKey], mode: str = "fixed", calibrated: bool = True,
                     model_kwargs: dict | None = None) -> pd.DataFrame:
    """One row per scored stop and method (B0, B1, model). ``fixed``: one fit per call, on everything before the
    first test race; ``walk``: one fit per test race (spec §6.4)."""
    if mode not in ("fixed", "walk"):
        raise ValueError(f"mode must be 'fixed' or 'walk', got {mode!r}")
    all_races = _keys(stops)
    key = list(zip(stops["season"].astype(int), stops["round"].astype(int), strict=True))
    groups = [sorted(test)] if mode == "fixed" else [[k] for k in sorted(test)]
    out = []
    for group in groups:
        train_keys = set(train_races(group[0], all_races))
        if not train_keys:
            raise ValueError(f"no training races before {group[0]}")
        for k in group:
            assert_no_leakage(sorted(train_keys), k)
        in_train = np.array([RaceKey(*x) in train_keys for x in key], dtype=bool)
        train = stops[in_train & (stops["reason"] == "ok").to_numpy()]
        model = PitLossModel(**(model_kwargs or {})).fit(train)
        tables = _baseline_tables(train[train["loss_s"] - train["race"].map(_race_green_median(train)).fillna(0) <= GARAGE_S])
        for k in group:
            race = stops[(stops["season"] == k.season) & (stops["round"] == k.round)]
            ok = race[race["reason"] == "ok"]
            for stop in _scored(race).itertuples(index=False):
                known = known_before(ok, stop.lap) if calibrated else ok.iloc[:0]
                model.calibrate(known)
                out.append(_row(stop, "model", model.quantiles(stop.track, stop.era, stop.status, EVAL_LEVELS)))
                out.append(_row(stop, "B0", b0(train, stop.status) + tables["B0"][stop.status]))
                out.append(_row(stop, "B1", b1(train, stop.track, stop.status, known) + tables["B1"][stop.status]))
    return pd.DataFrame(out)


def summarize_pitloss(res: pd.DataFrame, kind: str = "ok") -> pd.DataFrame:
    """MAE of the median, CRPS and interval coverage by method and status, for one kind of stop."""
    res = res[res["kind"] == kind]
    g = res.assign(err=(res["y"] - res["pred"]).abs()).groupby(["method", "status"])
    return pd.DataFrame({"mae": g["err"].mean(), "crps": g["crps"].mean(), "cov50": g["in50"].mean(),
                         "cov90": g["in90"].mean(), "n": g.size()})
