"""Walk-forward evaluation of the lap-time model against the baselines (protocol: see baselines.py)."""

import numpy as np
import pandas as pd

from boxbox.data.store import RaceKey
from boxbox.models.baselines import (
    fit_fuel_coef,
    metrics,
    persistence,
    persistence_plus_fuel,
    split_calibration,
)
from boxbox.models.dataset import race_id
from boxbox.models.laptime import LapTimeModel
from boxbox.models.split import assert_no_leakage, train_races


def _keys(rows: pd.DataFrame) -> list[RaceKey]:
    return sorted(RaceKey(int(s), int(r)) for s, r in rows[["season", "round"]].drop_duplicates().itertuples(index=False))


def evaluate(
    rows: pd.DataFrame, test: list[RaceKey], mode: str = "fixed", steps: int = 1500, seed: int = 0, cal_lap: int = 11,
    model_kwargs: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Score B0, B1 and the model on each test race. Returns (per-race metrics, race -> training race ids).

    ``fixed``: one model per call, trained on everything before the first test race (cheap, conservative).
    ``walk``: one model per test race, trained on everything before that race (spec §6.4).
    """
    if mode not in ("fixed", "walk"):
        raise ValueError(f"mode must be 'fixed' or 'walk', got {mode!r}")
    all_races = _keys(rows)
    groups = [sorted(test)] if mode == "fixed" else [[k] for k in sorted(test)]
    out, trained = [], {}
    for group in groups:
        train = train_races(group[0], all_races)
        if not train:
            raise ValueError(f"no training races before {group[0]}")
        for k in group:
            assert_no_leakage(train, k)
        ids = [race_id(k) for k in train]
        tr = rows[rows["race"].isin(ids)].reset_index(drop=True)
        coef = fit_fuel_coef(tr)
        model = LapTimeModel(seed=seed, **(model_kwargs or {})).fit(tr, steps=steps)
        for k in group:
            trained[race_id(k)] = ids
            race = rows[rows["race"] == race_id(k)]
            cal, score = split_calibration(race, cal_lap=cal_lap)
            y = score["lap_time_s"].to_numpy(dtype=float)
            model.calibrate(cal)
            mu, sigma = model.predict(score)
            for method, m in (
                ("B0", metrics(y, persistence(cal, score))),
                ("B1", metrics(y, persistence_plus_fuel(cal, score, coef))),
                ("model", metrics(y, mu, sigma)),
            ):
                out.append({"race": race_id(k), "track": race["track"].iloc[0], "method": method, **m})
    return pd.DataFrame(out), trained


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """Lap-weighted mean of every metric per method."""
    cols = [c for c in ("mae", "rmse", "nll", "cov50", "cov90") if c in res.columns]
    rows = {}
    for method, g in res.groupby("method", sort=False):
        rows[method] = {c: float(np.average(g[c], weights=g["n"])) for c in cols if g[c].notna().all()} | {"n": int(g["n"].sum())}
    return pd.DataFrame(rows).T
