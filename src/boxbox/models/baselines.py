"""The baselines the lap-time model must beat, plus the shared scoring protocol.

Protocol (see docs/specs/2026-12-13-laptime-model-design.md): in each test race the model/baseline sees
usable laps up to ``cal_lap`` (a "calibration window", what an engine would have observed by the first
decision point) and is scored on usable laps after it, for drivers with enough calibration laps.
"""

import numpy as np
import pandas as pd

DRY = ["SOFT", "MEDIUM", "HARD"]
OUTLIER_S = 5.0  # drop laps this far from the driver's race median when fitting the fuel slope
Z50, Z90 = 0.6744897501960817, 1.6448536269514722


def split_calibration(race: pd.DataFrame, cal_lap: int = 11, min_cal_laps: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    u = race[race["usable"]]
    cal = u[u["lap"] <= cal_lap]
    score = u[u["lap"] > cal_lap]
    n = cal.groupby("driver").size()
    keep = n[n >= min_cal_laps].index
    return cal[cal["driver"].isin(keep)], score[score["driver"].isin(keep)]


def persistence(cal: pd.DataFrame, score: pd.DataFrame) -> np.ndarray:
    """B0: each driver's median calibration lap, held flat."""
    med = cal.groupby("driver")["lap_time_s"].median()
    return score["driver"].map(med).to_numpy(dtype=float)


def fit_fuel_coef(train: pd.DataFrame) -> float:
    """Seconds per unit of ``fuel_frac`` (a full race's worth of fuel), by least squares within race and driver."""
    d = train[train["usable"] & train["compound"].isin(DRY)].reset_index(drop=True)
    g = d.groupby(["race", "driver"])
    y = d["lap_time_s"] - g["lap_time_s"].transform("median")
    d = d[y.abs() < OUTLIER_S]
    y = y[d.index]
    x = d["fuel_frac"] - d.groupby(["race", "driver"])["fuel_frac"].transform("mean")
    y = y - y.groupby([d["race"], d["driver"]]).transform("mean")
    return float((x * y).sum() / (x * x).sum())


def persistence_plus_fuel(cal: pd.DataFrame, score: pd.DataFrame, fuel_coef: float) -> np.ndarray:
    """B1: B0 plus the fuel burn-off, so only degradation and noise are left unexplained."""
    base = persistence(cal, score)
    mean_frac = cal.groupby("driver")["fuel_frac"].mean()
    ref = score["driver"].map(mean_frac).to_numpy(dtype=float)
    return base + fuel_coef * (score["fuel_frac"].to_numpy(dtype=float) - ref)


def metrics(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray | None = None) -> dict[str, float]:
    err = y - mu
    out = {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err**2).mean())), "n": len(y)}
    if sigma is not None:
        z = np.abs(err) / sigma
        out["nll"] = float(np.mean(0.5 * np.log(2 * np.pi * sigma**2) + 0.5 * (err / sigma) ** 2))
        out["cov50"] = float((z <= Z50).mean())
        out["cov90"] = float((z <= Z90).mean())
    return out
