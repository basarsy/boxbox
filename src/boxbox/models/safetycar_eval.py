"""Walk-forward evaluation of the safety-car model against simple baselines (design: 2026-12-16-safetycar-model).

Every at-risk lap of a test race is scored one step ahead, given the true history up to that lap.

- B0: constant per-kind rate per at-risk lap from the training races.
- B1: B0 split into lap 1 and the other laps (the baseline to beat).
- B2: each track's own rate, B0 for an unseen track.

B1 and B2 add ``PSEUDO_LAPS`` laps at the B0 rate to each cell, so a kind never seen in a cell does not get
probability 0 (infinite log loss).
"""

import numpy as np
import pandas as pd

from boxbox.data.store import RaceKey
from boxbox.models.safetycar import KINDS, SafetyCarModel
from boxbox.models.split import assert_no_leakage, train_races

PSEUDO_LAPS = 5.0
METHODS = ("B0", "B1", "B2", "model")
P_COLS = ["p_none", "p_sc", "p_vsc", "p_red"]


def _counts(train: pd.DataFrame, key: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    c = pd.crosstab(key, train["y"]).reindex(columns=list(KINDS), fill_value=0)
    return c, key.value_counts()


def baseline_rates(train: pd.DataFrame, rows: pd.DataFrame, method: str) -> np.ndarray:
    """Per-lap Poisson rates (columns sc, vsc, red) for ``rows`` under baseline ``method``."""
    n = len(train)
    b0 = np.array([(train["y"] == k).sum() / n for k in KINDS])
    if method == "B0":
        return np.tile(b0, (len(rows), 1))
    if method == "B1":
        cell_train, cell_rows = train["lap"] == 1, rows["lap"] == 1
    elif method == "B2":
        cell_train, cell_rows = train["track"].astype(str), rows["track"].astype(str)
    else:
        raise ValueError(method)
    c, laps = _counts(train, pd.Series(np.asarray(cell_train), index=train.index))
    rate = (c.add(PSEUDO_LAPS * b0, axis=1)).div(laps + PSEUDO_LAPS, axis=0)
    out = np.array(rate.reindex(np.asarray(cell_rows)).to_numpy(float), copy=True)
    unseen = np.isnan(out).any(axis=1)
    out[unseen] = b0
    return out


def _probs(lam: np.ndarray) -> np.ndarray:
    tot = lam.sum(axis=1)
    p_none = np.exp(-tot)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(tot[:, None] > 0, (1 - p_none)[:, None] * lam / tot[:, None], 0.0)
    return np.column_stack([p_none, p])


def score(res: pd.DataFrame) -> pd.DataFrame:
    """Add ``logloss`` (−log of the probability of what happened) and ``brier`` (over the 4 outcomes)."""
    res = res.copy()
    p = res[P_COLS].to_numpy(float)
    onehot = np.column_stack([(res["y"] == k).to_numpy(float) for k in ("none", *KINDS)])
    with np.errstate(divide="ignore"):
        res["logloss"] = -np.log((p * onehot).sum(axis=1))
    res["brier"] = ((p - onehot) ** 2).sum(axis=1)
    return res


def evaluate_safetycar(risk: pd.DataFrame, per: pd.DataFrame, test: list[RaceKey], mode: str = "walk",
                       model_kwargs: dict | None = None) -> pd.DataFrame:
    """One row per (method, at-risk lap of a test race). ``res.attrs["coef"]`` holds the model's coefficients per fit."""
    keys = sorted({RaceKey(int(s), int(r)) for s, r in zip(risk["season"], risk["round"], strict=True)})
    rid = risk["race"]
    test = sorted(test)
    frames, coefs, fitted = [], [], None
    for k in test:
        race = f"{k.season}-{k.round:02d}"
        train_keys = train_races(test[0] if mode == "fixed" else k, keys)
        assert_no_leakage(train_keys, k)
        names = {f"{t.season}-{t.round:02d}" for t in train_keys}
        if fitted is None or mode == "walk":
            train = risk[rid.isin(names)]
            fitted = (SafetyCarModel(**(model_kwargs or {})).fit(train, per[per["race"].isin(names)]), train)
            coefs.append({"race": race, "tau": fitted[0].tau, **fitted[0].coef})
        model, train = fitted
        rows = risk[rid == race]
        for method in METHODS:
            if method == "model":
                p = model.hazard_frame(rows)[P_COLS].to_numpy(float)
            else:
                p = _probs(baseline_rates(train, rows, method))
            out = rows[["race", "track", "era", "lap", "y"]].copy()
            out["method"] = method
            out[P_COLS] = p
            frames.append(out)
    res = score(pd.concat(frames, ignore_index=True))
    res.attrs["coef"] = pd.DataFrame(coefs)
    return res


def _count_interval(p_k: np.ndarray, n_sims: int = 20_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = (rng.random((n_sims, len(p_k))) < p_k).sum(axis=1)
    return float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))


def summarize_safetycar(res: pd.DataFrame) -> pd.DataFrame:
    """Per method: mean log loss and Brier, expected vs observed SC and VSC counts with a 90 % interval."""
    out = {}
    for method, g in res.groupby("method"):
        row = {"logloss": g["logloss"].mean(), "brier": g["brier"].mean(), "laps": len(g)}
        for k in ("sc", "vsc"):
            p = g[f"p_{k}"].to_numpy(float)
            row[f"exp_{k}"], row[f"obs_{k}"] = p.sum(), int((g["y"] == k).sum())
            row[f"lo_{k}"], row[f"hi_{k}"] = _count_interval(p)
        out[method] = row
    return pd.DataFrame(out).T.loc[[m for m in METHODS if m in out]]


def bootstrap_diff(res: pd.DataFrame, a: str = "model", b: str = "B1", n: int = 2000,
                   seed: int = 0) -> tuple[float, float, float]:
    """Mean per-lap log-loss difference a − b and its 90 % race-block bootstrap interval."""
    la = res[res["method"] == a].set_index(["race", "lap"])["logloss"]
    lb = res[res["method"] == b].set_index(["race", "lap"])["logloss"]
    d = (la - lb).groupby(level="race").agg(["sum", "size"])
    point = float(d["sum"].sum() / d["size"].sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d["sum"].to_numpy()[idx].sum(axis=1) / d["size"].to_numpy()[idx].sum(axis=1)
    return point, float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))
