"""Pit-loss model (spec §6.1 #2; design: docs/specs/2026-12-16-pitloss-model-design.md).

    green loss = loc + N(0, s^2) + r,     r ~ green residual table
    sc/vsc     = ratio * loc + ratio * N(0, s^2) + r,   r ~ that status's residual table

``loc`` comes from race levels ``m_r`` (median green stop of a training race), fitted as
``m_r = era + track + track_era`` by weighted ridge least squares. ``s`` is the between-race sd ``tau`` for a
seen track (leave-one-race-out, so it is the error a new race actually sees), widened by the between-track sd
for an unseen one. The level prior is a two-normal scale mixture fitted to those out-of-sample errors: most
visits stay near the track's level, a few jump when a pit-lane rule changes (Zandvoort 2025), and the wide part
lets in-race calibration follow such a jump instead of shrinking it away. ``calibrate`` updates ``loc`` and ``s`` from
the race's own green stops (a normal-normal update with heavy-tail discount ``kappa``). Everything the
simulator needs is in ``to_dict``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

STATUSES = ("green", "vsc", "sc")
N_ATOMS = 99
LEVELS = (np.arange(N_ATOMS) + 0.5) / N_ATOMS  # equal-weight atoms of each residual distribution
MIN_RACE_STOPS = 3
MIN_MIX_RACES = 20  # fewer repeat-track races than this: a single normal level prior


def _scale_mixture(z: np.ndarray, w: np.ndarray, iters: int = 200) -> dict[str, list[float]]:
    """Two zero-mean normals fitted by weighted EM to out-of-sample race-level errors: most visits sit near the
    track's level, a few jump (a pit-lane speed-limit change). Falls back to one normal if no wide part is found."""
    sd_all = float(np.sqrt(np.average(z**2, weights=w)))
    s0 = max(1.4826 * float(np.median(np.abs(z))), 1e-3)
    s1, p1 = 3.0 * s0, 0.1
    for _ in range(iters):
        a = (1 - p1) * norm.pdf(z, 0, s0)
        b = p1 * norm.pdf(z, 0, s1)
        r1 = b / np.maximum(a + b, 1e-300)
        p1 = float(np.average(r1, weights=w))
        if p1 < 1e-3 or p1 > 1 - 1e-3:
            break
        s0 = float(np.sqrt(np.sum(w * (1 - r1) * z**2) / np.sum(w * (1 - r1))))
        s1 = float(np.sqrt(np.sum(w * r1 * z**2) / np.sum(w * r1)))
    if not (0.005 <= p1 <= 0.5) or s1 < 1.5 * s0:
        return {"w": [1.0], "sd": [sd_all]}
    return {"w": [1.0 - p1, p1], "sd": [s0, s1]}


class PitLossModel:
    # ridge and kappa were chosen on the dev fold (2025 R9-16, docs/pitloss-model.md); recency 1.0 = no decay won there
    def __init__(self, ridge: float = 1.0, ridge_te: float = 4.0, kappa: float = 4.0, garage_s: float = 120.0,
                 recency: float = 1.0, level_mixture: bool = True):
        self.ridge, self.ridge_te, self.kappa, self.garage_s, self.recency = ridge, ridge_te, kappa, garage_s, recency
        self.level_mixture = level_mixture
        self._cal: tuple[int, float] | None = None
        self.garage_dropped = 0

    # ---- fitting ------------------------------------------------------------------------------------------
    def fit(self, stops: pd.DataFrame) -> PitLossModel:
        d = stops[stops["reason"] == "ok"] if "reason" in stops else stops
        green = d[d["status"] == "green"]
        lv = green.groupby("race").agg(m=("loss_s", "median"), n=("loss_s", "size"), track=("track", "first"),
                                       era=("era", "first"), season=("season", "first"))
        lv = lv[lv["n"] >= MIN_RACE_STOPS]
        self._fit_levels(lv)

        res = green["loss_s"] - green["race"].map(lv["m"])
        garage = res > self.garage_s
        self.garage_dropped = int(garage.sum())
        tables = {"green": res[res.notna() & ~garage].to_numpy(dtype=float)}
        self.ratios = {"green": 1.0}
        for st in ("vsc", "sc"):
            s = d[d["status"] == st]
            ref = s["race"].map(lv["m"]).astype(float)  # an empty map of a string column stays string-typed
            prior = pd.Series([self._prior(t, e)[0] for t, e in zip(s["track"], s["era"], strict=True)],
                              index=s.index, dtype=float)
            ref = ref.fillna(prior)
            ok = (s["loss_s"] - ref) <= self.garage_s
            s, ref = s[ok], ref[ok]
            if len(s):
                self.ratios[st] = float(np.median(s["loss_s"] / ref))
                tables[st] = (s["loss_s"] - self.ratios[st] * ref).to_numpy(dtype=float)
            else:
                self.ratios[st], tables[st] = 1.0, tables["green"]
        self.tables = {st: np.quantile(v, LEVELS) if len(v) else np.zeros(N_ATOMS) for st, v in tables.items()}
        core = self.tables["green"][(LEVELS >= 0.05) & (LEVELS <= 0.95)]
        self.r_var = float(np.var(core))
        self._cal = None
        return self

    def _fit_levels(self, lv: pd.DataFrame) -> None:
        self.eras = sorted(lv["era"].unique())
        self.tracks = sorted(lv["track"].unique())
        te_keys = sorted({f"{t}|{e}" for t, e in zip(lv["track"], lv["era"], strict=True)})
        cols = [("era", e) for e in self.eras] + [("track", t) for t in self.tracks] + [("te", k) for k in te_keys]
        idx = {c: i for i, c in enumerate(cols)}
        X = np.zeros((len(lv), len(cols)))
        for row, (t, e) in enumerate(zip(lv["track"], lv["era"], strict=True)):
            X[row, idx[("era", e)]] = X[row, idx[("track", t)]] = X[row, idx[("te", f"{t}|{e}")]] = 1.0
        age = lv["season"].max() - lv["season"]
        w = np.sqrt(lv["n"].to_numpy(dtype=float)) * self.recency ** age.to_numpy(dtype=float)
        pen = np.array([0.0 if k == "era" else self.ridge if k == "track" else self.ridge_te for k, _ in cols])
        A = X.T @ (w[:, None] * X) + np.diag(pen)
        beta = np.linalg.solve(A, X.T @ (w * lv["m"].to_numpy(dtype=float)))
        self.era_eff = {e: float(beta[idx[("era", e)]]) for e in self.eras}
        self.track_eff = {t: float(beta[idx[("track", t)]]) for t in self.tracks}
        self.te_eff = {k: float(beta[idx[("te", k)]]) for k in te_keys}
        # tau is the *out-of-sample* error of a race level: in-sample residuals are shrunk because each race helped
        # fit its own track term. Ridge leave-one-out residuals are r / (1 - h_ii), with H = X A^-1 X' W. Only
        # races whose track has another visit count, so unseen-track error (sigma_track's job) stays out.
        resid = lv["m"].to_numpy(dtype=float) - X @ beta
        h = np.einsum("ij,ji->i", X, np.linalg.solve(A, X.T)) * w
        loo = resid / np.clip(1.0 - h, 1e-6, None)
        repeat = lv["track"].map(lv["track"].value_counts()).to_numpy() > 1
        self.tau = float(np.sqrt(np.average(loo[repeat] ** 2, weights=w[repeat]))) if repeat.any() else \
            float(np.sqrt(np.average(resid**2, weights=w)))
        self.sigma_track = float(np.std(list(self.track_eff.values()))) if len(self.tracks) > 1 else self.tau
        self.level_mix = _scale_mixture(loo[repeat], w[repeat]) if self.level_mixture and repeat.sum() >= MIN_MIX_RACES else \
            {"w": [1.0], "sd": [self.tau]}

    # ---- prediction ---------------------------------------------------------------------------------------
    def _prior(self, track: str, era: str) -> tuple[float, float]:
        """Prior mean and overall sd of the race level (the sd is only a read-out; ``_components`` is what is used)."""
        mean, comps = self._prior_components(track, era)
        return mean, float(np.sqrt(sum(w * s**2 for w, s in comps)))

    def _prior_components(self, track: str, era: str) -> tuple[float, list[tuple[float, float]]]:
        era_e = self.era_eff.get(era, float(np.mean(list(self.era_eff.values()))))
        mix = list(zip(self.level_mix["w"], self.level_mix["sd"], strict=True))
        if track in self.track_eff:
            return era_e + self.track_eff[track] + self.te_eff.get(f"{track}|{era}", 0.0), mix
        return era_e, [(w, float(np.hypot(s, self.sigma_track))) for w, s in mix]

    def _components(self, track: str, era: str, status: str) -> list[tuple[float, float, float]]:
        """(weight, mean, sd) of each mixture component of the location, after in-race calibration."""
        m0, comps = self._prior_components(track, era)
        if self._cal is None:
            out = [(w, m0, s) for w, s in comps]
        else:
            n, x = self._cal
            v = self.r_var * self.kappa / n  # variance of the observed median as a measure of the level
            lik = [w * norm.pdf(x, m0, np.sqrt(s**2 + v)) for w, s in comps]
            tot = sum(lik) or 1.0
            out = [(li / tot, m0 + s**2 / (s**2 + v) * (x - m0), float(np.sqrt(s**2 * v / (s**2 + v))))
                   for li, (_, s) in zip(lik, comps, strict=True)]
        r = self.ratio(status)
        return [(w, r * m, r * s) for w, m, s in out]

    def calibrate(self, known: pd.DataFrame) -> None:
        """Condition on this race's stops whose loss is already known (only green ones carry the level)."""
        g = known.loc[known["status"] == "green", "loss_s"].dropna() if len(known) else pd.Series(dtype=float)
        self._cal = (len(g), float(g.median())) if len(g) else None

    def location(self, track: str, era: str, status: str) -> tuple[float, float]:
        """Mean and sd of the location (before the per-stop residual) for this track, era and status."""
        comps = self._components(track, era, status)
        mean = sum(w * m for w, m, _ in comps)
        var = sum(w * (s**2 + m**2) for w, m, s in comps) - mean**2
        return float(mean), float(np.sqrt(max(var, 0.0)))

    def ratio(self, status: str) -> float:
        return self.ratios[status]

    def quantiles(self, track: str, era: str, status: str, qs: np.ndarray) -> np.ndarray:
        comps = self._components(track, era, status)
        atoms = self.tables[status]
        qs = np.asarray(qs, dtype=float)
        lo = np.full(len(qs), min(m - 8 * s for _, m, s in comps) + atoms.min())
        hi = np.full(len(qs), max(m + 8 * s for _, m, s in comps) + atoms.max())
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cdf = sum(w * norm.cdf((mid[:, None] - m - atoms[None, :]) / s).mean(axis=1) for w, m, s in comps)
            below = cdf < qs
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def sample(self, track: str, era: str, status: str, rng: np.random.Generator, n: int) -> np.ndarray:
        comps = self._components(track, era, status)
        k = rng.choice(len(comps), size=n, p=np.array([w for w, _, _ in comps]) / sum(w for w, _, _ in comps))
        m = np.array([c[1] for c in comps])[k]
        s = np.array([c[2] for c in comps])[k]
        return m + s * rng.standard_normal(n) + self.tables[status][rng.integers(0, N_ATOMS, n)]

    # ---- export -------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"params": {"ridge": self.ridge, "ridge_te": self.ridge_te, "kappa": self.kappa,
                           "garage_s": self.garage_s, "recency": self.recency,
                           "level_mixture": self.level_mixture},
                "era": self.era_eff, "track": self.track_eff, "track_era": self.te_eff,
                "tau": self.tau, "level_mix": self.level_mix, "sigma_track": self.sigma_track, "r_var": self.r_var, "ratios": self.ratios,
                "levels": LEVELS.tolist(), "tables": {k: v.tolist() for k, v in self.tables.items()},
                "garage_dropped": self.garage_dropped}

    @classmethod
    def from_dict(cls, d: dict) -> PitLossModel:
        m = cls(**d["params"])
        m.era_eff, m.track_eff, m.te_eff = dict(d["era"]), dict(d["track"]), dict(d["track_era"])
        m.eras, m.tracks = sorted(m.era_eff), sorted(m.track_eff)
        m.tau, m.sigma_track, m.r_var, m.ratios = d["tau"], d["sigma_track"], d["r_var"], dict(d["ratios"])
        m.level_mix = {"w": list(d["level_mix"]["w"]), "sd": list(d["level_mix"]["sd"])}
        m.tables = {k: np.asarray(v, dtype=float) for k, v in d["tables"].items()}
        m.garage_dropped = d["garage_dropped"]
        return m
