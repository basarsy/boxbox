"""Lap-time / tyre-degradation model (spec §6.1 #1; design: docs/specs/2026-12-13-laptime-model-design.md).

    lap_time - race_level  =  car + driver + compound_offset + fuel_coef * fuel_frac
                              + deg(compound, tyre_age, track_c, track, era) + traffic(gap_ahead_s)
    sigma                  =  softplus(s0 + s_compound + s_traffic * traffic_weight)

The network is trained on lap time *relative to the race's median usable lap*, so a track it has never seen
only needs a level. ``calibrate`` estimates that level (and a shrunk per-driver offset) from the laps already
observed in the race, which is exactly what an engine knows at a decision point. Every term is a separate
module, so ``degradation`` can be read out directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

# Race-level error not in sigma (calibration window, track evolution): rms of the per-race mean residual on the dry dev-fold
# races (2025 R9-11, R14-16, trained on earlier races only). Added in quadrature to sigma in ``predict``.
LEVEL_SD_S = 0.38
OUTLIER_S = 6.0  # training drops laps this far from the driver's median in that race (SC restarts, damage, drying track)
TRAFFIC_SCALE_S = 1.5
REF_TRACK_C = 30.0


def _index(values: pd.Series, vocab: dict[str, int]) -> torch.Tensor:
    return torch.tensor([vocab.get(v, 0) for v in values], dtype=torch.long)  # 0 = unseen -> zero effect


def _vocab(values: pd.Series) -> dict[str, int]:
    return {v: i + 1 for i, v in enumerate(sorted(set(values.dropna())))}


class _Net(nn.Module):
    def __init__(self, n_comp, n_car, n_drv, n_track, n_era, n_rd, knot_every, max_age):
        super().__init__()
        self.knot_every, self.n_knots = knot_every, max_age // knot_every
        self.max_age = float(self.n_knots * knot_every)

        def emb(n):
            e = nn.Embedding(n + 1, 1, padding_idx=0)
            nn.init.zeros_(e.weight)
            return e

        self.car, self.drv, self.comp_off = emb(n_car), emb(n_drv), emb(n_comp)
        self.rd = emb(n_rd)  # a driver's form in one race: absorbs what strategy choice would otherwise leak into compound terms
        self.track_rate, self.era_rate, self.era_fuel, self.sigma_comp = emb(n_track), emb(n_era), emb(n_era), emb(n_comp)
        init = float(np.log(np.expm1(0.03 * knot_every)))
        self.raw_inc = nn.Parameter(torch.full((n_comp + 1, self.n_knots), init))
        self.fuel = nn.Parameter(torch.tensor(2.5))
        self.temp_beta = nn.Parameter(torch.tensor(0.0))
        self.traffic_amp = nn.Parameter(torch.tensor(-1.0))
        self.s0 = nn.Parameter(torch.tensor(float(np.log(np.expm1(0.5)))))
        self.s_traffic = nn.Parameter(torch.tensor(0.0))

    def deg(self, comp, age, track_c, track, era):
        inc = F.softplus(self.raw_inc[comp])  # (B, K): per-knot increments, so the curve cannot decrease
        cum = torch.cat([torch.zeros_like(inc[:, :1]), inc.cumsum(1)], dim=1)
        pos = age.clamp(0, self.max_age) / self.knot_every
        lo = pos.floor().clamp(max=self.n_knots - 1).long()
        frac = pos - lo
        g = cum.gather(1, lo[:, None])[:, 0] * (1 - frac) + cum.gather(1, (lo + 1)[:, None])[:, 0] * frac
        mult = torch.exp(self.track_rate(track)[:, 0] + self.era_rate(era)[:, 0]
                         + self.temp_beta * (track_c - REF_TRACK_C) / 10.0)
        return g * mult

    def forward(self, b):
        traffic = F.softplus(self.traffic_amp) * torch.exp(-b["gap"] / TRAFFIC_SCALE_S)
        fuel = (self.fuel + self.era_fuel(b["era"])[:, 0]) * b["fuel"]
        mu = (self.car(b["car"])[:, 0] + self.drv(b["drv"])[:, 0] + self.rd(b["rd"])[:, 0] + self.comp_off(b["comp"])[:, 0] + fuel
              + self.deg(b["comp"], b["age"], b["track_c"], b["track"], b["era"]) + traffic)
        sigma = F.softplus(self.s0 + self.sigma_comp(b["comp"])[:, 0] + self.s_traffic * torch.exp(-b["gap"] / TRAFFIC_SCALE_S)) + 1e-3
        return mu, sigma


class LapTimeModel:
    def __init__(self, seed: int = 0, knot_every: int = 3, max_age: int = 60, driver_shrink_laps: float = 8.0, l2: float = 25.0,
                 level_sd: float = LEVEL_SD_S):
        self.seed, self.knot_every, self.max_age = seed, knot_every, max_age
        self.driver_shrink_laps, self.l2, self.level_sd = driver_shrink_laps, l2, level_sd
        self.net: _Net | None = None
        self._level = 0.0
        self._level_prior = 0.0
        self._delta: dict[str, float] = {}

    # ---- encoding -------------------------------------------------------------------------------------------
    def _batch(self, rows: pd.DataFrame) -> dict[str, torch.Tensor]:
        v = self._vocabs
        f = lambda c: torch.tensor(rows[c].to_numpy(dtype=np.float32))
        return {
            "comp": _index(rows["compound"], v["comp"]), "car": _index(rows["car"], v["car"]),
            "drv": _index(rows["driver"], v["drv"]), "rd": _index(rows["race"] + "|" + rows["driver"], v["rd"]), "track": _index(rows["track"], v["track"]),
            "era": _index(rows["era"], v["era"]), "age": f("tyre_age"), "fuel": f("fuel_frac"),
            "track_c": f("track_c"), "gap": f("gap_ahead_s"),
        }

    def _rel(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        self.net.eval()
        with torch.no_grad():
            mu, sigma = self.net(self._batch(rows))
        return mu.numpy().astype(float), sigma.numpy().astype(float)

    # ---- training -------------------------------------------------------------------------------------------
    def fit(self, rows: pd.DataFrame, steps: int = 1500, lr: float = 0.1) -> LapTimeModel:
        d = rows[rows["usable"] & rows["lap_time_s"].notna()].copy()
        dev = d["lap_time_s"] - d.groupby(["race", "driver"])["lap_time_s"].transform("median")
        d = d[dev.abs() < OUTLIER_S]
        race_median = d.groupby("race")["lap_time_s"].transform("median")
        self._level_prior = float(d.groupby("race")["lap_time_s"].median().mean())
        self._level = self._level_prior
        self._vocabs = {"comp": _vocab(d["compound"]), "car": _vocab(d["car"]), "drv": _vocab(d["driver"]),
                        "track": _vocab(d["track"]), "era": _vocab(d["era"]),
                        "rd": _vocab(d["race"] + "|" + d["driver"])}
        n = {k: len(x) for k, x in self._vocabs.items()}
        torch.manual_seed(self.seed)
        self.net = _Net(n["comp"], n["car"], n["drv"], n["track"], n["era"], n["rd"], self.knot_every, self.max_age)
        batch = self._batch(d)
        y = torch.tensor((d["lap_time_s"] - race_median).to_numpy(dtype=np.float32))
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        shrunk = [self.net.car, self.net.drv, self.net.rd, self.net.track_rate, self.net.era_rate, self.net.era_fuel,
                  self.net.comp_off, self.net.sigma_comp]
        self.net.train()
        for _ in range(steps):
            opt.zero_grad()
            mu, sigma = self.net(batch)
            nll = (torch.log(sigma) + 0.5 * ((y - mu) / sigma) ** 2).mean()
            pen = sum(e.weight.pow(2).sum() for e in shrunk) * self.l2 / len(y)
            (nll + pen).backward()
            opt.step()
            sched.step()
        self.calibrate(d.iloc[:0])
        return self

    # ---- per-race calibration -------------------------------------------------------------------------------
    def calibrate(self, cal: pd.DataFrame) -> None:
        """Estimate this race's level and per-driver offsets from laps already observed in it (may be empty)."""
        self._level, self._delta = self._level_prior, {}
        cal = cal[cal["usable"] & cal["lap_time_s"].notna()] if len(cal) else cal
        if not len(cal):
            return
        mu, _ = self._rel(cal)
        r = cal["lap_time_s"].to_numpy(dtype=float) - mu
        keep = np.abs(r - np.median(r)) < OUTLIER_S
        cal, r = cal[keep], r[keep]
        per = pd.DataFrame({"driver": cal["driver"].to_numpy(), "r": r}).groupby("driver")["r"]
        self._level = float(per.mean().median())
        for drv, g in per:
            self._delta[drv] = float((g.sum() - self._level * len(g)) / (len(g) + self.driver_shrink_laps))

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        mu, sigma = self._rel(rows)
        delta = rows["driver"].map(self._delta).fillna(0.0).to_numpy(dtype=float)
        return mu + self._level + delta, np.sqrt(sigma**2 + self.level_sd**2)

    # ---- read-outs --------------------------------------------------------------------------------------------
    def fuel_coef(self) -> float:
        """Seconds a full race's worth of fuel costs (era shift 0)."""
        return float(self.net.fuel.detach())

    def compound_offset(self, compound: str) -> float:
        """Learned pace offset of a compound in seconds (only differences between compounds are meaningful)."""
        return float(self.net.comp_off.weight[self._vocabs["comp"].get(compound, 0), 0].detach())

    def degradation(self, compound: str, ages, track_c: float = REF_TRACK_C, track: str | None = None,
                    era: str | None = None) -> np.ndarray:
        """Seconds lost to tyre wear at each age relative to a fresh tyre of the same compound."""
        ages = np.asarray(ages, dtype=np.float32)
        one = lambda x: torch.full((len(ages),), x, dtype=torch.long)
        with torch.no_grad():
            g = self.net.deg(one(self._vocabs["comp"].get(compound, 0)), torch.tensor(ages),
                             torch.full((len(ages),), float(track_c)), one(self._vocabs["track"].get(track, 0)),
                             one(self._vocabs["era"].get(era, 0)))
        return g.numpy().astype(float)
