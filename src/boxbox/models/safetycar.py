"""Safety car / VSC / red flag model (design: docs/specs/2026-12-16-safetycar-model-design.md).

A *period* is a run of track status 4 (SC), 6/7 (VSC) or 5 (red). Periods less than ``CHAIN_GAP_S`` apart form a
*chain* (VSC -> SC, SC -> red, red -> restart SC): only the first one is a new event, the rest are escalations.
An *at-risk lap* is a leader lap at whose start no period is running (or on which a new chain starts).
Everything from the chequered flag on is ignored (Australia 2023 shows a red flag after the finish).
"""

import numpy as np
import pandas as pd

from boxbox.data.store import RaceKey, read_json, read_table
from boxbox.models.dataset import assign_tracks, race_id

KINDS = ("sc", "vsc", "red")
CODE_KIND = {"4": "sc", "6": "vsc", "7": "vsc", "5": "red"}
CHAIN_GAP_S = 5.0
RESTART_LAPS = 3
WET = ("INTERMEDIATE", "WET")

PERIOD_COLUMNS = ["kind", "t0", "t1", "lap0", "lap1", "chain", "first"]


def _leader_starts(laps: pd.DataFrame) -> pd.Series:
    return laps.groupby("lap")["lap_start_t"].min().dropna().sort_index()


def _lap_at(starts: pd.Series, t: float) -> int:
    i = int(np.searchsorted(starts.to_numpy(dtype=float), t, side="right")) - 1
    return int(starts.index[max(i, 0)])


def finish_time(race_control: pd.DataFrame) -> float | None:
    """Time of the first chequered flag in the stored race-control table, or None."""
    hit = race_control.loc[race_control["text"].astype(str).str.upper().str.contains("CHEQUERED FLAG"), "t"]
    return float(hit.min()) if len(hit) else None


def periods(status: pd.DataFrame, laps: pd.DataFrame, finish_t: float | None = None) -> pd.DataFrame:
    """SC / VSC / red periods of one race with their leader laps and chains; none starting at or after ``finish_t``."""
    starts = _leader_starts(laps)
    n_laps = int(laps["lap"].max())
    ts = status.sort_values("t", kind="stable")
    runs: list[list] = []  # [kind, t0, t1]
    cur = None
    for t, code in zip(ts["t"].to_numpy(dtype=float), ts["code"].astype(str), strict=True):
        kind = CODE_KIND.get(code)
        if kind == cur:
            continue
        if cur is not None:
            runs[-1][2] = t
        if kind is not None:
            runs.append([kind, t, np.nan])
        cur = kind
    rows, chain, prev_t1 = [], -1, np.nan
    for kind, t0, t1 in runs:
        if t0 < 0 or (finish_t is not None and t0 >= finish_t):
            continue
        new_chain = not (np.isfinite(prev_t1) and t0 - prev_t1 < CHAIN_GAP_S)
        chain += new_chain
        lap1 = _lap_at(starts, t1) if np.isfinite(t1) else n_laps
        rows.append([kind, t0, t1, _lap_at(starts, t0), lap1, chain, new_chain])
        prev_t1 = t1
    out = pd.DataFrame(rows, columns=PERIOD_COLUMNS)
    return out.astype({"lap0": int, "lap1": int, "chain": int, "first": bool})


def risk_laps(status: pd.DataFrame, laps: pd.DataFrame, finish_t: float | None = None) -> pd.DataFrame:
    """One row per at-risk leader lap: ``lap``, ``wet``, ``restart`` and ``y`` (the kind of a new chain, or "none").
    Leader laps starting at or after ``finish_t`` are not racing laps."""
    per = periods(status, laps, finish_t)
    starts = _leader_starts(laps)
    n_laps = int(laps["lap"].max())
    chain_end = per.groupby("chain")["lap1"].max() if len(per) else pd.Series(dtype=int)
    first = per[per["first"]]
    wet_laps = set(laps.loc[laps["compound"].isin(WET) & laps["lap_time_s"].notna(), "lap"].astype(int))
    rows = []
    for lap in range(1, n_laps + 1):
        new = first[first["lap0"] == lap]
        s = starts.get(lap, np.nan)
        if finish_t is not None and np.isfinite(s) and s >= finish_t:
            continue
        if np.isfinite(s):
            running = bool(((per["t0"] <= s) & ((per["t1"] > s) | per["t1"].isna())).any())
        else:
            running = bool(((per["lap0"] < lap) & (per["lap1"] >= lap)).any())
        if running and new.empty:
            continue
        ended = chain_end[chain_end < lap]
        since = lap - int(ended.max()) if len(ended) else None
        rows.append({"lap": lap, "wet": lap in wet_laps,
                     "restart": since is not None and 1 <= since <= RESTART_LAPS,
                     "y": new["kind"].iloc[0] if len(new) else "none"})
    return pd.DataFrame(rows, columns=["lap", "wet", "restart", "y"])


def event_tables(races: list[RaceKey]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(risk, per) over many races, each with race, season, round, track (as ``dataset.load_rows``) and era."""
    races = sorted(races)
    metas = {k: read_json(k, "meta") for k in races}
    tracks = assign_tracks([(metas[k]["name"], read_json(k, "layout").get("lap_length_m")) for k in races])
    risks, pers = [], []
    for k, track in zip(races, tracks, strict=True):
        laps = read_table(k, "laps_flagged")
        status = read_table(k, "track_status")
        fin = finish_time(read_table(k, "race_control"))
        info = {"race": race_id(k), "season": k.season, "round": k.round, "track": track,
                "era": laps["era"].iloc[0]}
        r = risk_laps(status, laps, fin).assign(**info, n_laps=int(laps["lap"].max()))
        p = periods(status, laps, fin).assign(**info)
        p["chain"] = p["race"] + ":" + p["chain"].astype(str)
        risks.append(r)
        pers.append(p)
    return pd.concat(risks, ignore_index=True), pd.concat(pers, ignore_index=True)


# ---------------------------------------------------------------------------------------------------- model

SC_MAX_LAPS = 8  # the SC length table runs 1..8 laps; 8 means 8 or more
PMF_SMOOTH = 0.5
LEVELS = np.arange(1, 100) / 100.0
TAU_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
THETA = ["a_sc", "a_vsc", "d_sc", "d_vsc", "b_sc", "b_vsc", "g", "r", "w"]
RED = ["a_red", "b_red"]
UNPENALISED = {"a_sc", "a_vsc", "a_red"}


def _design(risk: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Stacked SC and VSC rows of the joint design (columns THETA) and the matching red design (columns RED)."""
    n = len(risk)
    is26 = (risk["era"].astype(str) == "2026").to_numpy(float)
    lap = risk["lap"].to_numpy()
    lap1 = (lap == 1).astype(float)
    early = np.isin(lap, (2, 3)).astype(float)
    restart = risk["restart"].to_numpy(bool).astype(float)
    wet = risk["wet"].to_numpy(bool).astype(float)
    z, one = np.zeros(n), np.ones(n)
    sc = np.column_stack([one, z, is26, z, lap1, z, early, restart, wet])
    vsc = np.column_stack([z, one, z, is26, z, lap1, early, restart, wet])
    return np.vstack([sc, vsc]), np.column_stack([one, lap1])


def _penalty(names: list[str], prior_sd: float) -> np.ndarray:
    return np.diag([0.0 if c in UNPENALISED else 1.0 / prior_sd**2 for c in names])


def _poisson_newton(X: np.ndarray, y: np.ndarray, offset: np.ndarray, P: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Maximise sum(y*eta - exp(eta)) - beta'P beta/2 with eta = X beta + offset (step-halving Newton)."""
    def obj(b):
        eta = X @ b + offset
        return float(y @ eta - np.exp(eta).sum() - 0.5 * b @ P @ b)

    cur = obj(beta)
    for _ in range(100):
        lam = np.exp(X @ beta + offset)
        grad = X.T @ (y - lam) - P @ beta
        H = X.T @ (X * lam[:, None]) + P + 1e-9 * np.eye(len(beta))
        step = np.linalg.solve(H, grad)
        t = 1.0
        while t > 1e-6:
            new = beta + t * step
            val = obj(new)
            if val >= cur - 1e-12:
                break
            t /= 2
        beta, gain, cur = new, val - cur, val
        if np.max(np.abs(t * step)) < 1e-9 or abs(gain) < 1e-10:
            break
    return beta


def _track_modes(y, eta0, idx, n_tracks, tau, u):
    """Posterior mode of each track effect u_t ~ N(0, tau^2) given the fixed linear predictor eta0."""
    if tau == 0:
        return np.zeros(n_tracks), np.zeros(n_tracks)
    sy = np.bincount(idx, weights=y, minlength=n_tracks)
    base = np.bincount(idx, weights=np.exp(eta0), minlength=n_tracks)
    for _ in range(50):
        lam = base * np.exp(u)
        step = (sy - lam - u / tau**2) / (lam + 1 / tau**2)
        u = u + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return u, base * np.exp(u)


class SafetyCarModel:
    """Per-lap hazards of SC / VSC / red with an empirical-Bayes track effect, plus duration and escalation tables."""

    def __init__(self, prior_sd: float = 1.0):
        self.prior_sd = prior_sd

    # ------------------------------------------------------------------ fit
    def fit(self, risk: pd.DataFrame, per: pd.DataFrame) -> "SafetyCarModel":
        X, R = _design(risk)
        ys = np.concatenate([(risk["y"] == "sc").to_numpy(float), (risk["y"] == "vsc").to_numpy(float)])
        tracks = sorted(risk["track"].astype(str).unique())
        tid = pd.Categorical(risk["track"].astype(str), categories=tracks).codes
        idx = np.concatenate([tid, tid])
        P = _penalty(THETA, self.prior_sd)
        best = None
        for tau in TAU_GRID:
            beta, u = np.zeros(len(THETA)), np.zeros(len(tracks))
            for _ in range(30):
                beta_new = _poisson_newton(X, ys, u[idx], P, beta)
                u_new, lam_t = _track_modes(ys, X @ beta_new, idx, len(tracks), tau, u)
                done = np.max(np.abs(beta_new - beta)) < 1e-7 and np.max(np.abs(u_new - u)) < 1e-7
                beta, u = beta_new, u_new
                if done:
                    break
            eta = X @ beta + u[idx]
            marg = float(ys @ eta - np.exp(eta).sum() - 0.5 * beta @ P @ beta)
            if tau > 0:
                marg -= float((u**2).sum() / (2 * tau**2) + 0.5 * np.log1p(tau**2 * lam_t).sum())
            if best is None or marg > best[0] + 1e-9:
                best = (marg, tau, beta, u)
        _, self.tau, beta, u = best
        self.coef = dict(zip(THETA, beta.tolist(), strict=True))
        self.track_effect = dict(zip(tracks, u.tolist(), strict=True))
        yr = (risk["y"] == "red").to_numpy(float)
        red = _poisson_newton(R, yr, np.zeros(len(yr)), _penalty(RED, self.prior_sd), np.zeros(len(RED)))
        self.coef.update(zip(RED, red.tolist(), strict=True))
        self._fit_tables(per)
        return self

    def _fit_tables(self, per: pd.DataFrame) -> None:
        per = per.sort_values(["chain", "t0"])
        nxt = per.groupby("chain")["kind"].shift(-1)
        self.escalation = {}
        for k in ("sc", "vsc"):
            mine = per["kind"] == k
            self.escalation[k] = float((nxt[mine].notna().sum() + 1) / (mine.sum() + 2))
        sc = per[per["kind"] == "sc"]
        length = (sc["lap1"] - sc["lap0"]).clip(1, SC_MAX_LAPS).astype(int)
        counts = np.bincount(length - 1, minlength=SC_MAX_LAPS)[:SC_MAX_LAPS] + PMF_SMOOTH
        self.sc_pmf = (counts / counts.sum()).tolist()
        for k in ("vsc", "red"):
            s = per.loc[per["kind"] == k, ["t0", "t1"]].dropna()
            d = (s["t1"] - s["t0"]).to_numpy(float)
            setattr(self, f"{k}_q", np.quantile(d, LEVELS).tolist() if len(d) else [])

    # -------------------------------------------------------------- predict
    def _rates(self, risk: pd.DataFrame) -> np.ndarray:
        X, R = _design(risk)
        n = len(risk)
        b = np.array([self.coef[c] for c in THETA])
        u = risk["track"].astype(str).map(self.track_effect)
        u = u.fillna(self.tau**2 / 2).to_numpy(float)  # unseen track: E[exp(u)] = exp(tau^2/2)
        eta = X @ b + np.concatenate([u, u])
        red = R @ np.array([self.coef[c] for c in RED])
        return np.column_stack([np.exp(eta[:n]), np.exp(eta[n:]), np.exp(red)])

    def hazard_frame(self, risk: pd.DataFrame) -> pd.DataFrame:
        lam = self._rates(risk)
        tot = lam.sum(axis=1)
        p_none = np.exp(-tot)
        p = (1 - p_none)[:, None] * lam / tot[:, None]
        return pd.DataFrame({"p_none": p_none, "p_sc": p[:, 0], "p_vsc": p[:, 1], "p_red": p[:, 2]}, index=risk.index)

    def hazard(self, era: str, track: str, lap: int, restart: bool, wet: bool) -> dict[str, float]:
        row = pd.DataFrame([{"era": era, "track": track, "lap": lap, "restart": restart, "wet": wet}])
        p = self.hazard_frame(row).iloc[0]
        return {"none": float(p["p_none"]), "sc": float(p["p_sc"]), "vsc": float(p["p_vsc"]), "red": float(p["p_red"])}

    def sample_duration(self, kind: str, rng: np.random.Generator) -> float:
        if kind == "sc":
            return int(rng.choice(np.arange(1, SC_MAX_LAPS + 1), p=self.sc_pmf))
        q = getattr(self, f"{kind}_q")
        return float(np.interp(rng.uniform(LEVELS[0], LEVELS[-1]), LEVELS, q))

    def escalates(self, kind: str, rng: np.random.Generator) -> bool:
        return bool(rng.random() < self.escalation.get(kind, 0.0))

    # --------------------------------------------------------------- export
    def to_dict(self) -> dict:
        return {"prior_sd": self.prior_sd, "coef": self.coef, "track_effect": self.track_effect, "tau": self.tau,
                "escalation": self.escalation, "sc_pmf": self.sc_pmf, "vsc_q": self.vsc_q, "red_q": self.red_q,
                "levels": LEVELS.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "SafetyCarModel":
        m = cls(prior_sd=d["prior_sd"])
        for k in ("coef", "track_effect", "tau", "escalation", "sc_pmf", "vsc_q", "red_q"):
            setattr(m, k, d[k])
        return m
