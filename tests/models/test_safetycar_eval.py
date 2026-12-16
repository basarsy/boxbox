import numpy as np
import pandas as pd
import pytest
from test_safetycar_model import simulate

from boxbox.data.store import RaceKey
from boxbox.models import safetycar_eval
from boxbox.models.safetycar_eval import (
    PSEUDO_LAPS,
    baseline_rates,
    bootstrap_diff,
    evaluate_safetycar,
    summarize_safetycar,
)


def _keyed(risk, per, season=2024):
    """Give the synthetic races season / round columns: R000 -> round 1, ..."""
    rnd = risk["race"].str[1:].astype(int) + 1
    risk = risk.assign(season=season, round=rnd, race=[f"{season}-{r:02d}" for r in rnd])
    prnd = per["race"].str[1:].astype(int) + 1
    per = per.assign(race=[f"{season}-{r:02d}" for r in prnd])
    return risk, per


def _hand_table():
    rows = []
    for race, track in (("A", "T1"), ("B", "T1"), ("C", "T2")):
        for lap in range(1, 11):
            y = "sc" if (lap == 1 and race != "C") or (race == "C" and lap == 5) else "none"
            rows.append({"race": race, "track": track, "lap": lap, "y": y, "era": "2022_2025",
                         "restart": False, "wet": False})
    return pd.DataFrame(rows)


def test_baselines():
    train = _hand_table()  # 30 laps, 3 SC: two on lap 1 (both T1), one on lap 5 (T2)
    rows = pd.DataFrame([{"track": "T1", "lap": 1}, {"track": "T1", "lap": 5}, {"track": "NEW", "lap": 5}])
    b0 = baseline_rates(train, rows, "B0")
    assert b0[:, 0] == pytest.approx([3 / 30] * 3)  # columns sc, vsc, red
    assert (b0[:, 1:] == 0).all()
    b1 = baseline_rates(train, rows, "B1")
    assert b1[0, 0] == pytest.approx((2 + PSEUDO_LAPS * 0.1) / (3 + PSEUDO_LAPS))
    assert b1[1, 0] == pytest.approx((1 + PSEUDO_LAPS * 0.1) / (27 + PSEUDO_LAPS))
    b2 = baseline_rates(train, rows, "B2")
    assert b2[0, 0] == pytest.approx((2 + PSEUDO_LAPS * 0.1) / (20 + PSEUDO_LAPS))
    assert b2[2, 0] == pytest.approx(0.1)  # unseen track: B0


def test_walk_never_trains_on_test_or_later(monkeypatch):
    risk, per = _keyed(*simulate(n_races=30, n_tracks=5, seed=7))
    seen = []
    real = safetycar_eval.SafetyCarModel.fit
    monkeypatch.setattr(safetycar_eval.SafetyCarModel, "fit",
                        lambda self, r, p: seen.append(set(zip(r["season"], r["round"]))) or real(self, r, p))
    test = [RaceKey(2024, 25), RaceKey(2024, 28)]
    res = evaluate_safetycar(risk, per, test, mode="walk")
    assert len(seen) == 2
    assert max(seen[0]) < (2024, 25) and max(seen[1]) < (2024, 28)
    assert set(res["race"]) == {"2024-25", "2024-28"}
    assert set(res["method"]) == {"B0", "B1", "B2", "model"}
    n_laps = int(risk["race"].isin(["2024-25", "2024-28"]).sum())
    assert len(res) == 4 * n_laps


def test_fixed_fits_once():
    risk, per = _keyed(*simulate(n_races=30, n_tracks=5, seed=7))
    res = evaluate_safetycar(risk, per, [RaceKey(2024, 25), RaceKey(2024, 28)], mode="fixed")
    assert len(res.attrs["coef"]) == 1


def test_logloss_and_brier_match_definition():
    res = pd.DataFrame({"y": ["sc"], "p_none": [0.8], "p_sc": [0.1], "p_vsc": [0.07], "p_red": [0.03]})
    out = safetycar_eval.score(res)
    assert out["logloss"].iloc[0] == pytest.approx(-np.log(0.1))
    assert out["brier"].iloc[0] == pytest.approx(0.8**2 + 0.9**2 + 0.07**2 + 0.03**2)


def test_summary_counts():
    risk, per = _keyed(*simulate(n_races=30, n_tracks=5, seed=7))
    res = evaluate_safetycar(risk, per, [RaceKey(2024, r) for r in range(21, 31)], mode="fixed")
    s = summarize_safetycar(res)
    m = res[res["method"] == "model"]
    assert s.loc["model", "obs_sc"] == int((m["y"] == "sc").sum())
    assert s.loc["model", "exp_sc"] == pytest.approx(m["p_sc"].sum())
    assert s.loc["model", "lo_sc"] <= s.loc["model", "exp_sc"] <= s.loc["model", "hi_sc"]


def test_bootstrap_identical_methods_gives_zero():
    risk, per = _keyed(*simulate(n_races=30, n_tracks=5, seed=7))
    res = evaluate_safetycar(risk, per, [RaceKey(2024, r) for r in range(21, 31)], mode="fixed")
    assert bootstrap_diff(res, "B0", "B0") == (0.0, 0.0, 0.0)
