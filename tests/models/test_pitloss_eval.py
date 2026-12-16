import numpy as np
import pandas as pd
import pytest
from test_pitloss import stops as synth_stops

from boxbox.data.store import RaceKey
from boxbox.models import pitloss_eval
from boxbox.models.pitloss_eval import (
    b0,
    b1,
    crps_from_quantiles,
    evaluate_pitloss,
    known_before,
    summarize_pitloss,
)


def _stops():
    d = synth_stops(garage=False)
    d["season"] = 2024
    d["round"] = d["race"].str[1:].astype(int)
    return d


def test_known_before_uses_the_closed_window_only():
    race = pd.DataFrame({"lap": [3, 10, 14], "status": ["green"] * 3, "loss_s": [20.0, 21.0, 22.0]})
    assert known_before(race, 17)["lap"].tolist() == [3, 10]


def test_crps_of_a_perfect_point_is_zero_and_grows_with_error():
    levels = np.linspace(0.05, 0.95, 19)
    assert crps_from_quantiles(5.0, np.full(19, 5.0), levels) == pytest.approx(0.0)
    near = crps_from_quantiles(5.5, np.full(19, 5.0), levels)
    far = crps_from_quantiles(8.0, np.full(19, 5.0), levels)
    assert 0 < near < far


def test_b0_is_the_status_median():
    train = pd.DataFrame({"status": ["green", "green", "green", "sc"], "loss_s": [20.0, 22.0, 30.0, 10.0]})
    assert b0(train, "green") == 22.0
    assert b0(train, "sc") == 10.0


def test_b1_prefers_race_median_then_track_median_then_global():
    train = pd.DataFrame({"track": ["A"] * 3 + ["B"] * 3, "status": ["green"] * 6,
                          "loss_s": [20.0, 20.0, 20.0, 30.0, 30.0, 30.0]})
    three = pd.DataFrame({"status": ["green"] * 3, "loss_s": [25.0, 26.0, 27.0]})
    assert b1(train, "A", "green", three) == 26.0
    assert b1(train, "A", "green", three.iloc[:2]) == 20.0
    assert b1(train, "NEW", "green", three.iloc[:0]) == 25.0


def test_b1_falls_back_when_the_race_has_no_green_stops():
    train = pd.DataFrame({"track": ["A"] * 4, "status": ["green", "green", "sc", "sc"], "loss_s": [20.0, 20.0, 10.0, 10.0]})
    sc_only = pd.DataFrame({"status": ["sc"] * 4, "loss_s": [5.0] * 4})
    assert b1(train, "A", "green", sc_only) == 20.0
    assert b1(train, "A", "sc", sc_only) == pytest.approx(10.0)


def test_evaluate_never_trains_on_the_test_race_or_later(monkeypatch):
    seen = []
    real_fit = pitloss_eval.PitLossModel.fit

    def spy(self, stops):
        seen.append(set(zip(stops["season"], stops["round"], strict=True)))
        return real_fit(self, stops)

    monkeypatch.setattr(pitloss_eval.PitLossModel, "fit", spy)
    d = _stops()
    test = [RaceKey(2024, 10), RaceKey(2024, 15)]  # the synthetic set has rounds 1-18
    res = evaluate_pitloss(d, test, mode="walk")
    assert len(seen) == 2
    for keys, k in zip(seen, test, strict=True):
        assert all(RaceKey(s, r) < k for s, r in keys)
    assert set(res["method"]) == {"B0", "B1", "model"}
    assert len(res) == 3 * int(d["round"].isin([10, 15]).sum())
    assert res[["pred", "crps"]].notna().all().all()


def test_garage_stops_are_not_scored():
    d = _stops()
    k = RaceKey(2024, 15)
    rid = d.loc[d["round"] == 15, "race"].iloc[0]
    idx = d.index[(d["race"] == rid) & (d["status"] == "green")][0]
    d.loc[idx, "loss_s"] += 300.0
    res = evaluate_pitloss(d, [k], mode="fixed")
    n_ok = int(((d["race"] == rid) & (d["reason"] == "ok")).sum())
    assert len(res[res["method"] == "model"]) == n_ok - 1


def test_summary_has_one_row_per_method_and_status():
    res = evaluate_pitloss(_stops(), [RaceKey(2024, 15)], mode="fixed")
    s = summarize_pitloss(res)
    assert {"mae", "crps", "cov50", "cov90", "n"} <= set(s.columns)
    assert len(s) == 9


def test_transition_stops_are_scored_separately_and_never_trained_on(monkeypatch):
    d = _stops()
    rid = d.loc[d["round"] == 15, "race"].iloc[0]
    d.loc[(d["race"] == rid) & (d["status"] == "green") & (d["driver"] == "D00"), "reason"] = "transition"
    early = d.loc[d["round"] == 3, "race"].iloc[0]
    d.loc[d["race"] == early, "reason"] = "transition"
    trained = []
    real_fit = pitloss_eval.PitLossModel.fit
    monkeypatch.setattr(pitloss_eval.PitLossModel, "fit", lambda self, s: trained.append(s) or real_fit(self, s))
    res = evaluate_pitloss(d, [RaceKey(2024, 15)], mode="fixed")
    assert (trained[0]["reason"] == "ok").all()
    assert set(res["kind"]) == {"ok", "transition"}
    assert int((res[res["method"] == "model"]["kind"] == "transition").sum()) == 1
    s = summarize_pitloss(res)
    assert len(s) == 9  # the summary covers normal stops only
    assert summarize_pitloss(res, kind="transition")["n"].sum() == 3


def test_mixed_stops_are_scored_separately_and_never_trained_on(monkeypatch):
    d = _stops()
    rid = d.loc[d["round"] == 15, "race"].iloc[0]
    d.loc[(d["race"] == rid) & (d["status"] == "green") & (d["driver"] == "D00"), "reason"] = "mixed"
    early = d.loc[d["round"] == 3, "race"].iloc[0]
    d.loc[d["race"] == early, "reason"] = "mixed"
    trained = []
    real_fit = pitloss_eval.PitLossModel.fit
    monkeypatch.setattr(pitloss_eval.PitLossModel, "fit", lambda self, s: trained.append(s) or real_fit(self, s))
    res = evaluate_pitloss(d, [RaceKey(2024, 15)], mode="fixed")
    assert (trained[0]["reason"] == "ok").all()
    assert set(res["kind"]) == {"ok", "mixed"}
    assert summarize_pitloss(res, kind="mixed")["n"].sum() == 3
