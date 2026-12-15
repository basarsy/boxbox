import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_laptime import synth

from boxbox.data.store import RaceKey
from boxbox.models.evaluate import evaluate


@pytest.fixture(scope="module")
def rows():
    return synth(n_races=8)  # 2024 rounds 1..8


def test_fixed_cutoff_trains_once_on_races_before_the_first_test_race(rows):
    test = [RaceKey(2024, 7), RaceKey(2024, 8)]
    res, trained = evaluate(rows, test, mode="fixed", steps=60)
    assert set(trained) == {"2024-07", "2024-08"}
    assert all(t == [f"2024-{r:02d}" for r in range(1, 7)] for t in trained.values())
    assert set(res["race"]) == {"2024-07", "2024-08"}


def test_walk_forward_retrains_so_a_later_test_race_trains_on_the_earlier_one(rows):
    test = [RaceKey(2024, 7), RaceKey(2024, 8)]
    _, trained = evaluate(rows, test, mode="walk", steps=60)
    assert "2024-07" in trained["2024-08"]
    assert "2024-07" not in trained["2024-07"]


def test_results_have_the_two_baselines_and_the_model_with_interval_metrics_for_the_model(rows):
    res, _ = evaluate(rows, [RaceKey(2024, 8)], mode="fixed", steps=60)
    assert set(res["method"]) == {"B0", "B1", "model"}
    m = res[res.method == "model"].iloc[0]
    assert {"mae", "rmse", "nll", "cov50", "cov90", "n"} <= set(res.columns) and m["n"] > 0


def test_a_test_race_with_no_earlier_training_races_is_refused(rows):
    with pytest.raises(ValueError, match="no training races"):
        evaluate(rows, [RaceKey(2024, 1)], mode="fixed", steps=10)


def test_model_settings_reach_the_model(rows):
    def model_mae(**kw):
        res, _ = evaluate(rows, [RaceKey(2024, 8)], mode="fixed", steps=40, model_kwargs=kw)
        return res[res.method == "model"].iloc[0]["mae"]

    # an enormous shrink pins every driver offset at zero; if the setting were ignored the two runs would match
    assert model_mae(driver_shrink_laps=1e9) != pytest.approx(model_mae(driver_shrink_laps=3.0), abs=1e-9)
