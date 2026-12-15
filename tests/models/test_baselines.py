import numpy as np
import pandas as pd
import pytest

from boxbox.models.baselines import (
    fit_fuel_coef,
    metrics,
    persistence,
    persistence_plus_fuel,
    split_calibration,
)


def _race(n=30, fuel_slope=3.0, base=90.0, drivers=("AAA", "BBB"), race="2025-01"):
    rows = []
    for i, d in enumerate(drivers):
        for lap in range(1, n + 1):
            frac = 1 - lap / n
            rows.append(
                {
                    "race": race, "driver": d, "lap": lap, "fuel_frac": frac, "usable": lap > 1,
                    "lap_time_s": base + i + fuel_slope * frac, "compound": "MEDIUM", "tyre_age": float(lap), "rain": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_calibration_window_is_early_usable_laps_and_scored_laps_come_after():
    cal, score = split_calibration(_race(), cal_lap=11)
    assert cal["lap"].max() == 11 and cal["lap"].min() == 2
    assert score["lap"].min() == 12
    assert set(cal["driver"]) == set(score["driver"])


def test_drivers_without_enough_calibration_laps_are_not_scored():
    race = _race()
    race = race[~((race.driver == "BBB") & (race.lap > 3))]
    _cal, score = split_calibration(race, cal_lap=11, min_cal_laps=3)
    assert "BBB" not in set(score["driver"])
    assert "AAA" in set(score["driver"])


def test_persistence_predicts_each_drivers_calibration_median_flat():
    cal, score = split_calibration(_race(fuel_slope=0.0), cal_lap=11)
    pred = persistence(cal, score)
    assert np.allclose(pred[score["driver"].to_numpy() == "AAA"], 90.0)
    assert np.allclose(pred[score["driver"].to_numpy() == "BBB"], 91.0)


def test_fuel_coef_is_recovered_from_training_races():
    train = pd.concat([_race(fuel_slope=3.0, race="2025-01"), _race(fuel_slope=3.0, base=80, race="2025-02")])
    assert fit_fuel_coef(train) == pytest.approx(3.0, abs=1e-6)


def test_persistence_plus_fuel_is_exact_on_a_pure_fuel_race():
    cal, score = split_calibration(_race(fuel_slope=3.0), cal_lap=11)
    pred = persistence_plus_fuel(cal, score, fuel_coef=3.0)
    assert np.allclose(pred, score["lap_time_s"].to_numpy())


def test_metrics_without_sigma_has_only_error_terms():
    m = metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0, 5.0]))
    assert m["mae"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(np.sqrt(5 / 3))
    assert "nll" not in m


def test_metrics_coverage_counts_targets_inside_the_interval():
    y = np.array([0.0, 0.0, 0.0, 10.0])
    m = metrics(y, np.zeros(4), sigma=np.ones(4))
    assert m["cov90"] == 0.75  # three of four inside +-1.645 sigma
    assert m["cov50"] == 0.75
    assert m["nll"] > 0
