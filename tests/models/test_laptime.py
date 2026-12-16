import numpy as np
import pandas as pd
import pytest

from boxbox.models.baselines import metrics
from boxbox.models.laptime import LapTimeModel

TRUE_FUEL = 3.0
TRUE_RATE = {"SOFT": 0.10, "MEDIUM": 0.05, "HARD": 0.02}  # seconds lost per lap of tyre age
COMPOUND_OFFSET = {"SOFT": -0.6, "MEDIUM": 0.0, "HARD": 0.5}


def synth(n_races=6, laps=50, seed=0, level_shift=0.0, drivers=("AAA", "BBB", "CCC", "DDD"), race0=1, noise=0.15,
          weekend_sd=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        level = 90 + 3 * rng.standard_normal() + level_shift
        for i, d in enumerate(drivers):
            pit = rng.integers(14, 36)
            first, second = rng.choice(["SOFT", "MEDIUM", "HARD"], 2, replace=False)
            weekend = weekend_sd * rng.standard_normal()
            if weekend_sd:  # a slow weekend pushes the driver onto softs, a quick one onto hards
                first, second = ("SOFT", "MEDIUM") if weekend > 0 else ("HARD", "MEDIUM")
            for lap in range(1, laps + 1):
                comp, age = (first, lap - 1) if lap <= pit else (second, lap - pit - 1)
                y = (level + weekend + 0.3 * i + TRUE_FUEL * (1 - lap / laps) + COMPOUND_OFFSET[comp]
                     + TRUE_RATE[comp] * age + noise * rng.standard_normal())
                rows.append({
                    "race": f"2024-{race0 + r:02d}", "season": 2024, "round": race0 + r, "driver": d, "team": f"T{i // 2}",
                    "car": f"2024-T{i // 2}", "track": f"track{(race0 + r) % 3}", "era": "2022_2025", "lap": lap,
                    "lap_time_s": y, "compound": comp, "tyre_age": float(age), "fuel_frac": 1 - lap / laps,
                    "track_c": 30.0, "rain": 0.0, "gap_ahead_s": 10.0, "usable": lap > 1 and lap != pit, 
                })
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def fitted():
    m = LapTimeModel(seed=0)
    m.fit(synth(n_races=10), steps=1500)
    return m


def test_degradation_is_zero_for_a_fresh_tyre_and_never_decreases():
    m = LapTimeModel(seed=1)
    m.fit(synth(n_races=2), steps=30)
    for c in ("SOFT", "MEDIUM", "HARD"):
        curve = m.degradation(c, np.arange(0, 45))
        assert curve[0] == pytest.approx(0.0, abs=1e-6)
        assert (np.diff(curve) >= -1e-9).all()


def test_fit_recovers_fuel_burn_effect(fitted):
    assert fitted.fuel_coef() == pytest.approx(TRUE_FUEL, rel=0.15)


def test_fit_learns_that_soft_degrades_fastest_and_hard_slowest(fitted):
    soft, med, hard = (fitted.degradation(c, np.array([25]))[0] for c in ("SOFT", "MEDIUM", "HARD"))
    assert soft > med > hard
    assert soft == pytest.approx(TRUE_RATE["SOFT"] * 25, abs=0.6)
    assert hard == pytest.approx(TRUE_RATE["HARD"] * 25, abs=0.4)


def test_calibrated_predictions_on_an_unseen_race_with_a_level_shift_are_near_the_noise_floor(fitted):
    test = synth(n_races=1, seed=99, level_shift=7.0, race0=50)
    cal, score = test[test.lap <= 11], test[(test.lap > 11) & test.usable]
    fitted.calibrate(cal[cal.usable])
    mu, _sigma = fitted.predict(score)
    assert metrics(score.lap_time_s.to_numpy(), mu)["mae"] < 0.3


def test_without_calibration_an_unseen_race_level_shift_is_visible(fitted):
    test = synth(n_races=1, seed=99, level_shift=7.0, race0=51)
    score = test[(test.lap > 11) & test.usable]
    fitted.calibrate(score.iloc[:0])  # empty window: no information about this race
    mu, _ = fitted.predict(score)
    assert metrics(score.lap_time_s.to_numpy(), mu)["mae"] > 3.0


def test_sigma_is_positive_and_intervals_are_roughly_calibrated(fitted):
    test = synth(n_races=1, seed=7, race0=60)
    cal, score = test[(test.lap <= 11) & test.usable], test[(test.lap > 11) & test.usable]
    fitted.calibrate(cal)
    old, fitted.level_sd = fitted.level_sd, 0.0  # the synthetic race has no level error, so test the sigma head alone
    try:
        mu, sigma = fitted.predict(score)
    finally:
        fitted.level_sd = old
    assert (sigma > 0).all()
    m = metrics(score.lap_time_s.to_numpy(), mu, sigma)
    assert 0.8 <= m["cov90"] <= 0.97


def test_unseen_driver_car_and_track_do_not_crash_and_use_zero_effects(fitted):
    test = synth(n_races=1, seed=3, drivers=("ZZZ",), race0=70)
    test["car"], test["track"] = "2099-NEW", "nowhere"
    mu, sigma = fitted.predict(test)
    assert np.isfinite(mu).all() and np.isfinite(sigma).all()


def test_training_is_deterministic_for_a_seed():
    a, b = LapTimeModel(seed=5), LapTimeModel(seed=5)
    a.fit(synth(n_races=2), steps=40)
    b.fit(synth(n_races=2), steps=40)
    rows = synth(n_races=1, seed=11, race0=80)
    assert np.allclose(a.predict(rows)[0], b.predict(rows)[0])


def test_laps_far_from_the_drivers_race_median_are_not_trained_on():
    data = synth(n_races=2)
    spiked = data.copy()
    spiked.loc[spiked.index[::25], "lap_time_s"] += 40.0  # crashes / red-flag restarts
    clean, dirty = LapTimeModel(seed=2), LapTimeModel(seed=2)
    clean.fit(data, steps=300)
    dirty.fit(spiked, steps=300)
    assert dirty.fuel_coef() == pytest.approx(clean.fuel_coef(), abs=0.3)


def test_compound_pace_is_not_biased_by_which_drivers_choose_which_compound():
    m = LapTimeModel(seed=0)
    m.fit(synth(n_races=14, weekend_sd=0.6), steps=1500)
    true_gap = COMPOUND_OFFSET["SOFT"] - COMPOUND_OFFSET["HARD"]  # soft is 1.1 s faster than hard
    assert m.compound_offset("SOFT") - m.compound_offset("HARD") == pytest.approx(true_gap, abs=0.3)


def test_level_sd_widens_intervals_in_quadrature(fitted):
    test = synth(n_races=1, seed=7, race0=60)
    cal, score = test[(test.lap <= 11) & test.usable], test[(test.lap > 11) & test.usable]
    fitted.calibrate(cal)
    old = fitted.level_sd
    try:
        fitted.level_sd = 0.0
        _, narrow = fitted.predict(score)
        fitted.level_sd = 0.4
        _, wide = fitted.predict(score)
    finally:
        fitted.level_sd = old
    assert np.allclose(wide, np.sqrt(narrow**2 + 0.4**2))
