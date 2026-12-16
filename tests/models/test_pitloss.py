import json

import numpy as np
import pandas as pd
import pytest

from boxbox.models.pitloss import PitLossModel

LEVEL = {"T1": 20.0, "T2": 23.0, "T3": 26.0}
ERA_SHIFT = {"2022_2025": 0.0, "2026": 2.0}
RATIO = {"sc": 0.6, "vsc": 0.8}


def stops(seed=0, tracks=LEVEL, races_per_era=(4, 2), race0=1, garage=True, n_green=15):
    rng = np.random.default_rng(seed)
    rows, r = [], race0
    for track, level in tracks.items():
        for era, n_races in zip(ERA_SHIFT, races_per_era, strict=True):
            for _ in range(n_races):
                race_level = level + ERA_SHIFT[era] + 0.7 * rng.standard_normal()
                losses = race_level + rng.laplace(0, 1.0, n_green)
                losses[rng.random(n_green) < 0.03] += 20.0
                for st, n in (("green", n_green), ("sc", 3), ("vsc", 2)):
                    vals = losses if st == "green" else RATIO[st] * race_level + rng.laplace(0, 1.0, n)
                    for i, v in enumerate(vals):
                        rows.append({"race": f"R{r:03d}", "season": 2026 if era == "2026" else 2024, "round": r,
                                     "track": track, "era": era, "driver": f"D{i:02d}", "lap": 10 + i,
                                     "status": st, "loss_s": float(v), "reason": "ok"})
                r += 1
    df = pd.DataFrame(rows)
    if garage:
        df.loc[0, "loss_s"] += 500.0
    return df


@pytest.fixture(scope="module")
def model():
    return PitLossModel().fit(stops())


def test_recovers_track_levels_and_era_shift(model):
    d = stops()
    race_med = d[d["status"] == "green"].groupby(["track", "era", "race"])["loss_s"].median()
    sample = race_med.groupby(["track", "era"]).mean()  # what the data says, with only 2-4 noisy races per cell
    for (track, era), level in sample.items():
        got = model.location(track, era, "green")[0]
        assert got == pytest.approx(level, abs=0.3)  # light ridge shrinkage only
        assert got == pytest.approx(LEVEL[track] + ERA_SHIFT[era], abs=1.0)  # and near the truth


def test_unseen_track_gets_global_plus_era_and_wider_sd(model):
    mean, sd = model.location("NEW", "2026", "green")
    assert mean == pytest.approx(np.mean(list(LEVEL.values())) + 2.0, abs=1.5)
    assert sd > model.location("T1", "2026", "green")[1]


def test_status_ratios(model):
    assert model.ratio("green") == 1.0
    assert model.ratio("sc") == pytest.approx(0.6, abs=0.05)
    assert model.ratio("vsc") == pytest.approx(0.8, abs=0.05)


def test_garage_stop_is_dropped(model):
    assert model.garage_dropped == 1


def test_calibration_moves_location_toward_observed_and_empty_resets():
    m = PitLossModel().fit(stops())
    prior_mean, prior_sd = m.location("T2", "2022_2025", "green")
    known = pd.DataFrame({"status": ["green"] * 5, "loss_s": [prior_mean + 6.0] * 5})
    m.calibrate(known)
    mean, sd = m.location("T2", "2022_2025", "green")
    assert mean > prior_mean + 3.0
    assert sd < prior_sd
    m.calibrate(known.iloc[:0])
    assert m.location("T2", "2022_2025", "green") == pytest.approx((prior_mean, prior_sd))


def test_calibration_ignores_non_green_stops():
    m = PitLossModel().fit(stops())
    prior = m.location("T2", "2022_2025", "green")
    m.calibrate(pd.DataFrame({"status": ["sc"] * 4, "loss_s": [5.0] * 4}))
    assert m.location("T2", "2022_2025", "green") == pytest.approx(prior)


def test_quantiles_are_monotone_and_cover_fresh_stops(model):
    fresh = stops(seed=11, tracks={"T1": LEVEL["T1"]}, races_per_era=(12, 0), race0=500, garage=False)
    fresh = fresh[fresh["status"] == "green"]
    qs = model.quantiles("T1", "2022_2025", "green", np.array([0.05, 0.25, 0.5, 0.75, 0.95]))
    assert np.all(np.diff(qs) > 0)
    inside = fresh["loss_s"].between(qs[0], qs[-1]).mean()
    assert 0.85 <= inside <= 0.95


def test_sc_quantiles_sit_below_green(model):
    q = np.array([0.5])
    assert model.quantiles("T2", "2022_2025", "sc", q)[0] < model.quantiles("T2", "2022_2025", "green", q)[0]


def test_round_trip_through_json(model):
    m2 = PitLossModel.from_dict(json.loads(json.dumps(model.to_dict())))
    q = np.array([0.1, 0.5, 0.9])
    for args in (("T1", "2026", "green"), ("NEW", "2022_2025", "sc"), ("T3", "2026", "vsc")):
        assert np.allclose(m2.quantiles(*args, q), model.quantiles(*args, q))
        assert np.allclose(m2.sample(*args, np.random.default_rng(3), 50), model.sample(*args, np.random.default_rng(3), 50))


def test_track_seen_only_in_the_other_era():
    m = PitLossModel().fit(stops(tracks={"T1": 20.0, "T2": 23.0}, races_per_era=(3, 0)).pipe(
        lambda d: pd.concat([d, stops(tracks={"T3": 26.0}, races_per_era=(0, 2), race0=900)])))
    mean, sd = m.location("T1", "2026", "green")
    assert np.isfinite(mean) and np.isfinite(sd)


def test_sample_matches_quantiles(model):
    s = model.sample("T2", "2026", "green", np.random.default_rng(0), 20000)
    q = model.quantiles("T2", "2026", "green", np.array([0.1, 0.5, 0.9]))
    assert np.quantile(s, [0.1, 0.5, 0.9]) == pytest.approx(q, abs=0.25)


def test_prior_sd_is_the_out_of_sample_race_level_error():
    # 20 tracks x 3 visits, race-level sd 1.5: a race median misses its track's level from the other two visits
    # by about 1.5 * sqrt(1 + 1/2) = 1.8 s; the in-sample residual sd would be only about 1.5 * sqrt(2/3) = 1.2 s
    tracks = {f"K{i:02d}": 18.0 + 0.5 * i for i in range(20)}
    rng = np.random.default_rng(5)
    rows = []
    for j, (track, level) in enumerate(tracks.items()):
        for v in range(3):
            race_level = level + 1.5 * rng.standard_normal()
            for i, x in enumerate(race_level + rng.laplace(0, 1.0, 15)):
                rows.append({"race": f"R{j:02d}{v}", "season": 2023 + v, "round": j, "track": track,
                             "era": "2022_2025", "driver": f"D{i}", "lap": 10 + i, "status": "green",
                             "loss_s": float(x), "reason": "ok"})
    m = PitLossModel(ridge=0.01, ridge_te=0.01).fit(pd.DataFrame(rows))
    assert 1.5 <= m.tau <= 2.2


def test_fit_without_any_sc_or_vsc_stops_falls_back_to_green():
    d = stops()
    m = PitLossModel().fit(d[d["status"] == "green"])
    assert m.ratio("sc") == 1.0
    assert np.isfinite(m.quantiles("T1", "2026", "sc", np.array([0.5]))).all()


def test_one_or_two_known_stops_do_not_move_the_level():
    # Las Vegas 2025: the first two known stops were 31.7 s and a 71.7 s slow stop
    m = PitLossModel().fit(stops())
    prior = m.location("T2", "2022_2025", "green")
    m.calibrate(pd.DataFrame({"status": ["green"] * 2, "loss_s": [prior[0] + 8.0, prior[0] + 49.0]}))
    assert m.location("T2", "2022_2025", "green") == pytest.approx(prior)


def test_three_known_stops_use_their_median_so_one_slow_stop_does_not_dominate():
    m = PitLossModel().fit(stops())
    p0 = m.location("T2", "2022_2025", "green")[0]
    m.calibrate(pd.DataFrame({"status": ["green"] * 3, "loss_s": [p0, p0, p0 + 49.0]}))
    assert m.location("T2", "2022_2025", "green")[0] == pytest.approx(p0, abs=0.01)
