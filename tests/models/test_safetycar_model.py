import numpy as np
import pandas as pd
import pytest

from boxbox.models.safetycar import SC_MAX_LAPS, SafetyCarModel

TRUE = {"sc": 0.010, "vsc": 0.010, "red": 0.001, "lap1_sc": 8.0, "early": 2.0, "restart": 2.5, "wet": 2.5,
        "vsc_2026": 3.0}


def simulate(n_races=300, n_laps=60, n_tracks=12, tau=0.3, seed=0, era_2026=80, wet_share=0.2):
    """Synthetic (risk, per) drawn from known hazards. An SC or red keeps the next 3 laps busy, a VSC 1 lap."""
    rng = np.random.default_rng(seed)
    u = rng.normal(0.0, tau, n_tracks) if tau > 0 else np.zeros(n_tracks)
    risk, per = [], []
    for i in range(n_races):
        race, track = f"R{i:03d}", f"T{i % n_tracks:02d}"
        era = "2026" if i >= n_races - era_2026 else "2022_2025"
        wet_laps = set(range(10, 26)) if rng.random() < wet_share else set()
        busy_until, last_end = 0, None
        for lap in range(1, n_laps + 1):
            if lap <= busy_until:
                continue
            restart = last_end is not None and 1 <= lap - last_end <= 3
            m = (TRUE["early"] if lap in (2, 3) else 1.0) * (TRUE["restart"] if restart else 1.0) \
                * (TRUE["wet"] if lap in wet_laps else 1.0) * np.exp(u[i % n_tracks])
            lam = {"sc": TRUE["sc"] * m * (TRUE["lap1_sc"] if lap == 1 else 1.0),
                   "vsc": TRUE["vsc"] * m * (TRUE["vsc_2026"] if era == "2026" else 1.0),
                   "red": TRUE["red"] * (5.0 if lap == 1 else 1.0)}
            tot = sum(lam.values())
            y = "none"
            if rng.random() < 1 - np.exp(-tot):
                y = rng.choice(list(lam), p=np.array(list(lam.values())) / tot)
            risk.append({"race": race, "track": track, "era": era, "lap": lap, "wet": lap in wet_laps,
                         "restart": restart, "y": y})
            if y != "none":
                length = 1 if y == "vsc" else 3
                per.append({"race": race, "kind": y, "t0": lap * 90.0, "t1": lap * 90.0 + 100.0 * length,
                            "lap0": lap, "lap1": lap + length, "chain": f"{race}:{lap}", "first": True})
                busy_until = last_end = lap + length
    return pd.DataFrame(risk), pd.DataFrame(per)


@pytest.fixture(scope="module")
def fitted():
    risk, per = simulate()
    return SafetyCarModel().fit(risk, per), risk


def test_recovers_multipliers(fitted):
    m, _ = fitted
    for name, truth in [("b_sc", TRUE["lap1_sc"]), ("r", TRUE["restart"]), ("w", TRUE["wet"]),
                        ("d_vsc", TRUE["vsc_2026"]), ("g", TRUE["early"])]:
        assert truth / 1.6 < np.exp(m.coef[name]) < truth * 1.6, name


def test_probabilities_sum_to_one_and_in_range(fitted):
    m, risk = fitted
    p = m.hazard_frame(risk)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert ((p > 0) & (p < 1)).all().all()


def test_track_effect_is_found_when_present():
    # 40 tracks so the estimate is not dominated by the spread of a handful of draws
    risk, per = simulate(n_races=400, n_tracks=40, tau=0.4, seed=6)
    assert 0.2 <= SafetyCarModel().fit(risk, per).tau <= 0.6


def test_no_track_variation_gives_small_tau():
    risk, per = simulate(tau=0.0, seed=1)
    assert SafetyCarModel().fit(risk, per).tau < 0.2


def test_unseen_track_uses_exp_half_tau_sq(fitted):
    m, _ = fitted
    seen = m.hazard("2022_2025", "T00", 20, False, False)
    new = m.hazard("2022_2025", "NEW", 20, False, False)
    lam = lambda p, k: -np.log(p["none"]) * p[k] / (1 - p["none"])  # noqa: E731
    pooled_sc = np.exp(m.coef["a_sc"])
    assert lam(new, "sc") == pytest.approx(pooled_sc * np.exp(m.tau**2 / 2), rel=1e-9)
    assert lam(seen, "sc") == pytest.approx(pooled_sc * np.exp(m.track_effect["T00"]), rel=1e-9)


def test_missing_2026_and_wet_fall_back_to_prior():
    risk, per = simulate(n_races=150, era_2026=0, wet_share=0.0, seed=2)
    m = SafetyCarModel().fit(risk, per)
    assert all(np.isfinite(v) for v in m.coef.values())
    assert abs(m.coef["d_vsc"]) < 0.5 and abs(m.coef["w"]) < 0.5


def _chains():
    rows = []
    for i, kinds in enumerate([["vsc", "sc"], ["sc"], ["sc", "red"], ["sc"]]):
        t = 1000.0 * i
        for j, k in enumerate(kinds):
            length = {"vsc": 100.0, "sc": 400.0, "red": 1200.0}[k]
            rows.append({"race": "R", "kind": k, "t0": t, "t1": t + length, "lap0": 10 * i + j, "lap1": 10 * i + j + 3,
                         "chain": f"R:{i}", "first": j == 0})
            t += length + 1.0
    return pd.DataFrame(rows)


def test_escalation_and_durations():
    risk, _ = simulate(n_races=40, seed=3)
    m = SafetyCarModel().fit(risk, _chains())
    assert m.escalation["sc"] == pytest.approx((1 + 1) / (4 + 2))  # 4 SC periods, one followed by a red
    assert m.escalation["vsc"] == pytest.approx((1 + 1) / (1 + 2))
    pmf = np.array(m.sc_pmf)
    assert len(pmf) == SC_MAX_LAPS and pmf.sum() == pytest.approx(1.0)
    assert pmf[2] == pytest.approx((4 + 0.5) / (4 + 0.5 * SC_MAX_LAPS))  # all four SCs last 3 laps
    rng = np.random.default_rng(0)
    draws = [m.sample_duration("sc", rng) for _ in range(200)]
    assert all(isinstance(d, int) and 1 <= d <= SC_MAX_LAPS for d in draws)
    assert 99.0 <= m.sample_duration("vsc", rng) <= 101.0
    assert isinstance(m.escalates("sc", rng), bool)


def test_round_trip(fitted):
    m, risk = fitted
    m2 = SafetyCarModel.from_dict(m.to_dict())
    pd.testing.assert_frame_equal(m.hazard_frame(risk), m2.hazard_frame(risk))
