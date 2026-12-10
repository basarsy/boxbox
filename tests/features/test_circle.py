import numpy as np
import pandas as pd
import pytest

from boxbox.features.circle import (
    ReferenceLap,
    angle_at,
    fallback_from_quali,
    ghost_angle,
    reference_lap,
    reference_laps_by_lap,
)

REF = ReferenceLap(
    dist_m=np.array([0.0, 500.0, 1000.0]),
    t_s=np.array([0.0, 20.0, 80.0]),
    total_s=80.0,
)


def _laps_and_tel(times: dict[int, float], clean: set[int]):
    rows, tel = [], []
    start = 100.0
    for lap, lt in times.items():
        rows.append({
            "driver": "VER", "lap": lap, "lap_time_s": lt,
            "lap_start_t": start, "lap_end_t": start + lt,
            "is_clean": lap in clean,
        })
        d = np.linspace(0, 1000, 11)
        t = start + lt * (d / 1000) ** 1.0
        tel.append(pd.DataFrame({"driver": "VER", "lap": lap, "t": t, "dist_m": d}))
        start += lt
    return pd.DataFrame(rows), pd.concat(tel, ignore_index=True)


def _quali(pole=80.0):
    d = np.linspace(0, 1000, 11)
    return pd.DataFrame({"dist_m": d, "t": pole * d / 1000})


def test_arc_is_proportional_to_time():
    assert angle_at(REF, np.array([500.0]))[0] == pytest.approx(2 * np.pi * 20 / 80)
    a = angle_at(REF, np.array([250.0, 750.0]))
    assert a[1] - a[0] == pytest.approx(2 * np.pi * 40 / 80)  # t=10 s -> t=50 s


def test_angle_wraps_at_lap_length():
    assert angle_at(REF, np.array([1000.0]))[0] == pytest.approx(0.0, abs=1e-9)
    assert angle_at(REF, np.array([1500.0]))[0] == pytest.approx(2 * np.pi * 20 / 80)


def test_reference_uses_only_earlier_laps():
    laps, tel = _laps_and_tel({1: 120, 2: 90, 3: 90, 4: 100, 5: 100, 6: 100},
                              clean={2, 3, 4, 5, 6})
    fb = fallback_from_quali(_quali())
    assert reference_lap(laps, tel, 4, fb).total_s == pytest.approx(90)
    assert reference_lap(laps, tel, 7, fb).total_s == pytest.approx(100)
    r = reference_lap(laps, tel, 7, fb)
    assert r.t_s[0] == 0 and r.t_s[-1] == pytest.approx(100)
    assert r.dist_m[0] == 0 and np.all(np.diff(r.dist_m) > 0)


def test_falls_back_to_quali_before_any_clean_lap():
    laps, tel = _laps_and_tel({1: 120}, clean=set())
    fb = fallback_from_quali(_quali(80.0))
    assert fb.total_s == pytest.approx(80 * 1.08)
    assert reference_lap(laps, tel, 2, fb) is fb


def test_empty_quali_falls_back_to_first_clean_race_lap():
    laps, tel = _laps_and_tel({1: 120, 2: 91, 3: 90}, clean={2, 3})
    refs = reference_laps_by_lap(laps, tel, pd.DataFrame(columns=["dist_m", "t"]))
    assert sorted(refs) == [1, 2, 3]
    assert refs[1].total_s == pytest.approx(91)
    assert refs[3].total_s == pytest.approx(91)


def test_empty_quali_and_no_clean_laps_raises():
    laps, tel = _laps_and_tel({1: 120}, clean=set())
    with pytest.raises(ValueError):
        reference_laps_by_lap(laps, tel, pd.DataFrame(columns=["dist_m", "t"]))


def test_ghost_angle_is_seconds_behind():
    assert ghost_angle(REF, 0.5, 20.0) == pytest.approx((0.5 - 2 * np.pi * 20 / 80) % (2 * np.pi))


def test_reference_skips_closest_lap_without_telemetry():
    laps, tel = _laps_and_tel({1: 120, 2: 90, 3: 91, 4: 100}, clean={2, 3, 4})
    tel = tel[tel["lap"] != 3]  # median-closest lap (91) has no telemetry
    fb = fallback_from_quali(_quali())
    r = reference_lap(laps, tel, 5, fb)
    assert r.total_s == pytest.approx(91)
    assert len(r.dist_m) >= 2
