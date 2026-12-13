import numpy as np
import pandas as pd
import pytest
from fixtures.synthetic_race import make_synthetic_race

from boxbox.data import store
from boxbox.data.quality import DefectiveTelemetry, check_telemetry, fast_stuck_share
from boxbox.replay.build import build_race


def _tel(n=1000, speed=250.0, stuck_from=None):
    """One driver, one lap: moving at ``speed`` km/h, with x/y frozen from sample ``stuck_from`` on."""
    x = np.arange(n, dtype=float) * 10
    y = np.zeros(n)
    if stuck_from is not None:
        x[stuck_from:] = x[stuck_from]
        y[stuck_from:] = y[stuck_from]
    return pd.DataFrame({"driver": "AAA", "lap": 1, "t": np.arange(n) * 0.24, "x": x, "y": y,
                         "speed": speed, "dist_m": np.arange(n) * 17.0})


def test_moving_car_with_changing_position_is_healthy():
    tel = _tel()
    assert fast_stuck_share(tel) == 0.0
    check_telemetry(tel)


def test_fast_car_whose_position_never_changes_is_defective():
    # 2026 R13: OpenF1's location feed went dead for the whole field while the cars kept racing
    tel = _tel(stuck_from=100)
    assert fast_stuck_share(tel) == pytest.approx(0.9, abs=0.01)
    with pytest.raises(DefectiveTelemetry, match="location feed"):
        check_telemetry(tel)


def test_parked_cars_are_not_a_defect():
    # a red flag leaves cars stationary in the pit lane: unchanged x/y at 0 km/h is real
    tel = _tel(speed=0.0, stuck_from=100)
    assert fast_stuck_share(tel) == 0.0
    check_telemetry(tel)


def test_threshold_separates_a_few_glitches_from_a_dead_feed():
    check_telemetry(_tel(stuck_from=960))  # 4% stuck while fast
    with pytest.raises(DefectiveTelemetry):
        check_telemetry(_tel(stuck_from=800))  # 20% stuck while fast


def test_positions_are_compared_within_a_lap_not_across_laps():
    # the first sample of a lap has no predecessor, so identical x/y at a lap boundary is not "stuck"
    a, b = _tel(10), _tel(10)
    b["lap"] = 2
    assert fast_stuck_share(pd.concat([a, b], ignore_index=True)) == 0.0


def test_no_fast_samples_is_not_a_defect():
    assert fast_stuck_share(_tel(speed=50.0, stuck_from=1)) == 0.0
    assert fast_stuck_share(_tel(0)) == 0.0


def test_build_refuses_defective_race_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    tel = store.read_table(key, "telemetry")
    tel["speed"] = 250.0  # the fixture's toy speeds are all below the "fast" cut-off
    tel["x"] = 0.0
    tel["y"] = 0.0
    store.write_table(key, "telemetry", tel)
    with pytest.raises(DefectiveTelemetry):
        build_race(key)
    d = store.race_dir(key)
    assert not (d / "layout.json").exists() and not (d / "frames.parquet").exists()
