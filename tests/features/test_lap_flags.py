import numpy as np
import pandas as pd

from boxbox.features.lap_flags import flag_laps

FLAGS = ["is_in_lap", "is_out_lap", "is_lap1", "is_sc_vsc", "is_red", "is_yellow", "is_traffic"]


def _row(driver="VER", lap=10, lap_time_s=90.0, pit_in=False, pit_out=False,
         track_status="1", lap_end_t=1000.0):
    return {
        "driver": driver, "lap": lap, "lap_time_s": lap_time_s,
        "pit_in": pit_in, "pit_out": pit_out, "track_status": track_status,
        "lap_end_t": lap_end_t,
    }


def test_flags_each_condition():
    rows = [
        _row(lap=2, pit_in=True),
        _row(lap=3, pit_out=True),
        _row(lap=1),
        _row(lap=4, track_status="4"),
        _row(lap=5, track_status="6"),
        _row(lap=6, track_status="7"),
        _row(lap=7, track_status="5"),
        _row(lap=8, track_status="2"),
    ]
    # traffic: lap 9, two cars 0.5 s apart; the second is in traffic
    rows += [_row(driver="HAM", lap=9, lap_end_t=500.0), _row(driver="NOR", lap=9, lap_end_t=500.5)]
    out = flag_laps(pd.DataFrame(rows))
    expected = ["is_in_lap", "is_out_lap", "is_lap1", "is_sc_vsc", "is_sc_vsc",
                "is_sc_vsc", "is_red", "is_yellow"]
    for i, name in enumerate(expected):
        row = out.iloc[i]
        assert [f for f in FLAGS if row[f]] == [name]
        assert not row["is_clean"]
    traffic = out.iloc[9]
    assert [f for f in FLAGS if traffic[f]] == ["is_traffic"]
    assert not traffic["is_clean"]


def test_clean_lap():
    df = pd.DataFrame([_row(driver="A", lap_end_t=100.0), _row(driver="B", lap_end_t=102.5)])
    out = flag_laps(df)
    assert out["is_clean"].tolist() == [True, True]
    assert out["gap_ahead_s"].iloc[1] == 2.5


def test_nan_lap_time_not_clean():
    out = flag_laps(pd.DataFrame([_row(lap_time_s=np.nan)]))
    assert not out["is_clean"].iloc[0]


def test_traffic_uses_same_lap_previous_car():
    df = pd.DataFrame([
        _row(driver="A", lap=10, lap_end_t=100.0),
        _row(driver="B", lap=10, lap_end_t=100.6),
        _row(driver="C", lap=10, lap_end_t=103.0),
        _row(driver="A", lap=11, lap_end_t=190.0),  # different lap must not matter
    ])
    out = flag_laps(df)
    gaps = out["gap_ahead_s"].iloc[:3].to_numpy()
    assert gaps[0] == np.inf
    np.testing.assert_allclose(gaps[1:], [0.6, 2.4])
    assert out["is_traffic"].iloc[:3].tolist() == [False, True, False]


def test_unsorted_input_keeps_order():
    df = pd.DataFrame([
        _row(driver="C", lap=10, lap_end_t=103.0),
        _row(driver="A", lap=10, lap_end_t=100.0),
        _row(driver="B", lap=10, lap_end_t=100.6),
    ])
    out = flag_laps(df)
    assert out["driver"].tolist() == ["C", "A", "B"]
    assert out["is_traffic"].tolist() == [False, False, True]


def test_nan_lap_end_t_gives_nan_gap_and_no_traffic():
    df = pd.DataFrame([
        _row(driver="A", lap_end_t=100.0),
        _row(driver="B", lap_end_t=np.nan),
        _row(driver="C", lap_end_t=100.3),
    ])
    out = flag_laps(df)
    assert np.isnan(out["gap_ahead_s"].iloc[1])
    assert not out["is_traffic"].iloc[1]
    assert out["is_traffic"].iloc[2]  # gap measured to A, NaN rows skipped


def test_row_count_unchanged():
    df = pd.DataFrame([_row(driver=d, lap_end_t=100.0 + i) for i, d in enumerate("ABCD")])
    out = flag_laps(df)
    assert len(out) == len(df)
    assert out.index.equals(df.index)


def test_in_lap_inferred_from_next_out_lap_when_pit_records_are_missing():
    # OpenF1 has no /pit records for early 2023, but the lap data still marks out-laps
    rows = [
        _row(driver="VER", lap=5),
        _row(driver="VER", lap=6),                  # no pit record, but lap 7 is an out-lap
        _row(driver="VER", lap=7, pit_out=True),
        _row(driver="HAM", lap=6),                  # a different driver's out-lap must not leak
    ]
    out = flag_laps(pd.DataFrame(rows))
    assert list(out["is_in_lap"]) == [False, True, False, False]
    assert list(out["pit_in"]) == [False, True, False, False]  # build and frames read this column


def test_in_lap_inference_needs_the_same_driver_and_consecutive_laps():
    rows = [
        _row(driver="VER", lap=4),
        _row(driver="VER", lap=8, pit_out=True),    # lap 7 missing: lap 4 is not the in-lap
        _row(driver="HAM", lap=1, pit_out=True),    # pit-lane start: no lap 0 to flag
    ]
    out = flag_laps(pd.DataFrame(rows))
    assert not out["is_in_lap"].any()
