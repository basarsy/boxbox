import numpy as np
import pytest
from fixtures import synthetic_race as syn
from fixtures.synthetic_race import make_synthetic_race

from boxbox.features.circle import reference_laps_by_lap
from boxbox.features.lap_flags import flag_laps
from boxbox.replay.frames import build_frames


@pytest.fixture(scope="module")
def race(tmp_path_factory):
    import os
    from unittest import mock

    from boxbox.data import store

    root = tmp_path_factory.mktemp("store")
    key = make_synthetic_race(root)
    with mock.patch.dict(os.environ, {"BOXBOX_DATA": str(root)}):
        laps = flag_laps(store.read_table(key, "laps"))
        tel = store.read_table(key, "telemetry")
        res = store.read_table(key, "results")
        quali = store.read_table(key, "quali_ref")
    refs = reference_laps_by_lap(laps, tel, quali)
    frames = build_frames(tel, laps, res, refs)
    return frames, laps, tel


def _car(frames, code):
    return frames[frames["driver"] == code].sort_values("t")


def test_columns_and_grid(race):
    f, laps, _ = race
    assert list(f.columns) == [
        "t", "driver", "lap", "dist_m", "angle", "x", "y",
        "in_pit", "laps_down", "retired", "stale",
    ]
    aaa = _car(f, "AAA")
    assert aaa["t"].iloc[0] == pytest.approx(100.0)
    # the grid runs on until the last classified car (BBB, a lap down) crosses the line
    assert aaa["t"].iloc[-1] == pytest.approx(laps[laps.driver == "BBB"]["lap_end_t"].max())
    assert np.allclose(np.diff(aaa["t"]), 0.25)
    assert aaa["x"].abs().max() < 200  # metres, not decimetres


def test_angles_increase_and_wrap_forward(race):
    f, _, _ = race
    a = _car(f, "AAA")["angle"].to_numpy()
    d = np.mod(np.diff(a), 2 * np.pi)
    assert ((d >= 0) & (d < np.pi)).all()
    assert (d > 0).any()


def test_short_gap_interpolates_without_stale(race):
    f, _, _ = race
    c = _car(f, "CCC")
    lap2 = c[(c["lap"] == 2) & (c["t"] > 185) & (c["t"] < 196)]
    assert len(lap2) > 0
    assert not lap2["stale"].any()
    gap = c[(c["t"] > syn.CCC_GAP[0] + 0.5) & (c["t"] < syn.CCC_GAP[1] - 0.2)]
    assert gap["dist_m"].nunique() == len(gap)  # still moving through the gap


def test_red_flag_holds_position(race):
    f, _, _ = race
    stop = f[(f["t"] > syn.RF_START + 1) & (f["t"] < syn.RF_END - 1)]
    assert set(stop["driver"]) == {"AAA", "BBB"}  # CCC retired earlier
    for _, g in stop.groupby("driver"):
        assert g["stale"].all()
        assert g["dist_m"].nunique() == 1
        assert g["x"].nunique() == 1 and g["y"].nunique() == 1
        assert g["angle"].nunique() == 1
    after = f[(f["t"] > syn.RF_END + 1) & (f["t"] < syn.RF_END + 5)]
    assert not after["stale"].any()


def test_retired_car_leaves_circle(race):
    f, _, tel = race
    last = tel[tel["driver"] == "CCC"]["t"].max()
    c = _car(f, "CCC")
    assert (c[c["t"] > last]["retired"]).all()
    assert not c[c["t"] > last]["retired"].empty
    assert len(c[c["t"] > last]) == 1  # emitted once, then dropped
    assert not c[c["t"] <= last]["retired"].any()
    assert c["t"].max() <= last + 0.25 + 1e-9


def test_lapped_car_flag(race):
    f, _, _ = race
    b = _car(f, "BBB").reset_index(drop=True)
    ld = b["laps_down"].to_numpy()
    assert (np.diff(ld) >= 0).all()
    assert ld[0] == 0 and ld[-1] == 1
    # BBB crosses the line (lap 4 -> 5) after being lapped: flag is steady either side
    k = b.index[(b["lap"] == 5) & (b["lap"].shift(1) == 4)][0]
    assert ld[k - 3 : k + 3].tolist() == [1] * 6
    # and the leader is never lapped
    assert (_car(f, "AAA")["laps_down"] == 0).all()


def test_in_pit_window(race):
    f, _, _ = race
    b = _car(f, "BBB")
    expect = (b["t"] >= syn.PIT_IN_T) & (b["t"] <= syn.PIT_OUT_T)
    assert (b["in_pit"] == expect).all()
    assert b["in_pit"].sum() > 0
    assert not _car(f, "AAA")["in_pit"].any()


def test_uneven_lap_distances_do_not_freeze_or_jump_at_the_line(race):
    f, _, _ = race
    a = _car(f, "AAA").reset_index(drop=True)
    step = 2 * np.pi * 0.25 / 60.0
    live = ~(a["stale"] | a["stale"].shift(1, fill_value=True))
    d = np.mod(a["angle"].diff(), 2 * np.pi)[live]
    # no frozen frame (step 0) and no jump at the line; the reference lap (taken from a
    # car whose first sample sits a few metres past the line) may shorten one step
    assert ((d > 0.25 * step) & (d < 1.75 * step)).all(), d[(d <= 0.25 * step) | (d >= 1.75 * step)]
    assert (a["lap"].diff().dropna() >= 0).all()


def test_in_pit_geometry_covers_lane_when_stamps_are_late(tmp_path, monkeypatch):
    from boxbox.data import store

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    laps = flag_laps(store.read_table(key, "laps"))
    tel = store.read_table(key, "telemetry")
    res = store.read_table(key, "results")
    refs = reference_laps_by_lap(laps, tel, store.read_table(key, "quali_ref"))
    base = _car(build_frames(tel, laps, res, refs), "BBB")
    geo = _car(build_frames(tel, laps, res, refs, pit_entry_m=900.0, pit_exit_m=300.0), "BBB")
    # BBB's stamped pit window is [330, 355]; the lane (lap 3 past 900 m, lap 4 before 300 m)
    # starts earlier and ends later
    assert not base[base["t"] < syn.PIT_IN_T]["in_pit"].any()
    early = geo[(geo["t"] < syn.PIT_IN_T) & geo["in_pit"]]
    assert len(early) > 0 and (early["lap"] == 3).all() and (early["dist_m"] >= 900).all()
    late = geo[(geo["t"] > syn.PIT_OUT_T) & geo["in_pit"]]
    assert len(late) > 0 and (late["lap"] == 4).all() and (late["dist_m"] <= 300).all()
    assert not _car(build_frames(tel, laps, res, refs, pit_entry_m=900.0, pit_exit_m=300.0), "AAA")["in_pit"].any()


def test_in_pit_window_is_bounded_without_a_following_out_lap(tmp_path, monkeypatch):
    from boxbox.data import store

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    laps = flag_laps(store.read_table(key, "laps"))
    tel = store.read_table(key, "telemetry")
    res = store.read_table(key, "results")
    refs = reference_laps_by_lap(laps, tel, store.read_table(key, "quali_ref"))
    # AAA stops on lap 2 (t=160-180 stamp window) and the next lap is not flagged pit_out
    i = laps.index[(laps.driver == "AAA") & (laps.lap == 2)][0]
    laps["pit_exit_t"] = np.nan
    laps.loc[i, ["pit_in", "pit_in_t", "pit_exit_t"]] = [True, 160.0, 180.0]
    a = _car(build_frames(tel, laps, res, refs), "AAA")
    assert a[(a["t"] >= 160) & (a["t"] <= 180)]["in_pit"].all()
    assert not a[a["t"] > 180.5]["in_pit"].any()
    # without an exit stamp it is still capped, not open to the end of the race
    laps = laps.drop(columns="pit_exit_t")
    a = _car(build_frames(tel, laps, res, refs), "AAA")
    assert not a[a["t"] > 160 + 41]["in_pit"].any()


def _synthetic_inputs(tmp_path, monkeypatch):
    from boxbox.data import store

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    laps = flag_laps(store.read_table(key, "laps"))
    tel = store.read_table(key, "telemetry")
    res = store.read_table(key, "results")
    refs = reference_laps_by_lap(laps, tel, store.read_table(key, "quali_ref"))
    return tel, laps, res, refs


def test_single_sample_lap_does_not_poison_the_car(tmp_path, monkeypatch):
    tel, laps, res, refs = _synthetic_inputs(tmp_path, monkeypatch)
    # AAA keeps one sample, at the line, on lap 3: that lap has no measurable length
    drop = (tel["driver"] == "AAA") & (tel["lap"] == 3)
    first = tel[drop].index[0]
    tel = tel.drop(tel[drop].index.drop(first))
    tel.loc[first, "dist_m"] = 0.0
    a = _car(build_frames(tel, laps, res, refs), "AAA")
    assert np.isfinite(a[["angle", "dist_m", "x", "y"]].to_numpy()).all()
    prog = (a["lap"] - 1) + a["angle"] / (2 * np.pi)
    assert (np.diff(prog.to_numpy()) >= -1e-9).all()
    late = a[a["t"] > 400]
    assert late["lap"].iloc[-1] == 6 and late["angle"].nunique() > 10


def test_grid_runs_on_until_the_cars_behind_cross_the_line(tmp_path, monkeypatch):
    tel, laps, res, refs = _synthetic_inputs(tmp_path, monkeypatch)
    win_end = laps[laps.driver == "AAA"]["lap_end_t"].max()
    bbb_end = laps[laps.driver == "BBB"]["lap_end_t"].max()
    # P2 finishes 10 s after the winner
    laps.loc[(laps.driver == "BBB") & (laps.lap == 5), "lap_end_t"] = win_end + 10.0
    f = build_frames(tel, laps, res, refs)
    assert f["t"].max() == pytest.approx(win_end + 10.0, abs=0.25)
    # never beyond the cap, however late a straggler is
    laps.loc[(laps.driver == "BBB") & (laps.lap == 5), "lap_end_t"] = win_end + 500.0
    f = build_frames(tel, laps, res, refs)
    assert f["t"].max() <= win_end + 120.0 + 1e-9
    assert bbb_end > win_end
