import numpy as np
import pandas as pd
import pytest

from boxbox.models.pitstops import measure_stops

DRIVERS = ["AAA", "BBB", "CCC", "DDD", "EEE"]
PACE = [0.0, 0.0, 0.0, 1.5, 0.0]  # removing any one pitting car leaves the field median at 90 s
N_LAPS = 12


def race(stops=(), n_laps=N_LAPS):
    """Synthetic ``laps_flagged``: driver i laps 90 + PACE[i] s on MEDIUM. ``stops`` = dicts with driver, lap,
    in_extra, out_extra and optional label_on_in_lap / tyre_change / in_status / out_status."""
    rows = []
    for i, d in enumerate(DRIVERS):
        t = 0.0
        for lap in range(1, n_laps + 1):
            lt = 90.0 + PACE[i]
            t += lt
            rows.append({"driver": d, "lap": lap, "lap_time_s": lt, "compound": "MEDIUM", "tyre_age": lap - 1,
                         "stint": 1, "pit_in_t": np.nan, "pit_exit_t": np.nan, "track_status": "1",
                         "lap_end_t": t, "is_in_lap": False, "is_out_lap": False, "is_lap1": lap == 1,
                         "is_sc_vsc": False, "is_red": False, "era": "2022_2025"})
    df = pd.DataFrame(rows)
    for s in stops:
        me = df["driver"] == s["driver"]
        L = s["lap"]
        df.loc[me & (df["lap"] == L), ["lap_time_s", "is_in_lap", "pit_in_t", "pit_exit_t"]] = [
            df.loc[me & (df["lap"] == L), "lap_time_s"].iloc[0] + s.get("in_extra", 12.0), True, 1000.0, 1025.0]
        df.loc[me & (df["lap"] == L + 1), ["lap_time_s", "is_out_lap"]] = [
            df.loc[me & (df["lap"] == L + 1), "lap_time_s"].iloc[0] + s.get("out_extra", 11.0), True]
        df.loc[me & (df["lap"] >= L + 1), "stint"] += 1
        if s.get("tyre_change", True):
            first = L if s.get("label_on_in_lap") else L + 1
            after = me & (df["lap"] >= first)
            df.loc[after, "compound"] = "HARD"
            df.loc[after, "tyre_age"] = df.loc[after, "lap"] - first
        for col, lap in (("in_status", L), ("out_status", L + 1)):
            if col in s:
                df.loc[me & (df["lap"] == lap), "track_status"] = s[col]
    df["lap_end_t"] = df.groupby("driver")["lap_time_s"].cumsum()
    return df


GREEN = pd.DataFrame({"t": [0.0], "code": ["1"]})


def one(df, status=GREEN, driver="BBB"):
    out = measure_stops(df, status)
    return out[out["driver"] == driver].iloc[0]


def test_loss_is_time_lost_against_the_field():
    r = one(race([{"driver": "BBB", "lap": 6}]))
    assert r["reason"] == "ok"
    assert r["status"] == "green"
    assert r["loss_s"] == pytest.approx(23.0, abs=0.01)
    assert r["lane_s"] == pytest.approx(25.0)


def test_a_slow_driver_has_the_same_loss():
    assert one(race([{"driver": "DDD", "lap": 6}]), driver="DDD")["loss_s"] == pytest.approx(23.0, abs=0.01)


def test_pass_through_without_tyre_change_is_not_a_stop():
    out = measure_stops(race([{"driver": d, "lap": 6, "tyre_change": False} for d in DRIVERS]), GREEN)
    assert len(out) == len(DRIVERS)
    assert (out["reason"] == "no_tyre_change").all()
    assert out["loss_s"].isna().all()


def test_new_set_labelled_on_the_in_lap_still_counts():
    r = one(race([{"driver": "BBB", "lap": 6, "label_on_in_lap": True}]))
    assert r["reason"] == "ok"
    assert r["loss_s"] == pytest.approx(23.0, abs=0.01)


@pytest.mark.parametrize(("code", "status"), [("4", "sc"), ("6", "vsc"), ("7", "vsc"), ("2", "green")])
def test_status_is_read_at_pit_entry(code, status):
    df = race([{"driver": "BBB", "lap": 6}])
    entry = df.loc[(df["driver"] == "BBB") & (df["lap"] == 6), "lap_end_t"].iloc[0]
    st = pd.DataFrame({"t": [0.0, entry - 1.0], "code": ["1", code]})
    assert one(df, st)["status"] == status


def test_red_flag_stop_is_excluded():
    r = one(race([{"driver": "BBB", "lap": 6, "in_status": "15"}]))
    assert (r["status"], r["reason"]) == ("red", "red")
    assert np.isnan(r["loss_s"])


def test_lap1_stop_is_excluded():
    assert one(race([{"driver": "BBB", "lap": 1}]))["reason"] == "lap1"


def test_stop_on_the_last_lap_has_no_out_lap():
    df = race([{"driver": "BBB", "lap": 6}])
    df.loc[(df["driver"] == "CCC") & (df["lap"] == N_LAPS), ["is_in_lap"]] = True
    out = measure_stops(df, GREEN)
    assert out.loc[out["driver"] == "CCC", "reason"].iloc[0] == "no_out_lap"


def test_whole_field_pitting_together_has_no_field():
    out = measure_stops(race([{"driver": d, "lap": 6} for d in DRIVERS]), GREEN)
    assert (out["reason"] == "no_field").all()


def test_no_reference_laps():
    df = race([{"driver": "BBB", "lap": 6}])
    window = (df["driver"] == "BBB") & df["lap"].between(1, 12) & ~df["lap"].isin([5, 6, 7])
    df.loc[window, "lap_time_s"] = np.nan
    r = one(df)
    assert r["reason"] == "no_reference"
    assert np.isnan(r["loss_s"])


def test_missing_lap_end_falls_back_to_lap_status_codes():
    df = race([{"driver": "BBB", "lap": 6, "in_status": "14"}])
    df.loc[(df["driver"] == "BBB") & (df["lap"] == 6), "lap_end_t"] = np.nan
    assert one(df)["status"] == "sc"


def test_wet_tyres_mark_a_transition_but_keep_the_loss():
    df = race([{"driver": "BBB", "lap": 6}])
    df.loc[(df["driver"] == "BBB") & (df["lap"] <= 6), "compound"] = "INTERMEDIATE"
    r = one(df)
    assert r["reason"] == "transition"
    assert r["loss_s"] == pytest.approx(23.0, abs=0.01)


def test_a_jump_in_field_pace_marks_a_transition():
    df = race([{"driver": "BBB", "lap": 6}])
    df.loc[df["lap"] >= 8, "lap_time_s"] -= 10.0  # the track dries: everyone 10 s faster from lap 8
    assert one(df)["reason"] == "transition"


def test_a_small_field_pace_drift_is_not_a_transition():
    df = race([{"driver": "BBB", "lap": 6}])
    df["lap_time_s"] -= 0.3 * df["lap"]  # fuel burn and rubbering in
    assert one(df)["reason"] == "ok"


@pytest.mark.parametrize(("in_status", "out_status"), [("1", "16"), ("61", "1"), ("1", "14")])
def test_green_stop_that_meets_a_safety_car_or_vsc_is_mixed_but_keeps_its_loss(in_status, out_status):
    # entered under green, but a VSC or SC ran during the in-lap or out-lap: the field-relative loss is distorted
    r = one(race([{"driver": "BBB", "lap": 6, "in_status": in_status, "out_status": out_status}]))
    assert (r["status"], r["reason"]) == ("green", "mixed")
    assert r["loss_s"] == pytest.approx(23.0, abs=0.01)


def test_a_yellow_flag_during_a_green_stop_is_still_ok():
    assert one(race([{"driver": "BBB", "lap": 6, "in_status": "12", "out_status": "21"}]))["reason"] == "ok"


def test_a_stop_entered_under_vsc_is_not_mixed():
    df = race([{"driver": "BBB", "lap": 6, "in_status": "16", "out_status": "671"}])
    entry = df.loc[(df["driver"] == "BBB") & (df["lap"] == 6), "lap_end_t"].iloc[0]
    st = pd.DataFrame({"t": [0.0, entry - 20.0], "code": ["1", "6"]})
    assert (one(df, st)["status"], one(df, st)["reason"]) == ("vsc", "ok")
