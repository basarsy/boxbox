import numpy as np
import pandas as pd

from boxbox.models.safetycar import periods, risk_laps

N_LAPS = 20


def laps(first_start=0.0, wet=()):
    """Three drivers, 20 laps of 100 s; the leader's lap L starts at first_start + 100 (L - 1)."""
    rows = []
    for d in ("AAA", "BBB", "CCC"):
        for lap in range(1, N_LAPS + 1):
            start = first_start + 100.0 * (lap - 1)
            comp = "INTERMEDIATE" if (d == "AAA" and lap in wet) else "MEDIUM"
            rows.append({"driver": d, "lap": lap, "lap_start_t": start, "lap_end_t": start + 100.0,
                         "lap_time_s": 100.0, "compound": comp})
    return pd.DataFrame(rows)


def status(*changes):
    """changes: (t, code) after the green start."""
    t = [0.0] + [c[0] for c in changes]
    code = ["1"] + [c[1] for c in changes]
    return pd.DataFrame({"t": t, "code": code, "message": [""] * len(t)})


def test_period_laps_and_chain():
    p = periods(status((450, "6"), (500, "7"), (520, "4"), (800, "1")), laps())
    assert p["kind"].tolist() == ["vsc", "sc"]
    assert p["lap0"].tolist() == [5, 6]
    assert p["lap1"].tolist() == [6, 9]
    assert p["chain"].nunique() == 1
    assert p["first"].tolist() == [True, False]


def test_a_gap_of_five_seconds_or_more_starts_a_new_chain():
    p = periods(status((450, "6"), (520, "1"), (530, "4"), (800, "1")), laps())
    assert p["chain"].nunique() == 2
    assert p["first"].tolist() == [True, True]


def test_unfinished_period_ends_at_last_lap():
    p = periods(status((1850, "4")), laps())
    assert p["lap1"].tolist() == [N_LAPS]
    assert np.isnan(p["t1"].iloc[0])


def test_period_before_lap1_counts_on_lap1():
    p = periods(status((10, "4"), (300, "1")), laps(first_start=50.0))
    assert p["lap0"].tolist() == [1]


def test_yellow_is_not_a_period():
    assert periods(status((300, "2"), (350, "1")), laps()).empty


def test_risk_laps_skip_running_period_and_mark_restart():
    r = risk_laps(status((450, "4"), (750, "1")), laps()).set_index("lap")
    assert not {6, 7, 8} & set(r.index)
    assert r.loc[5, "y"] == "sc"
    assert r.loc[[9, 10, 11], "restart"].all()
    assert not r.loc[12, "restart"]
    assert (r.drop(index=5)["y"] == "none").all()


def test_escalation_is_not_a_new_event():
    r = risk_laps(status((450, "6"), (500, "7"), (520, "4"), (800, "1")), laps())
    ev = r[r["y"] != "none"]
    assert ev["lap"].tolist() == [5]
    assert ev["y"].tolist() == ["vsc"]


def test_new_event_on_lap_that_started_under_previous_period():
    r = risk_laps(status((400, "4"), (650, "1"), (680, "6"), (720, "1")), laps()).set_index("lap")
    assert r.loc[7, "y"] == "vsc"
    assert not r.loc[7, "restart"]
    assert 8 not in r.index  # the VSC (680-720 s) is still running when lap 8 starts at 700 s
    assert r.loc[9, "restart"]


def test_wet_flag():
    r = risk_laps(status(), laps(wet=(3,))).set_index("lap")
    assert r.loc[3, "wet"]
    assert not r.drop(index=3)["wet"].any()


def test_race_without_periods():
    r = risk_laps(status(), laps())
    assert r["lap"].tolist() == list(range(1, N_LAPS + 1))
    assert (r["y"] == "none").all()
    assert not r["restart"].any()


def test_periods_after_the_chequered_flag_are_ignored():
    # Australia 2023: RED FLAG shown after the chequered flag (track closed after the race)
    st = status((450, "4"), (750, "1"), (1950, "5"))
    p = periods(st, laps(), finish_t=1900.0)
    assert p["kind"].tolist() == ["sc"]
    r = risk_laps(st, laps(), finish_t=1900.0)
    assert (r["y"] != "red").all()
    assert r["lap"].max() == 19  # lap 20 starts at 1900 s, at the flag: not a racing lap
