import numpy as np
import pandas as pd

from boxbox.data.store import RaceKey
from boxbox.models.dataset import assign_tracks, build_race_rows


def _laps(**over):
    base = {
        "driver": ["AAA"] * 5,
        "lap": [1, 2, 3, 4, 5],
        "lap_time_s": [95.0, 90.0, 90.5, 120.0, 91.0],
        "compound": ["SOFT"] * 5,
        "tyre_age": [0, 1, 2, 3, 4],
        "lap_start_t": [0.0, 100.0, 190.0, 280.0, 400.0],
        "gap_ahead_s": [np.inf, np.inf, 0.4, 3.0, np.inf],
        "is_in_lap": [False, False, False, True, False],
        "is_out_lap": [False] * 5,
        "is_lap1": [True, False, False, False, False],
        "is_sc_vsc": [False] * 5,
        "is_red": [False] * 5,
        "is_yellow": [False] * 5,
        "era": ["2022_2025"] * 5,
    }
    base.update(over)
    return pd.DataFrame(base)


WEATHER = pd.DataFrame({"t": [0.0, 400.0], "track_c": [30.0, 40.0], "rain": [0, 0]})
META = {"total_laps": 50, "name": "Test GP", "drivers": [{"code": "AAA", "team": "Red"}]}
KEY = RaceKey(2025, 3)


def test_usable_excludes_lap1_in_laps_and_special_conditions():
    rows = build_race_rows(KEY, _laps(), META, WEATHER)
    assert rows.set_index("lap")["usable"].to_dict() == {1: False, 2: True, 3: True, 4: False, 5: True}


def test_traffic_laps_stay_usable_but_are_flagged_by_gap():
    rows = build_race_rows(KEY, _laps(), META, WEATHER).set_index("lap")
    assert rows.loc[3, "usable"] and rows.loc[3, "gap_ahead_s"] == 0.4


def test_leader_gap_is_capped_so_it_is_finite():
    rows = build_race_rows(KEY, _laps(), META, WEATHER)
    assert np.isfinite(rows["gap_ahead_s"]).all()
    assert rows["gap_ahead_s"].max() <= 10.0


def test_fuel_fraction_is_one_at_start_and_falls_to_zero_at_flag():
    rows = build_race_rows(KEY, _laps(lap=[1, 2, 3, 49, 50]), META, WEATHER).set_index("lap")
    assert rows.loc[1, "fuel_frac"] == 1 - 1 / 50
    assert rows.loc[50, "fuel_frac"] == 0.0


def test_track_temperature_is_interpolated_at_lap_start():
    rows = build_race_rows(KEY, _laps(), META, WEATHER).set_index("lap")
    assert rows.loc[2, "track_c"] == 32.5
    assert rows.loc[5, "track_c"] == 40.0


def test_rows_carry_race_team_and_season_identity():
    rows = build_race_rows(KEY, _laps(), META, WEATHER)
    assert set(rows["race"]) == {"2025-03"}
    assert set(rows["team"]) == {"Red"}
    assert set(rows["car"]) == {"2025-Red"}
    assert set(rows["track"]) == {"Test GP"}


def test_laps_without_a_time_are_not_usable():
    rows = build_race_rows(KEY, _laps(lap_time_s=[95.0, np.nan, 90.5, 120.0, 91.0]), META, WEATHER)
    assert not rows.set_index("lap").loc[2, "usable"]


def test_same_name_with_a_very_different_lap_length_is_a_different_track():
    ids = assign_tracks([("Spanish GP", 4600.0), ("Spanish GP", 4620.0), ("Spanish GP", 5300.0)])
    assert ids[0] == ids[1] == "Spanish GP"
    assert ids[2] != ids[0]


def test_survey_wobble_across_a_rounding_boundary_stays_one_track():
    assert assign_tracks([("Bahrain GP", 5449.0), ("Bahrain GP", 5451.0), ("Bahrain GP", 5530.0)]) == ["Bahrain GP"] * 3


def test_a_returning_circuit_matches_its_earlier_cluster_not_the_newest_one():
    ids = assign_tracks([("Spanish GP", 4600.0), ("Spanish GP", 5300.0), ("Spanish GP", 4610.0)])
    assert ids[2] == ids[0] != ids[1]


def test_unknown_lap_length_falls_back_to_the_name():
    assert assign_tracks([("Monza GP", float("nan")), ("Monza GP", None)]) == ["Monza GP", "Monza GP"]


def test_build_race_rows_uses_the_track_it_is_given():
    rows = build_race_rows(KEY, _laps(), META, WEATHER, track="Test GP #2")
    assert set(rows["track"]) == {"Test GP #2"}


def test_a_renamed_grand_prix_on_the_same_circuit_is_the_same_track():
    # 2026: Catalunya is the "Barcelona Grand Prix"; "Spanish Grand Prix" moved to Madrid
    ids = assign_tracks([("Spanish Grand Prix", 4634.0), ("Barcelona Grand Prix", 4645.0), ("Spanish Grand Prix", 5320.0)])
    assert ids[0] == ids[1] == "Spanish Grand Prix"
    assert ids[2] == "Spanish Grand Prix #2"


def test_an_aliased_name_on_a_different_circuit_is_still_split():
    ids = assign_tracks([("Spanish Grand Prix", 4634.0), ("Barcelona Grand Prix", 5320.0)])
    assert ids[1] != ids[0]
