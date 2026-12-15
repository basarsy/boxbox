import pytest

from boxbox.data.store import RaceKey
from boxbox.models.split import (
    LeakageError,
    assert_no_leakage,
    held_out_sets,
    train_races,
)


def _season(year, rounds):
    return [RaceKey(year, r) for r in rounds]


def test_train_races_are_strictly_before_the_test_race():
    races = _season(2025, range(1, 25))
    train = train_races(RaceKey(2025, 17), races)
    assert train == _season(2025, range(1, 17))


def test_train_races_cross_seasons_and_skip_missing_rounds():
    races = _season(2025, [1, 2, 4]) + _season(2026, [1, 3])
    assert train_races(RaceKey(2026, 3), races) == _season(2025, [1, 2, 4]) + [RaceKey(2026, 1)]


def test_test_sets_are_last_eight_of_2025_and_2026_second_half():
    races = _season(2025, range(1, 25)) + _season(2026, [1, 2, 3, 12, 14, 15, 25])
    sets = held_out_sets(races)
    assert sets["2025"] == _season(2025, range(17, 25))
    assert sets["2026"] == _season(2026, [14, 15, 25])  # round 13 or later; 12 is first half


def test_test_sets_use_last_eight_stored_races_when_a_round_is_missing():
    races = _season(2025, [r for r in range(1, 25) if r != 20])
    assert held_out_sets(races)["2025"] == _season(2025, [16, 17, 18, 19, 21, 22, 23, 24])


def test_leakage_guard_rejects_the_test_race_itself():
    with pytest.raises(LeakageError):
        assert_no_leakage(train=[RaceKey(2025, 3), RaceKey(2025, 5)], test=RaceKey(2025, 5))


def test_leakage_guard_rejects_later_races():
    with pytest.raises(LeakageError):
        assert_no_leakage(train=[RaceKey(2025, 6)], test=RaceKey(2025, 5))


def test_leakage_guard_accepts_earlier_races():
    assert_no_leakage(train=[RaceKey(2024, 24), RaceKey(2025, 4)], test=RaceKey(2025, 5))
