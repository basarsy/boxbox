"""Walk-forward splits (spec §6.4): a model only ever trains on races strictly before the one it is tested on."""

from boxbox.data.store import RaceKey

LAST_2025_RACES = 8
FIRST_2026_TEST_ROUND = 13  # calendar second half; Hungary (R13) is rejected data, so it never appears


class LeakageError(AssertionError):
    pass


def train_races(test: RaceKey, races: list[RaceKey]) -> list[RaceKey]:
    return sorted(r for r in races if r < test)


def held_out_sets(races: list[RaceKey]) -> dict[str, list[RaceKey]]:
    """The two test sets, reported separately by era: last 8 stored 2025 races, 2026 rounds >= 13."""
    s2025 = sorted(r for r in races if r.season == 2025)[-LAST_2025_RACES:]
    s2026 = sorted(r for r in races if r.season == 2026 and r.round >= FIRST_2026_TEST_ROUND)
    return {"2025": s2025, "2026": s2026}


def assert_no_leakage(train: list[RaceKey], test: RaceKey) -> None:
    bad = sorted(r for r in train if r >= test)
    if bad:
        raise LeakageError(f"training races {bad} are not strictly before test race {test}")
