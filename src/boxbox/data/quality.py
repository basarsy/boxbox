"""Reject races whose telemetry is defective at the source.

OpenF1's location feed sometimes stops updating while the cars keep racing. Every
driver then repeats the same x/y for seconds at a time, ``dist_m`` (integrated from the
speed channel, which degrades alongside it) swings by hundreds of metres per lap, and
everything derived from the reference lap is wrong: layout, mini-map, corners, pit lane
and car positions. 2026 round 13 (Hungarian GP) is the known case. See
``docs/data-quality.md`` for the evidence and how the threshold was chosen.

The signal is the share of fast samples whose x/y did not change from the previous
sample of the same lap. Slow samples are ignored because cars parked under a red flag
legitimately do not move. Over the 92 races ingested in December 2026 the share was
71 % for 2026 R13 and at most 1.4 % for every other race.
"""

import pandas as pd

FAST_KMH = 100.0
MAX_FAST_STUCK_SHARE = 0.10


class DefectiveTelemetry(ValueError):
    """The race's telemetry is too broken to build a replay from."""


def fast_stuck_share(tel: pd.DataFrame) -> float:
    """Share of samples above ``FAST_KMH`` whose x/y equal the previous sample of the same lap."""
    tel = tel.sort_values(["driver", "lap", "t"])
    g = tel.groupby(["driver", "lap"])
    stuck = (g["x"].diff() == 0) & (g["y"].diff() == 0)
    fast = tel["speed"] > FAST_KMH
    n_fast = int(fast.sum())
    return float((stuck & fast).sum() / n_fast) if n_fast else 0.0


def check_telemetry(tel: pd.DataFrame, max_share: float = MAX_FAST_STUCK_SHARE) -> None:
    """Raise ``DefectiveTelemetry`` if too many fast samples have a frozen position."""
    share = fast_stuck_share(tel)
    if share > max_share:
        raise DefectiveTelemetry(
            f"OpenF1's location feed for this race is defective: {share:.0%} of samples above "
            f"{FAST_KMH:.0f} km/h have an unchanged position (limit {max_share:.0%}); "
            "see docs/data-quality.md"
        )
