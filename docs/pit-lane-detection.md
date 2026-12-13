# Pit lane detection

How the pit entry and exit (`pit_entry_m`, `pit_exit_m` in `layout.json`) are found, and why the
thresholds are what they are. Code: `src/boxbox/features/track_layout.py`, `_pit_points`.

## Method

For every in-lap and out-lap, measure each telemetry sample's distance to the reference lap's polyline
(`_deviation`, distance to the segments, not the vertices). A sample is "off the racing line" if that
deviation is above a threshold.

- **Entry**: where the run of off-line samples that lasts to the end of an in-lap starts. Median over
  all in-laps. In-laps with no sample on the line are ignored (there is no point where the car left it).
- **Exit**: where the run of off-line samples at the start of an out-lap ends. Median over all out-laps.
- A run needs at least 3 samples (`PIT_MIN_RUN`).
- In-laps come from OpenF1's `/pit` records, or, where those are missing (2023 R1-R5), the lap before a
  driver's out-lap (`flag_laps`).

## Thresholds

Each point is found at `PIT_DEVIATION_M = 10 m`. A point that finds nothing is retried at
`PIT_DEVIATION_FALLBACK_M = 3 m`. Points found at 10 m are never changed.

### Evidence

- **Racing-line noise is about 1 m.** Normal laps deviate from the reference lap by 0-1 m at the 95th
  percentile on the circuits examined, and the p99 over 91 races has a median of 1.07 m. (The old comment
  claiming racing lines differ by up to 6 m was far too loose.) 2026 R13 is excluded: its reference lap
  is corrupt, see `data-quality.md`.
- **Some pit lanes hug the racing line.** 10 m was too high for:
  - Montreal: pit lane about 7 m from the line at the start/finish straight.
  - Shanghai: 9-12 m at the end of the in-lap and 8-9 m at the start of the out-lap.
  - Monaco: about 4 m along the start/finish straight. The out-lap starts about 10 m out and falls below
    10 m within 3 samples, so the exit was either missing or near zero.
- Result at 10 m: 9 of 92 races had no usable pit lane (2023 R7, R9; 2024 R5, R8, R9; 2025 R2, R8, R10;
  2026 R7). 2024 R8 had an entry of exactly 0.0 (see below).
- Sweeping the threshold over all 92 races: any value of 6 m or lower finds both points everywhere; 8 m
  still misses 3 races; 10 m misses 9.
- At 3 m, repeat seasons of the same circuit agree to within about 10 m:

  | Circuit | Entry (m) | Exit (m) |
  |---|---|---|
  | Montreal (4 seasons) | 3875-3890 | 296-300 |
  | Shanghai (2) | 5118-5122 | 440-445 |
  | Monaco (3) | 2929-2939 (entry found at 10 m where possible) | 226-227 |

### Why a fallback and not 3 m everywhere

Moving every race to 3 m would shift the exit of the 83 races that already worked later by a median of
about 70 m (entries earlier by about 4 m). A check of cross-season spread per circuit did not show 3 m
to be more accurate there (it did not shrink, but the comparison is biased towards races where 10 m
works), so there was no evidence to justify changing them. The fallback fixes the 9 races and leaves
the other 82 byte-for-byte unchanged (verified by recomputing all 92 stored layouts; 2024 R4 moved by
0.04 m because one all-off-line in-lap is now skipped). If you ever want a single global threshold, 3 m
is the value the data supports, and the cost is re-validating every circuit.

### The entry of 0.0 in 2024 R8

Lap 1 of that race was red-flagged and 15 of 23 in-laps had telemetry with no sample within 10 m of the
racing line. The old code reported `dist[0] = 0` for those laps, which dragged the median to 0. They are
now skipped, the same way out-laps already were.

## Known limits

- The pit points are the medians of many laps and are accurate to tens of metres, not metres. The pit
  lane merges into the racing line gradually, so the exit moves later as the threshold gets tighter.
- 2026 R13 is rejected for defective telemetry; no pit lane is computed for it.
