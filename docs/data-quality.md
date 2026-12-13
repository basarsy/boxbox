# Data quality: rejecting races with defective telemetry

OpenF1 is a free community feed and some races are broken at the source. `boxbox` refuses such races
instead of showing a replay that looks plausible but is wrong.

## The gate

`src/boxbox/data/quality.py`:

```text
fast_stuck_share(tel) = share of telemetry samples with speed > 100 km/h
                        whose x AND y equal the previous sample of the same (driver, lap)
check_telemetry(tel)  = raise DefectiveTelemetry if that share > 10 %
```

It runs in two places:

| Where | Effect |
|---|---|
| `ingest_race` (after the telemetry is merged, before anything is stored) | The race is skipped with a `SKIP season/round: DefectiveTelemetry: ...` warning. No `meta.json` is written, so the race is never listed and a later `ingest` retries it (and is rejected again while the data is bad). |
| `build_race` (first thing, before frames are deleted) | Raises `DefectiveTelemetry`. `boxbox build --all` prints `SKIP`, carries on with the other races and exits 1. This catches races that were ingested before the gate existed. |

Why these choices:

- **Fast samples only.** A red flag parks the cars, so unchanged x/y at 0 km/h is real. Counting every
  stuck sample would reject red-flag races (see the table below).
- **Within a lap.** The first sample of a lap has no predecessor, so it is never "stuck".
- **10 %.** Measured over all 92 races ingested in December 2026, the share is 71.1 % for the one
  defective race and at most 1.4 % for every other. 10 % sits far from both. The gap is the reason the
  threshold is not tuned further. If a future race lands between 2 % and 70 %, look at it by hand
  before moving the constant.

## Known defective races

| Race | Share | Status | Since |
|---|---|---|---|
| 2026 R13, Hungarian GP (OpenF1 race session 11342, 2026-07-26) | 71 % | Rejected, not in the store | 2026-12-13 |

Re-check one after OpenF1 says it fixed the data: the cached responses must go first, because
`OpenF1Client` serves them forever. Cache files are named by the SHA-1 of the request URL, so find the
race's files by content (step 3 under "How it was found": every file whose rows have the race's
`session_key`), delete them, then run `uv run boxbox ingest --season 2026 --round 13`. `--force` alone
re-reads the same cached, broken responses.

## Incident: 2026 R13 (Hungarian GP)

### Symptoms in the viewer

Reported with screenshots of laps 47-59:

- a mini-map that does not look like the Hungaroring, with straight shortcuts between points;
- a pit lane arc covering roughly a quarter of the circle (pit exit at 1090 m of a 4093 m lap);
- gaps that disagree with the order (lap 52: HAM listed 4th at +13.6 s, ahead of VER at +17.9 s);
- cars bunching on one side of the circle, doubled corner labels (T6, T12).

### What the data shows

Raw OpenF1 `location` responses for NOR (driver 1), fetched in 900 s chunks by `ingest._window`:

| Chunk (UTC, 2026-07-26) | Samples | Median spacing | Share unchanged | Distinct x/y |
|---|---|---|---|---|
| 13:03-13:18 | 3434 | 0.24 s | 0 % | 3350 |
| 13:18-13:33 | 3422 | 0.24 s | 57 % | 1331 |
| 13:33-13:48 | 3419 | 0.24 s | 92 % | 26 |
| 13:48-14:03 | 3286 | 0.26 s | 92 % | 27 |
| 14:03-14:18 | 3419 | 0.24 s | 92 % | 26 |
| 14:18-14:33 | 3414 | 0.24 s | 92 % | 27 |
| 14:33-14:46 | 2934 | 0.24 s | 93 % | 28 |

- Every driver shows the same pattern at the same moment, so the feed died for the whole field about
  22 minutes into the race. The rows keep arriving every 0.24 s but carry stale positions.
- The `car_data` speed channel degrades earlier, from about lap 10: 81 % of samples repeat the previous
  speed (19 % on lap 3). A healthy race sits around 25 %.
- `dist_m` is the trapezoidal integral of speed over the lap (`transform._lap_rows`), so it is wrong
  too. NOR's distance for one lap: 4329 m (lap 3), 4610 (lap 10), 3763 (lap 21), 2575 (lap 22),
  4164 (lap 25). The real lap is about 4380 m. Standard deviation of lap distance for laps 30+: 404 m
  (17 m in a healthy race such as 2023 R3).
- The reference lap is the fastest clean lap (LEC lap 58), which falls in the dead stretch. Its
  centreline has a 347 m jump and mostly repeated points, so the layout length came out as 4093 m, and
  corners, mini-sectors, DRS zones and the pit lane are derived from it. This is where the huge pit arc
  came from: it was a symptom, not a separate bug.
- The circle positions use `dist_m`, so they drift as well. That is why the order and the gaps
  disagree.

### Not a wider problem

Ten races have at least one 5-minute window where more than half of all samples keep their position:

| Race | Dead window total | Why |
|---|---|---|
| 2026 R13 | 80 of 104 min | **Defective feed** |
| 2023 R3, 2023 R14, 2026 R21, 2024 R4, 2026 R15, 2026 R14, 2024 R21, 2023 R20, 2023 R21 | 20-60 min | Cars stationary (red flags and similar). Fast-and-stuck share is at most 0.3 %. |

2023 R3 for example has normal speed and a lap-distance deviation of 17 m up to its last laps.

### How it was found (to repeat on another suspect race)

1. Look at the per-race scorecard: share of consecutive samples with identical x/y, share of jumps over
   150 m, coefficient of variation of the lap distance. 2026 R13 was the outlier on all three
   (71 %, 3.7 %, 8.3 %, against medians of 0.2 %, 0 %, 0.5 %).
2. Split the stuck share by driver and by 10-minute bin of race time. A defective feed is uniform across
   drivers and switches on at one moment. A red flag is not.
3. Look at the raw cached OpenF1 chunks (`data/openf1_cache`, JSON, named by the SHA-1 of the URL). Find
   the race's `session_key` with `find_session(OpenF1Client(), RaceKey(s, r), "Race")`, then read every
   cache file whose first row has that `session_key` and `x`/`z` keys. Check spacing, share of
   unchanged positions and number of distinct x/y per chunk. This tells a source defect from an ingest
   bug (paging, chunk limits).
4. Check the speed channel the same way, because `dist_m` depends on it.

### Options that were considered

| Option | Verdict |
|---|---|
| Hide only this race | Works today, but the next defective race would need another manual edit. |
| **Quality gate that rejects such races** | **Chosen.** Catches the same fault in future races and in re-ingests. |
| Borrow the layout from the same circuit in another season | Does not help. The speed channel and `dist_m` are broken, so the circle positions are wrong regardless of the layout. |
| Degrade the replay (timing only, no mini-map) | A lot of work for one race whose lap distances are already unreliable. |

## Not covered

The gate looks at frozen positions of fast cars. It does not detect other source problems: missing
drivers (handled by `warn_missing_telemetry`), wrong timestamps, or a degraded speed channel while the
location feed is fine. The speed channel's own repeat rate is high even in healthy races (median 23 %),
so it is not usable as a gate without a better baseline.
