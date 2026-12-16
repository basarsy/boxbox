# Lap-time / degradation model: what was built, what it scores, what it cannot do

Design and intent: [specs/2026-12-13-laptime-model-design.md](specs/2026-12-13-laptime-model-design.md).
Code: `src/boxbox/models/` (`split.py`, `dataset.py`, `baselines.py`, `laptime.py`, `evaluate.py`, `report.py`).
Per-race numbers: `docs/results/laptime-fixed.csv` and `docs/results/laptime-walk.csv`.

## Reproduce

```bash
uv run pytest tests/models                          # 41 tests, about 30 s
uv run python -m boxbox.models.report --mode fixed  # about 3.5 min, one model per test set
uv run python -m boxbox.models.report --mode walk   # about 35 min, one model per test race (spec §6.4)
```

## The protocol

- **Test sets** (spec §6.4): the last 8 stored 2025 races (rounds 17-24) and 2026 rounds 13 and later (12 races;
  Hungary R13 is rejected data). `fixed` trains once per set on everything strictly before its first race;
  `walk` retrains per race. `assert_no_leakage` runs before every training.
- **Calibration window.** A model sees the usable laps up to lap 11 of the test race and is scored on usable laps after
  that, for drivers with at least 3 calibration laps. This is what an engine knows at its first decision point.
  For a track the model has never seen, the race level can only come from these laps.
- **Usable lap** = not an in/out lap, lap 1, SC/VSC, red or yellow lap, and has a time. Traffic laps are usable.
- **B0** persistence: each driver's median calibration lap, held flat.
- **B1** persistence plus a fuel burn-off slope fitted on training races. This is deliberately strong: only
  degradation and noise are left unexplained.

## The model

`lap_time - race_level = car + driver + race_driver + compound + fuel*fuel_frac + deg(compound, age, track_c, track, era) + traffic(gap)`,
with a heteroscedastic Gaussian `sigma`. The degradation term is a learned, increasing piecewise-linear curve per
compound (monotone by construction), times a positive per-track, per-era and track-temperature multiplier.
`race_driver` is a training-only nuisance offset (a driver's form in one race). At inference `calibrate()` replaces
it with a level and shrunk per-driver offsets estimated from the calibration window.
The predictive sd is `sqrt(sigma^2 + LEVEL_SD^2)`: `LEVEL_SD = 0.38 s` is the error in that calibrated race level,
which `sigma` (lap-to-lap noise) cannot see. It was set on the dev fold only (finding 6).

Read-outs: `degradation(compound, ages, track_c, track, era)`, `fuel_coef()`, `compound_offset(compound)`.

## Results (2026-12-16, with the level uncertainty; MAE unchanged from 2026-12-13)

MAE in seconds per lap, lap-weighted over test races. Walk-forward is the spec's protocol (one model per test race,
20 trainings) and the gate is defined on it; the fixed cutoff (one model per test set) is the cheap development proxy.

**Walk-forward** (`laptime-walk.csv`):

| Test set | Laps | B0 | B1 | Model | Model 90 % coverage | Model NLL |
|---|---|---|---|---|---|---|
| 2025, last 8 races | 6 616 | 1.317 | 0.799 | **0.725** | 0.884 (was 0.840) | 2.157 (was 2.437) |
| 2026 R14-R25, all 12 races | 9 243 | 2.927 | 2.313 | **2.033** | 0.739 (was 0.719) | 8.971 (was 10.502) |
| 2026 without the two grip-transition races | 7 871 | 1.334 | 0.807 | **0.796** | 0.856 (was 0.833) | 1.816 (was 1.981) |

50 % coverage: 0.516 (2025) and 0.554 (2026 without transitions), was 0.474 and 0.512.

**Fixed cutoff** (`laptime-fixed.csv`): 2025 0.728 vs B1 0.798 (coverage 0.885, was 0.842); 2026 all 2.051 vs 2.312
(0.738, was 0.718); 2026 without transitions 0.792 vs 0.806 (0.855, was 0.832). The two protocols agree within 0.02 s everywhere.

Per race (walk-forward) the model beats B1 in 6 of 8 (2025) and 9 of 12 (2026). It loses at Baku in both years,
Las Vegas 2026, Sao Paulo 2025 and Spain 2026 (a circuit the model has never seen, see finding 5).

### Gate from the design doc

| Gate | Status |
|---|---|
| Model MAE < B1 on both test sets | Met, walk-forward: 2025 0.725 vs 0.799 (9 % better), 2026 all races 2.033 vs 2.313 (12 % better). On normal 2026 races the win is **narrow**: 0.796 vs 0.807 (1.4 %). |
| 90 % coverage within 5 points of nominal | **Met since 2026-12-16** (finding 6): 0.884 (2025) and 0.856 (2026 without transitions) are 1.6 and 4.4 points short. 0.739 on all of 2026, where the two drying-track races sit outside any dry-weather interval. Was 0.840 / 0.833. |
| Fuel coefficient 1.5-4 s per race distance | Met: 2.89 s (0.051 s per lap at 57 laps). |
| Degradation curves monotone | Met (tested, and by construction). |
| SOFT wears faster than HARD | **Not met, and the data does not support it** (finding 2). |

So Phase 2 step 1 meets every gate but one. It beats the strongest simple baseline clearly on 2025 and narrowly on
normal 2026 races, and its intervals are now within 5 points of nominal. It still does not separate compounds, and
per-(track, compound) terms did not fix that (finding 7).

## Findings

### 1. Two races no calibration window can predict

2026 R18 (Bahrain, delayed start in a 90 % rain risk, laps fall from about 113 s to about 102 s as the track dries)
and 2026 R22 (Sao Paulo, starts on intermediates at about 88 s and dries to about 75 s). Every model and baseline is
9 to 14 s off there, so they drag the 2026 numbers. They are reported, never removed
(`GRIP_TRANSITION_RACES` in `report.py`). Fixing them needs a track-evolution / drying model, which belongs to the
weather model, not here. Training drops laps more than 6 s from the driver's race median, so this v1 is a
dry-weather model; wet and intermediate laps are largely outside what it learns (3 180 intermediate and 45 wet usable laps in all 91 races).

### 2. Compounds look alike once the shape is flexible

Within (race, driver), regressing lap time on age buckets by compound, on 62 training races:

| Age bucket | SOFT | MEDIUM | HARD |
|---|---|---|---|
| 8-14 | 0.27 | 0.35 | 0.31 |
| 14-20 | 0.74 | 0.73 | 0.64 |
| 20-28 | 0.98 | 0.94 | 0.93 |

(seconds lost versus the same compound's age 0-3 laps). The network's curves agree (0.88 / 0.83 / 0.86 s at age 20).
A first linear regression suggested soft wears 1.7 times faster than hard (0.060 vs 0.035 s per lap); that was an
artefact: soft stints are short, so a straight line through them is steeper. Pooled over 25 tracks, where one label
is a different physical tyre at each race, the compound signal is weak. Pace offsets between compounds are also
small: in that regression soft is 0.18 s and hard 0.07 s faster than medium on fresh tyres.

**Consequence:** the simulator cannot yet use this model to decide soft versus hard from first principles.
The per-(track, compound) terms tried next made the dev fold worse (finding 7).

### 3. The calibration level is biased where the model loses

Measured on the model as it was before the race-driver offset and the track-identity fix (the same races still lose
afterwards, but these exact offsets were not re-measured). On the 2025 races it loses, the error is a flat offset from lap 12 onwards, not a drifting slope: Baku -0.9 s,
Las Vegas -0.5 s, Sao Paulo +1.2 s (actual minus predicted), the model being too slow at the first two. The curve
shape is fine; the level taken from laps 2-11 is wrong. Laps 2-4 are 0.5 to 1.0 s slower than laps 8-11 in most races
(start bunching, cold tyres) but dropping them moved dev-fold MAE by only 0.013 s (0.583 to 0.570), so that is not
the main cause. Open: track evolution on street circuits, and a per-track level prior from earlier visits.

### 4. What was tried and did not matter

| Change | Dev-fold effect (2025 R9-R16, trained on earlier races only) |
|---|---|
| L2 5 vs 25, driver shrinkage 3 vs 8 laps | all within 0.011 s MAE (2.177 to 2.188). Chose 25 / 8. |
| Start calibration at lap 3 / 4 / 5 / 6 / 8 | 0.577 / 0.570 / 0.587 / 0.585 / 0.587 without the two wet races; not adopted. |
| Race-driver nuisance offset | neutral on error (2.160 vs 2.177 all, 0.587 vs 0.583 without wet), coverage on dry races up to 0.907. **Kept**: a synthetic test where a slow weekend pushes drivers onto softs showed it removes a compound bias (soft-hard gap recovered -1.1 s instead of -0.3 s). |
| More optimiser steps (1 500 to 6 000) | no change in compound separation; fuel drifts 2.89 to 3.17 (fuel and wear trade off weakly). |

Hyperparameters were chosen on the dev fold. The two test sets were not used to choose any setting, with one
exception that is disclosed: the per-race losses and the bias table in finding 3 were read off the 2025 test races to
form hypotheses; every experiment testing a hypothesis was then run on the dev fold.

### 5. A track-identity bug, found through the worst 2026 race

Spain 2026 was the model's worst race against B1 (2.25 s vs 1.65 s). The store keys a track by Grand Prix name, and
"Spanish Grand Prix" is Barcelona (66 laps, 77 s lap) until 2025 and a different circuit in 2026 (57 laps, 99 s lap), so
the track terms treated them as one. `assign_tracks` in `dataset.py` now splits a name into circuits when the surveyed
lap length differs by more than 300 m (first attempt, rounding to 100 m, wrongly split five tracks whose length wobbles
across a rounding boundary; the clustering splits only Spain, of 26 resulting tracks). Effect on the fixed cutoff:
2026 without transition races 0.806 to 0.792 (a tie with B1 became a narrow win), Spain 2.28 to 2.14. Spain still
loses: a circuit with no history gets only its calibration window, as the design intends.

The second case of the same kind: "Barcelona Grand Prix" (2026 R9) is the Catalunya circuit, the "Spanish Grand
Prix" until 2025 (4 645 m, 66 laps). `assign_tracks` now maps it through `NAME_ALIASES` first, so 2026 R9 joins
the earlier Catalunya visits (26 → 25 tracks). 2026 R9 is a training race, so the effect on the test sets is
indirect and within noise. Re-run 2026-12-16, with the Results tables above left at their 2026-12-16 values:

| | Walk-forward before → after | Fixed cutoff before → after |
|---|---|---|
| 2025 MAE / cov90 | 0.725 / 0.884 → 0.725 / 0.884 | 0.728 / 0.885 → 0.728 / 0.885 |
| 2026 all, MAE | 2.033 → 2.044 | 2.051 → 2.065 |
| 2026 without transitions, MAE / cov90 | 0.796 / 0.856 → 0.802 / 0.856 | 0.792 / 0.855 → 0.802 / 0.854 |

The per-race CSVs in `docs/results/` are from this re-run. The fix is kept for correctness: the pit-loss model
and the simulator need one track id per circuit.

### 6. Interval width: the race level is the missing variance

`sigma` is lap-to-lap noise around a race level, but the level itself comes from laps 2-11 and is wrong by a flat
offset in some races (finding 3). On the dev fold (trained on races before 2025 R9), the mean residual after lap 11
per dry race was +0.17, +0.15, +0.64, -0.30, +0.31, -0.45 s (R9-11, R14-16; R12 and R13 are wet and excluded). The rms,
0.38 s, is `LEVEL_SD_S` and is added to `sigma` in quadrature. Effect, fixed cutoff, before the setting was frozen
in code: dry dev 90 % coverage 0.907 to 0.935, 2025 test 0.842 to 0.884 (NLL 1.52 to 1.25). A scale factor on
`sigma` chosen on the dev fold would not have worked: there coverage was already 0.907, while the test sets were at
0.83-0.84. Test-set walk-forward results with the setting frozen are in the Results table. MAE does not change; only
the interval does.

### 7. Per-(track, compound) terms: tried, not adopted

A pace offset and a log wear multiplier per (track, compound) pair, L2-shrunk to the pooled curve (an unseen pair is
the pooled curve). Dev fold, fixed cutoff, MAE on the six dry races (all eight in brackets):

| Per-pair L2 | none | 5 | 25 | 100 |
|---|---|---|---|---|
| Dry MAE | **0.587** (2.160) | 0.601 (2.187) | 0.594 (2.186) | 0.593 (2.200) |

Worse at every strength, and coverage fell too (0.907 to 0.888-0.895). The dev training set has about 2.5 visits
per track (62 races, 25 tracks), so each pair rests on very few stints and the pair terms most likely fit noise. Removed
from the code. Compound separation stays an open data limit: it may need tyre-allocation data (C1-C5 per race) or
stint-level filtering rather than more parameters.

### 8. 2026 VSC laps had been scored as racing laps (v1.3)

Every 2026 VSC had been stored as green track status ("VSC DEPLOYED" wording; see
[safetycar-model.md](safetycar-model.md)). So 2026 VSC laps were usable laps in training and scoring. After the
fix and `boxbox refresh-status`, 12 fewer 2026 test laps are scored. Re-run 2026-12-16; the Results tables above
keep their earlier values.

| | Walk-forward before → after | Fixed cutoff before → after |
|---|---|---|
| 2025 MAE / cov90 | 0.725 / 0.884 → 0.725 / 0.884 | 0.728 / 0.885 → 0.728 / 0.885 |
| 2026 all, MAE | 2.044 → 2.038 | 2.065 → 2.060 |
| 2026 without transitions, MAE / cov90 | 0.802 / 0.856 → **0.793** / 0.855 | 0.802 / 0.854 → **0.793** / 0.854 |

2026 B1 moves from 0.807 to 0.804, so the narrow win over B1 widens slightly (0.793 vs 0.804). The per-race
CSVs in `docs/results/` are from this re-run.

## Known limits (carried forward)

1. v1 is dry-weather only; drying and wetting tracks are out of scope until the weather model.
2. Intervals use one global race-level uncertainty (0.38 s). Street circuits and new tracks likely need more; a
   per-track or per-calibration-window estimate is the next refinement.
3. Compound separation is absent on pooled data (finding 2) and per-pair terms did not help (finding 7).
4. `report.py` is a thin driver over tested functions and has no test of its own; it was verified by running it.
5. Walk-forward (`--mode walk`) is the spec's protocol; `fixed` is the conservative development proxy.
