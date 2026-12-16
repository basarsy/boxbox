# Model progress log

One page for every Phase 2 model (spec §6.1). It records each iteration: what changed from the previous one, why,
and what it did to the numbers. Details live in each model's write-up; this page is the history and the
current state.

**How to add an entry.** One row per iteration, newest last.

- Say what changed, why (the evidence), and the effect on the model's own gate metrics, with the protocol named
  (dev fold, walk-forward, ...).
- Keep failed experiments: "tried, not kept" rows are as important as wins.
- Never report test-set numbers for a choice that was made on the test set without saying so.

**Protocol for all models.**

- Test sets: 2025 R17-24 and 2026 R14-25 (2026 R13 is rejected data).
- Walk-forward: one fit per test race, trained strictly before it.
- Dev fold for every choice: 2025 R9-16, trained on earlier races only.
- B0 / B1 are each model's simple baselines; the model must beat B1.

## Overview

| # | Model (spec §6.1) | Status | Current version | Gate | Write-up |
|---|---|---|---|---|---|
| 1 | Lap time / tyre degradation | Merged (#7-#9) | v1.2 | 4 of 5 met. Not met: SOFT wears faster than HARD. The 2026 win over B1 is narrow. | [laptime-model.md](laptime-model.md) |
| 2 | Pit loss | In review | v1.1 | 3 of 4 met. Gate 1 (green accuracy ≤ B1) is a statistical tie. SC not usable yet. | [pitloss-model.md](pitloss-model.md) |
| 3 | Overtaking | Not started | | | |
| 4 | Safety car / VSC | Not started | | | |
| 5 | Rival pit policy | Not started | | | |
| 6 | Weather (forecast noise) | Not started | | | |

---

## 1. Lap time / tyre degradation

**What it predicts:** a driver's next lap time as a distribution (mean and sd), and how much a tyre of age *a*
costs against a fresh one of the same compound. Code: `src/boxbox/models/laptime.py`.

**Gate:**

- MAE < B1 on both test sets
- 90 % coverage within 5 points
- fuel 1.5-4 s per race
- monotone degradation
- SOFT wears faster than HARD

**Baselines:**

- B0: the driver's median calibration lap.
- B1: B0 plus a fitted fuel slope.

### Iterations

| Version | Date / PR | What changed from the last version | Why | Effect (walk-forward unless noted) |
|---|---|---|---|---|
| v1 | 2026-12-13, #7 | First model: car + driver + race-driver offset + compound + fuel + monotone per-compound degradation × track/era/temperature + traffic. Heteroscedastic sigma. Calibrated per race from laps 2-11. | Spec §6.1: separate, inspectable terms that give a distribution. | 2025: 0.725 vs B1 0.799 s MAE. 2026 normal races: 0.796 vs 0.807. 90 % coverage only 0.840 / 0.833. Compounds not separated. |
| (in v1) | 2026-12-13 | Split "Spanish Grand Prix" into two circuits by lap length (`assign_tracks`). | Spain 2026 (Madrid) was the worst race: the store keys tracks by Grand Prix name. | Fixed cutoff, 2026 normal races: 0.806 → 0.792. |
| (in v1) | 2026-12-13 | Kept the race-driver nuisance offset. | Neutral on dev error; a synthetic test showed it removes a strategy-driven compound bias. | Dev MAE without the wet races: 0.583 vs 0.587, neutral. |
| tried, not kept | 2026-12-13 | L2 strength, driver shrinkage, calibration start lap 3-8, more optimiser steps. | Dev-fold search. | All within 0.01-0.02 s; defaults kept. |
| v1.1 | 2026-12-16, #8 (reached `main` via #9) | Added `LEVEL_SD_S = 0.38 s` in quadrature to sigma. | Sigma held only lap-to-lap noise, not the error of the calibrated race level. 0.38 s = rms per-race bias on dry dev races. | 90 % coverage 0.840 → **0.884** (2025) and 0.833 → **0.856** (2026 normal). NLL 2.437 → 2.157 and 1.981 → 1.816. MAE unchanged. Coverage gate now met. |
| tried, not kept | 2026-12-16 | Per-(track, compound) pace and wear terms, shrunk to the pooled curve. | Hoped to separate compounds per track. | Dev dry MAE 0.587 → 0.593-0.601 at every shrinkage: about 2.5 visits per track is too few. Removed. |
| v1.2 | 2026-12-16, this PR | "Barcelona Grand Prix" (2026) joins the Catalunya track (`NAME_ALIASES`); 26 → 25 tracks. | It is the same circuit as the old "Spanish Grand Prix". Pit loss and the simulator need one id per circuit. | Within noise: 2026 normal races 0.796 → 0.802 MAE, coverage 0.856 unchanged. 2025 unchanged. |

**Open:**

- Compound separation is not in the pooled data. It probably needs tyre-allocation data (C1-C5 per race).
- The 2026 win over B1 is narrow.
- Intervals use one global level sd.

---

## 2. Pit loss

**What it predicts:** the distribution of time a pit stop costs against staying out, per track, era and track
status (green / VSC / SC). It updates from the stops already made in the race. Code:
`src/boxbox/models/pitstops.py`, `pitloss.py`, `pitloss_eval.py`.

**Gate:**

- Green MAE and CRPS ≤ B1 on both test sets (in-race)
- Green 90 % coverage within 5 points
- SC / VSC ratios < 1
- Export round trip

**Baselines:**

- B0: the median stop for that status.
- B1: the track's median stop, switching to the race's own median after 3 known stops.

### Iterations

| Version | Date / PR | What changed from the last version | Why | Effect |
|---|---|---|---|---|
| v0 (data) | 2026-12-16 | Stop = in-lap followed by a tyre change (compound differs, or tyre age does not carry on, L−1 vs L+1). Loss = time lost against the field, net of the driver's pace. | The SC leads the field through the pit lane (Canada 2025, Qatar 2024, Austria 2023) and OpenF1 bumps `stint` each time. Some races label the new set on the in-lap (Monaco 2025). | 3 386 flagged in-laps → 2 762 measurable stops. |
| v1 draft | 2026-12-16 | Empirical Bayes: ridge race levels (era + track + track×era), pooled residual quantile tables, SC/VSC ratios, in-race normal-normal calibration. | Smallest model that matches the evidence, and it exports to Rust trivially. | Dev green MAE 4.16 vs B1 4.40, but coverage only 0.79. Error dominated by three dev races. |
| v1 draft | 2026-12-16 | `transition` stops (wet tyres, or field pace jumping > 3 s): scored separately, never trained on. | Spa 2025 inters-to-slicks crossover (labelled MEDIUM on both sides): the field's own pace moved 16 s. Within-race spread 5.6 s vs 1.6 s for normal stops. | Dev green MAE 4.16 → 2.84 (B1 2.93), coverage 0.84. |
| v1 draft | 2026-12-16 | Prior sd `tau` = ridge leave-one-race-out error instead of the in-sample sd. | Real leave-one-out errors were 2.3× the in-sample sd. | Dev coverage 0.840 → 0.858. |
| v1 draft | 2026-12-16 | Dev grid: `kappa` 2-32, `ridge` 1-5, recency decay. | Choose settings without the test sets. | Flat within 0.03 CRPS. Chose `kappa = 4`, `ridge = 1`, no decay. Fixed bug: fit crashed with no SC/VSC stops. |
| **v1, run 1 (blind)** | 2026-12-16 | Settings frozen, first look at the test sets. | | 2025 in-race: 2.783 / 2.332 (MAE / CRPS) vs B1 2.677 / 2.217, coverage 0.834. 2026: 3.273 / 2.657 vs 3.278 / 2.743, coverage 0.874. |
| tried, not kept | 2026-12-16 | Two-normal race-level prior (EM), so that a track's level can jump. | Pit-lane rule changes (Zandvoort 2025 −6 s). | No-op on the non-test folds. Worse on the test sets (2025 MAE 2.783 → 2.919). Reverted; disclosed. |
| **v1.1** | 2026-12-16, this PR | In-race calibration starts at 3 known green stops (as B1). | Found in review: Las Vegas 2025's first two known stops (31.7 s and a 71.7 s slow stop) moved the level by 7 s. Rule chosen on the non-test folds, where it is neutral. | Run 2 (not blind): 2025 in-race 2.647 / 2.211 vs B1 2.677 / 2.217, coverage 0.850. 2026: 3.313 / 2.691 vs 3.278 / 2.743, coverage 0.864. A race-block bootstrap shows accuracy is a statistical tie with B1. The model's intervals are better calibrated (B1 cov50 0.37). |

**Open:**

- The SC loss measure includes safety-car bunching (every method is 14-21 s off). It needs a different
  definition in Phase 3.
- Pit-lane rule changes are learned only within the race.
- Weather-crossover stops are not modelled.

---

## 3-6. Not started

Each gets its own short design in `docs/specs/` first, then a section here. Order is to be decided after pit loss
lands. The simulator needs SC/VSC (model 4) and rival pit policy (model 5) most.
