# Pit-loss model: what was built, what it scores, what it cannot do

Design and intent: [specs/2026-12-16-pitloss-model-design.md](specs/2026-12-16-pitloss-model-design.md).
Plan: [plans/2026-12-16-pitloss-model.md](plans/2026-12-16-pitloss-model.md).
Code: `src/boxbox/models/` (`pitstops.py`, `pitloss.py`, `pitloss_eval.py`, `pitloss_report.py`).
Per-stop results: `docs/results/pitloss-walk.csv` and `docs/results/pitloss-fixed.csv`.

## Reproduce

```bash
uv run pytest tests/models                                  # all model tests
uv run python -m boxbox.models.pitloss_report --dev         # settings grid on the dev fold (~2.5 min)
uv run python -m boxbox.models.pitloss_report --mode walk   # test sets, one fit per test race (~3 min)
uv run python -m boxbox.models.pitloss_report --mode fixed  # test sets, one fit per test set
```

## What a stop costs, and which stops count

`loss = Σ_{in-lap, out-lap} (lap − field median − driver offset)`. The field median uses cars not on an in- or
out-lap. The driver offset is the driver's median gap to the field over racing laps from L−5 to L+6. Status is
the track status when the car enters the pits.

All 91 stored races contain 3 386 flagged in-laps:

| Reason | Stops | |
|---|---|---|
| `ok` | 2 290 | trained on and scored |
| `transition` | 472 | measurable, but the field's pace jumps (finding 2); scored separately, never trained on |
| `no_tyre_change` | 229 | SC runs through the pit lane, drive-throughs (finding 1) |
| `red` | 195 | free tyre changes under a red flag |
| `no_field` | 108 | the whole field pitted on that lap (SC) |
| `lap1` | 82 | first-lap damage stops |
| `no_reference`, `no_out_lap` | 5 + 5 | retirements |

Garage work (more than 120 s over the race's median stop) is dropped from training and scoring: 1-2 stops per fit.

## The model

```
green loss = loc + N(0, s²) + r            r from a 99-atom residual table (pooled over tracks)
SC / VSC   = ratio · (loc + N(0, s²)) + r   own residual table per status
loc        = era + track + track×era        weighted ridge fit to race levels (median green stop per race)
s          = tau (leave-one-race-out error of a race level); sqrt(tau² + sigma_track²) for an unseen track
```

In-race calibration is a normal-normal update of `loc` from the race's green stops whose loss is already known
(in-lap ≤ D − 7, because the offset uses laps up to L+6). It starts at three known green stops (as B1), so a
single slow stop cannot set the level (finding 4). The observed median counts as `n / kappa` samples.
`to_dict()` / `from_dict()` export everything as plain JSON for the Rust simulator, and the round trip is tested.

Settings chosen on the dev fold: `kappa = 4`, `ridge = 1`, no recency decay (finding 6). `ridge_te = 4` is a
fixed default, not tuned.
Fitted on everything before 2025 R17: `ratio_vsc = 0.75`, `ratio_sc = 0.64`, `tau = 1.21 s`,
`sigma_track = 2.04 s`.

## Update 2026-12-16 (v1.2): 2026 VSC data fix and "mixed" stops

The safety-car work found that every 2026 VSC had been stored as green (see
[safetycar-model.md](safetycar-model.md)). Two things followed:

- **2026 VSC stops had counted as green.**
- **The mislabelled VSC laps had triggered the transition rule.** Green stops that met a VSC had been marked
  "transition" by accident. With VSC labelled, 30 such stops would have become normal green stops, with
  distorted losses: mean 47 s against 28 s.

The fix is a new rule. A stop entered under green whose in-lap or out-lap also ran under an SC or VSC is
`reason == "mixed"`. Like a transition stop, it is scored separately and never trained on. 76 stops across all
four seasons are mixed.

Re-run, walk-forward, green, in-race. The tables below this section are the earlier v1.1 results.

| Set | Model MAE / CRPS / cov90 | B1 MAE / CRPS / cov90 |
|---|---|---|
| Test 2025 | **2.389 / 1.972** / 0.843 | 2.425 / 1.978 / 0.811 |
| Test 2026 | 3.211 / **2.612** / 0.837 | **3.190** / 2.663 / 0.812 |
| Dev 2025 R9-16 | **2.553 / 2.183** / 0.879 | 2.648 / 2.264 / 0.854 |
| 2024 R13-24 | **2.629 / 2.196** / 0.894 | 2.701 / 2.262 / 0.841 |

The pattern is the same as before: a tie with B1 on accuracy, and better calibration. One gate result changed:
90 % coverage is now 0.843 and 0.837, **just outside** the 5-point band on both test sets. It is inside on the
dev fold (0.879) and on 2024 (0.894). Nothing was re-tuned on the test sets. Gate 2 is now **not met**,
narrowly.

## Results (2026-12-16)

Walk-forward (one fit per test race), green stops, `kind == ok`. **In-race** = with calibration from the race's
known stops (the gate). **Pre-race** = no information from the race.

There were two runs on the test sets:

- **Run 1, blind.** Settings frozen on the dev fold. Calibration from the first known stop.
- **Run 2, not blind.** After the final review found that one or two known stops could set the level
  (Las Vegas, finding 4), calibration now waits for three known stops. That rule was chosen without the test sets:
  it is neutral on the dev fold (MAE 2.845 → 2.856, cov90 0.858 → 0.864) and on 2024 R13-24 (2.880 → 2.893,
  0.882 → 0.885). Run 2 is the shipped model and `docs/results/*.csv`. Run 1 is kept for honesty.

| Test set | Stops | Method | MAE in-race | CRPS in-race | cov50 | cov90 | MAE pre-race | CRPS pre-race |
|---|---|---|---|---|---|---|---|---|
| 2025 R17-24 | 187 | B0 | 2.873 | 2.352 | 0.620 | 0.930 | 2.873 | 2.352 |
| | | B1 | 2.677 | 2.217 | 0.369 | 0.818 | 2.790 | 2.373 |
| | | model, run 2 | **2.647** | **2.211** | 0.556 | 0.850 | **2.777** | **2.323** |
| | | model, run 1 (blind) | 2.783 | 2.332 | 0.540 | 0.834 | 2.777 | 2.323 |
| 2026 R14-25 | 206 | B0 | 4.260 | 3.302 | 0.340 | 0.879 | 4.260 | 3.302 |
| | | B1 | **3.278** | 2.743 | 0.350 | 0.820 | **3.775** | 3.137 |
| | | model, run 2 | 3.313 | **2.691** | 0.393 | 0.864 | 3.867 | **3.064** |
| | | model, run 1 (blind) | 3.273 | 2.657 | 0.388 | 0.874 | 3.867 | 3.064 |
| 2026 without R18/R22 | 177 | B1 | **3.365** | **2.853** | 0.379 | 0.808 | | |
| | | model, run 2 | 3.513 | 2.863 | 0.379 | 0.847 | | |

**The accuracy differences are not significant.** A paired bootstrap over races (run 2, model minus B1, 90 %
interval) gives:

| Test set | MAE difference | CRPS difference |
|---|---|---|
| 2025 in-race | −0.03 [−0.17, +0.14] | −0.005 [−0.12, +0.14] |
| 2026 in-race | +0.04 [−0.34, +0.33] | −0.05 [−0.36, +0.17] |

All the intervals contain zero. What *is* clear is calibration: the model's 50 % intervals cover 0.39-0.56 and its
90 % intervals 0.85-0.86, where B1 gets 0.35-0.37 and 0.82.

Fixed cutoff (one fit per test set, run 2): 2025 in-race model 2.640 / 2.201 vs B1 2.677 / 2.216; 2026 model
3.370 / 2.739 vs B1 3.277 / 2.742.

**Two non-test folds**, run 2 settings:

| Fold | Model MAE | Model CRPS | Model cov90 | B1 MAE | B1 CRPS | B1 cov90 |
|---|---|---|---|---|---|---|
| Dev, 2025 R9-16 (fixed; settings chosen here) | 2.856 | 2.464 | 0.864 | 2.934 | 2.533 | 0.846 |
| 2024 R13-24 (walk) | **2.893** | **2.437** | 0.885 | 3.141 | 2.680 | 0.830 |

**SC and VSC** (not gated, see finding 5): in-race SC MAE is 13.8-17.2 s (2025) and 21.0-21.4 s (2026) for every
method. VSC has only 4 test stops in 2025 and none in 2026.

**Transition stops** (109 in the 2026 test set, 2 in 2025): 8.6-8.9 s MAE for every method. They are reported,
not modelled.

### Gate from the design doc

| Gate | Status |
|---|---|
| 1. Green MAE and CRPS ≤ B1 on both test sets (walk, in-race) | **Partly met, and a statistical tie either way.** Run 2: 2025 met (2.647 vs 2.677, 2.211 vs 2.217); 2026 CRPS met (2.691 vs 2.743), MAE not (3.313 vs 3.278). Run 1 (blind) failed 2025 and met 2026. Every bootstrap interval contains zero. |
| 2. Green 90 % coverage within 5 points | Met on run 2: 0.850 (2025, at the limit) and 0.864 (2026). Run 1 had 0.834 on 2025. B1: 0.818 / 0.820. |
| 3. `ratio_vsc`, `ratio_sc` < 1 | Met: 0.75 and 0.64. |
| 4. Export round trip | Met (`test_round_trip_through_json`). |

**Summary.**

- On the test sets the model is as accurate as B1 (no significant difference) and better calibrated. Its intervals
  can be trusted, and B1's cannot.
- On the 2024 R13-24 fold it beats B1 clearly (MAE 2.89 vs 3.14).
- The simulator can use it as the green-flag pit-loss distribution.
- **Not yet usable under SC** (finding 5).

## Findings

### 1. A pit flag is not a stop

- **The safety car leads the field through the pit lane.** Canada 2025 laps 66-69 (Norris crashed on the main
  straight), Qatar 2024 laps 35-38 (debris), Austria 2023 lap 2: every car has in/out flags, and OpenF1 bumps
  `stint` each time.
- **The new set is already on the in-lap** in some races (Monaco 2025: `HARD age 0` on the in-lap).
- **Rule used:** the compound differs between L−1 and L+1, or the tyre age does not carry on
  (`age(L+1) < age(L−1) + 2`). Tested in `test_pitstops.py`.

### 2. Grip transitions make the field-relative loss meaningless

When the track dries or gets wet, the field's own pace jumps. Spa 2025 is the example: the field went from
inters to slicks on laps 11-13 and its median lap fell from 125 s to 109 s. OpenF1 labelled both sides MEDIUM, so
a compound check cannot see it.

Stops with wet tyres on either side, or a field green-pace jump over 3 s between consecutive laps in [L−2, L+3],
are `transition`. Within-race spread (robust): 5.6 s for those, 1.6 s for the rest. Reporting them separately
took the dev-fold green MAE from 4.2 to 2.8 s.

### 3. The in-sample race-level sd understated the error 2.3×

A first version used the in-sample residual sd of the race-level fit as the prior sd `tau`. In a true
leave-one-race-out check on the stored races, the errors were 2.28× that sd, and 12.5 % beyond 3 sd. `tau` is
now the ridge leave-one-out residual `r / (1 − h_ii)`, with no new parameter. It is computed over races whose
track has another visit. Dev 90 % coverage went 0.840 → 0.858.

### 4. Where the model loses: early outliers and pit-lane rule changes

On the blind run the model lost to B1 on 2025. Summed absolute error, model minus B1, was +19.6 s over the 8
races, and two races explain it.

**Las Vegas 2025: +20.7 s, the largest.** The first two known stops were 31.7 s and a 71.7 s slow stop (49 s over
the median, so not garage work). With two stops the "median" is their mean, and the level jumped from 23.1 to
30.2 s for stops that cost 19-23 s. B1 waits for three stops and was immune.

- **Fixed:** calibration now starts at three known green stops, and from three on the median ignores one bad stop
  (`test_one_or_two_known_stops_do_not_move_the_level`).
- Credit: the final code review found this. My first write-up blamed Singapore alone.

**Singapore 2025: +14.3 s.** Some tracks change from one season to the next by more than any prior expects: change from one season to the next by more than any prior expects:

| Track | Change |
|---|---|
| Zandvoort 2025 (dev fold) | 23 → 17 s |
| Singapore 2025 (test) | about 28 → 23.5 s |
| 2026 Canada / Shanghai / Baku / Interlagos | +5 to +8 s |

These are most likely pit-lane speed-limit or layout changes. They are not in the data as such.

- **Before the race**, no model can know.
- **In the race**, the model adapts at a rate set by `tau` (1.2 s before 2025 R17) against single-stop noise
  (variance 3.1 s²). At Singapore 2025 it was still at 26.3 s after seven known stops, while B1 had switched to
  the race median.
- **Tried and reverted:** a two-normal race-level prior (EM on the leave-one-out errors), so that a few visits
  could jump. It was a no-op on the dev and 2024 folds, where no jumps exist in the training data. On the test
  sets it was worse: 2025 in-race MAE 2.783 → 2.919 and CRPS 2.332 → 2.460, 2026 CRPS 2.657 → 2.680. The likely
  cause is that the first known stops are noisy (Singapore's first two: 32.1 and 25.9 s), and the wide part
  chases them.
- **Disclosure:** the Singapore and Las Vegas diagnoses and the mixture's test numbers were read off a test set
  after the blind run. Run 1 in the Results table is exactly the model frozen before that run. Run 2 changes one
  rule, which was chosen on the non-test folds.

### 5. Under SC the measure does not work yet

The field-relative loss under SC includes bunching behind the safety car, which the simulator models itself.
The spread is −11 to +50 s (5-95 %), and every method scores an in-race SC MAE of 14-21 s. `ratio_sc = 0.64` is a
usable central value, but the distribution is not.

**What the code does today:** `quantiles(..., "sc")` and `sample(..., "sc")` use `ratio_sc ×` the location plus
the *measured SC residual table*. That table is wide, and it is what `to_dict()` exports.

**Phase 3 should replace this, not copy it into Rust as-is.** Measure SC pit loss differently: positions lost
relative to the queue, or time lost before bunching, from the sim's own SC model.

### 6. Settings are flat

On the dev fold, `kappa` 2-16 and `ridge` 1-5 are all within 0.03 CRPS. Recency decay (half weight per season
back) was worse in every cell.

### 7. Other

- "Barcelona Grand Prix" (2026) is the Catalunya circuit. It is merged with "Spanish Grand Prix" in
  `assign_tracks` (`NAME_ALIASES`; separate fix).
- OpenF1 lane duration correlates only 0.30 with the measured loss, so it is not used.

## Known limits

1. SC pit loss is a ratio, not a distribution (finding 5). VSC rests on 62 stops (286 SC, 1 942 green).
2. Weather-crossover stops are not modelled (`transition`). They belong to the weather model.
3. A changed pit lane is learned only within the race, and slowly (finding 4).
4. The stationary time is not separated out, and slow stops are only part of the pooled residual table (4 % of
   stops are more than 15 s over the median).
5. `pitloss_report.py` is a thin driver over tested functions. It was verified by running it.
