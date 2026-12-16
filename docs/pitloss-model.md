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
(in-lap ≤ D − 7, because the offset uses laps up to L+6). The observed median counts as `n / kappa` samples.
`to_dict()` / `from_dict()` export everything as plain JSON for the Rust simulator, and the round trip is tested.

Settings chosen on the dev fold: `kappa = 4`, `ridge = 1`, `ridge_te = 4`, no recency decay (finding 6).
Fitted on everything before 2025 R17: `ratio_vsc = 0.75`, `ratio_sc = 0.64`, `tau = 1.21 s`,
`sigma_track = 2.04 s`.

## Results (2026-12-16)

Walk-forward (one fit per test race), green stops, `kind == ok`. **In-race** = with calibration from the race's
known stops (the gate). **Pre-race** = no information from the race.

| Test set | Stops | Method | MAE in-race | CRPS in-race | cov50 | cov90 | MAE pre-race | CRPS pre-race |
|---|---|---|---|---|---|---|---|---|
| 2025 R17-24 | 187 | B0 | 2.873 | 2.352 | 0.620 | 0.930 | 2.873 | 2.352 |
| | | B1 | **2.677** | **2.217** | 0.369 | 0.818 | 2.790 | 2.373 |
| | | model | 2.783 | 2.332 | 0.540 | 0.834 | **2.777** | **2.323** |
| 2026 R14-25 | 206 | B0 | 4.260 | 3.302 | 0.340 | 0.879 | 4.260 | 3.302 |
| | | B1 | 3.278 | 2.743 | 0.350 | 0.820 | **3.775** | 3.137 |
| | | model | **3.273** | **2.657** | 0.388 | 0.874 | 3.867 | **3.064** |
| 2026 without R18/R22 | 177 | B1 | **3.365** | 2.853 | 0.379 | 0.808 | | |
| | | model | 3.434 | **2.806** | 0.384 | 0.859 | | |

Fixed cutoff (one fit per test set) agrees within 0.06 s: 2025 in-race model 2.741 / 2.291 vs B1 2.677 / 2.216;
2026 model 3.325 / 2.700 vs B1 3.277 / 2.742.

**Two non-test folds**, settings frozen, for context:

| Fold | Model MAE | Model CRPS | Model cov90 | B1 MAE | B1 CRPS | B1 cov90 |
|---|---|---|---|---|---|---|
| Dev, 2025 R9-16 (fixed; settings chosen here) | 2.845 | 2.455 | 0.858 | 2.934 | 2.533 | 0.846 |
| 2024 R13-24 (walk) | **2.880** | **2.434** | 0.882 | 3.141 | 2.680 | 0.830 |

**SC and VSC** (not gated, see finding 5): SC MAE is 14-28 s for *every* method. VSC has only 4 test stops in 2025
and none in 2026.

**Transition stops** (106 in the 2026 test set, 2 in 2025): about 9 s MAE for every method. They are reported, not modelled.

### Gate from the design doc

| Gate | Status |
|---|---|
| 1. Green MAE and CRPS ≤ B1 on both test sets (walk, in-race) | **Partly met.** 2026: MAE tie (3.273 vs 3.278), CRPS better (2.657 vs 2.743). 2025: **worse** on both (2.783 vs 2.677, 2.332 vs 2.217), almost all from Singapore (finding 4). |
| 2. Green 90 % coverage within 5 points | **Partly met.** 2026 0.874. 2025 **0.834**, 6.6 points short. B1 is worse on both (0.818 / 0.820) and its 50 % intervals cover only 37 %. |
| 3. `ratio_vsc`, `ratio_sc` < 1 | Met: 0.75 and 0.64. |
| 4. Export round trip | Met (`test_round_trip_through_json`). |

**Summary.** The model beats B1 clearly on the dev fold and the extra 2024 fold. It also beats B1 pre-race on
2025, and on 2026 CRPS. It is better calibrated than B1 everywhere. It loses to B1 in-race on 2025, because one
track changed its pit lane and B1's "trust the race's median after 3 stops" rule happens to adapt faster.
Usable for the simulator as a green-flag pit-loss distribution. **Not yet usable under SC** (finding 5).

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

### 4. Pit-lane rule changes are the main error source

Some tracks change from one season to the next by more than any prior expects:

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
- **Disclosure:** the Singapore diagnosis and the mixture's test numbers were read off a test set after the blind
  run. The reported model is exactly the one frozen before that run, and both regenerated CSVs match the blind
  run line for line.

### 5. Under SC the measure does not work yet

The field-relative loss under SC includes bunching behind the safety car, which the simulator models itself.
The spread is −11 to +50 s (5-95 %), and every method scores an SC MAE of 14-28 s. `ratio_sc = 0.64` is a usable
central value, but the distribution is not. Phase 3 should measure SC pit loss differently: positions lost
relative to the queue, or time lost before bunching, from the sim's own SC model. Until then the simulator uses
`ratio_sc ×` the green location, with green-sized noise.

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
