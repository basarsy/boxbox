# Phase 2, step 1: lap-time / degradation model — design

Status: implemented 2026-12-13, gate partly met. Outcome, deviations and findings: [../laptime-model.md](../laptime-model.md). The proposal below is unchanged. Implements spec §6.1 model 1. The other five Phase 2 models each get
their own short design after this one lands.

## Intent

The simulator (Phase 3) asks two things of this model:

1. **Lap time:** "what will this driver's next lap be, as a distribution?"
2. **Degradation:** "how much slower is a lap on a tyre of age *a* than on a fresh one of the same compound?"

Both come from one structured model with separate, inspectable terms (spec §6.1), so the second question is
answered by reading one term, not by differencing two black-box predictions.

## Evidence (all 91 stored races, 2026-12-13)

- 101 396 laps; 84 957 are *usable* (not in/out/lap 1/SC/VSC/red/yellow); 22.8 % of those are in traffic.
- Dry compounds: SOFT 9 276, MEDIUM 22 181, HARD 31 663 clean laps. INTERMEDIATE 2 426, WET 39: wet data is
  too thin to learn alone, so wet compounds share the structure and get a strong prior (weight decay to the
  dry shape) and are reported separately.
- Plain least squares on lap time relative to the driver's race median: fuel ≈ 2.8 s over a full race
  (0.05 s/lap), degradation ≈ 0.02–0.03 s/lap net of fuel, SOFT > MEDIUM > HARD. Traffic laps are 0.7 s slower.
  The signal is real and the sizes are plausible, so a structured model has something to learn.
- `tyre_age` starts at 0 on a fresh set; `track_c` and `rain` come from `weather.parquet` interpolated at
  `lap_start_t`; no nulls in compound, age or track temperature.
- Tyre age and lap number are correlated, but pit timing varies across drivers and races, so fuel and
  degradation are separately identifiable.

## Model

```
lap_time = race_offset[race] + car[team, season] + driver[driver]
         + compound_offset[compound]
         + fuel_coef * fuel_frac                      fuel_frac = 1 - lap / total_laps
         + deg(compound, tyre_age, track_c, track)    monotone in age, 0 at age 0
         + traffic(gap_ahead_s)                       0 beyond ~2 s, learned shape below
sigma    = softplus(s0 + s_compound + s_traffic)      Gaussian NLL; mean and spread, not a point
```

- `deg` = `rate[compound, track, track_c]` (positive, softplus) × `g(age)`, where `g` is a learned increasing
  piecewise-linear curve (cumulative softplus increments over age knots). Monotone by construction, so
  "older tyre is never faster" holds without a penalty term.
- `pace_mode` (Phase 6) is a further additive term; nothing above has to change.
- Era is an input via `car[team, season]` (a season is inside one era) and an `era` shift on `fuel_coef` and
  `deg` rate, so 2026 can differ without a second model.
- **Unseen race / track.** `race_offset` is not predictable for a track never driven. At inference it is
  fitted by gradient descent on the laps already observed in that race (default: usable laps ≤ 10) with
  everything else frozen. This is what the engine can do in a real race, so it is also the evaluation protocol.

## Evaluation (the gate for this step)

- **Splits:** walk-forward, spec §6.4. Test sets: last 8 stored races of 2025 (rounds 17–24) and 2026 rounds
  ≥ 13 (calendar second half; Hungary R13 is rejected data). Development uses one fixed cutoff per test set
  (train strictly before its first race); the final report retrains per test race. A leakage test asserts that
  no training race is a test race or later.
- **Scored laps:** usable laps after the calibration window, per race, then averaged over races.
- **Baselines (must beat both):**
  - B0 *persistence*: the driver's median usable lap in the calibration window, held flat.
  - B1 *persistence + physics*: B0 plus the OLS fuel coefficient (fitted on training races), no degradation.
    Isolates what the learned degradation adds.
- **Metrics:** MAE and RMSE (s); Gaussian NLL; empirical coverage of the 50 % / 90 % intervals;
  per-compound MAE. Degradation checks: curve monotone, SOFT rate ≥ HARD rate on average, fitted fuel
  coefficient within 1.5–4 s per race distance.
- **Done when:** model MAE < B1 MAE on both test sets, and 90 % coverage is within 5 points of nominal.

## Non-goals

- No traffic *causality* (that is the overtaking model); traffic here is only the time penalty.
- No pit-stop or SC lap times (pit loss and SC models own those).
- No hyperparameter search beyond a handful of runs; "never finishing" is the named risk.

## Approaches considered

| | Approach | Verdict |
|---|---|---|
| 1 | One MLP on all features | Gets low error, but degradation can't be read out and monotonicity isn't guaranteed. Rejected. |
| 2 | Structured additive model (above) | Interpretable, simulator-friendly, exports to Rust as a few tables and a tiny forward pass. **Chosen.** |
| 3 | Mixed-effects regression via a stats library | Violates the "own models in PyTorch" constraint. Rejected. |

## Left to the builder

Knot spacing for `g(age)`, embedding regularisation strengths, optimiser settings, calibration window length.
