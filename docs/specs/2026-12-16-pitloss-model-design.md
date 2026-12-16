# Phase 2, step 2: pit-loss model — design

Status: implemented 2026-12-16, gate partly met. Outcome, deviations (transition stops, leave-one-out prior sd)
and findings: [../pitloss-model.md](../pitloss-model.md). The proposal below is unchanged. Implements spec §6.1 model 2: "Per-track distribution of total time lost for a stop
(pit lane + stationary), and separately under SC/VSC."

## Intent

The simulator (Phase 3) adds a pit stop's cost to the pitting car's race time. The engine then asks "if I pit
now, where do I rejoin, and how sure is that?". So the model must answer: **for this track, era and track
status, what is the distribution of time a stop costs compared with staying out?** It must give a distribution,
not only a number, because an undercut that works on the median stop can fail on a slow one.

**Not in scope:** the stationary-time split, unsafe releases, drive-through/stop-go penalties, pit lane closure
rules (the simulator enforces those), and choosing when to pit (rival pit policy, model 5).

## Evidence (all 91 stored races, measured 2026-12-16)

**Definition of loss.** For a stop with in-lap *L* and out-lap *L+1*:
`loss = Σ_{l∈{L, L+1}} (t_l − field_l − offset)`, where `field_l` is the median lap time on lap *l* of cars not on
an in- or out-lap, and `offset` is the driver's median `(t − field)` over the driver's racing laps (not lap 1, in/out,
SC/VSC or red) within laps *L−5 … L+6*. This is the time lost against the field, and it does not need the
pit-lane timestamps. OpenF1's lane duration correlates only 0.30 with it: its stamps lag by up to tens of seconds
(`transform.py`, `PIT_LAG_MAX_S`).

**What is a stop.** A pit flag alone is not one. Three traps were found:

- **SC through the pit lane.** At Canada 2025 laps 66-69, Qatar 2024 laps 35-38 and Austria 2023 lap 2, the
  whole field has in- and out-lap flags because the safety car led it through the pit lane (debris on the main
  straight). OpenF1 also increments `stint` on each pass, so the stint number cannot be used.
- **Stint label on the in-lap.** In some races (e.g. Monaco 2025) the new set is already on the in-lap
  (`HARD age 0` on the in-lap). The check must compare lap *L−1* with lap *L+1*.
- **Rule used:** a stop is real if the compound differs between *L−1* and *L+1*, or the tyre age does not
  simply carry on (`age(L+1) < age(L−1) + 2`). Of 3 386 flagged in-laps, 2 923 are real non-red stops and
  2 797 are measurable. The rest are: 195 red-flag stops (free tyre changes, excluded), about 330 pass-throughs
  and drive-throughs, and stops with no non-pitting field on the lap (the whole field pitted under SC).

**Status at pit entry** (from `track_status` at the in-lap's end time), measurable stops:

| Status | Stops | Median | 5 % | 25 % | 75 % | 95 % |
|---|---|---|---|---|---|---|
| Green (incl. yellow) | 2 366 | 22.9 | 17.5 | 20.9 | 26.0 | 36.5 |
| VSC | 72 | 18.8 | 10.7 | 14.9 | 23.8 | 33.9 |
| SC | 359 | 17.6 | −11.1 | 9.2 | 28.5 | 50.3 |

- **Green:** per-track medians run from 19.4 s (Spa) to 28.0 s (Imola). Most tracks have an IQR of 2-3 s.
  4.4 % of stops are more than 15 s over the median (slow stops, repairs, penalties served). Up to 2 500 s:
  garage repairs and laps that span a stoppage.
- **SC** is wide because the field-relative measure includes bunching behind the safety car, which the
  simulator models itself. **VSC** is cleaner: about 0.82 × green.
- **Era:** some tracks moved a lot in 2026 (Canada 20.7 to 28.2, Shanghai 23.3 to 31.6, Baku 21.7 to 26.8,
  Interlagos 22.0 to 27.5); others did not (Abu Dhabi, Austin, Suzuka, Qatar within 0.5 s).
- **Visit to visit:** the race median at a track deviates from the track's mean over visits by sd 2.4 s, about
  the within-race sd (1.6 s robust, 2.4 s plain). Predicting a race's median from the other visits errs by
  1.9 s (MAE); the median of the race's first three stops errs by 1.5 s. **In-race calibration pays.**
- **Track identity:** "Barcelona Grand Prix" (2026) is the Catalunya circuit (4 645 m, 66 laps), the old
  "Spanish Grand Prix". It is fixed in `assign_tracks` (`NAME_ALIASES`, separate PR) and used here.

## Approaches

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | **Empirical Bayes.** A robust per-track location with an era shift, shrunk to the global level. A pooled, non-parametric residual distribution (quantile table). SC/VSC as a pooled ratio of the green location, each with its own residual table. In-race calibration of the location from the stops already made. | Small, fast, exactly exportable to Rust (a few numbers per track and three quantile tables). Heavy tails come from the data, with no parametric guess. |
| B | Parametric hierarchical model (Student-t, track/era/race random effects, fitted with torch like the lap-time model). | One likelihood for everything, but the tail shape is a modelling guess, and it adds machinery for a 2-parameter-per-track problem. |
| C | Physics: pit-lane length / speed limit plus stationary time plus in/out-lap deltas from telemetry. | Explanatory, but the speed limits are not in the data, pit-entry geometry is noisy (`pit-lane-detection.md`), and stationary time is not stored. |

A is the smallest model that matches the evidence, and it exports trivially. B or C can come later if the gate
fails.

## Model (approach A)

**Data:** `pit_stops(races) -> DataFrame`, one row per real stop with `race, season, round, track, era, driver,
lap, status (green|vsc|sc), loss_s, lane_s` plus the exclusion reason for flagged in-laps that are not used.
Stops on lap 1 are excluded (damage; no usable field reference on lap 1).

**Green location:** each training race gives a robust race level `m_r` (median of its green stops). Then
`m_r = μ + track_t + era_e + ε_r`, fitted by weighted least squares. `track_t` has a ridge penalty, so a track
with few visits shrinks to `μ + era_e`; `era_e` is unpenalised. The between-race sd `τ` is the sd of `ε_r`. An
unseen track gets `μ + era_e`, with location uncertainty from the between-track sd.

**Track × era term:** `m_r` also gets a ridge-shrunk `track_era_{t,e}` term. It is zero until a track has been
visited in an era, so it does nothing for the 2026 test races (each track once a season), but it will matter
in 2027. Until then the 2026 per-track moves (Canada +7.5 s) are left to in-race calibration, and the pre-race
numbers show the cost.

**In-race calibration:** given the green stops already *known* in this race, the location
posterior is the normal-normal update of the prior `(loc0, s0²)` with the observed median. The observations
count as `n / κ` effective samples, where `κ` absorbs the heavy tails. `κ` is chosen on the dev fold.
A stop's loss is *known* only once its measuring window has closed: the driver offset uses laps up to *L+6*. So
at decision lap *D* the usable stops are those with in-lap `L ≤ D − 7`. Using every earlier stop would leak
information that a live engine does not have.

**Residuals:** green residual = `loss − m_r` over training stops. Stored as a 99-point quantile table (pooled
over tracks). Stops with residual > 120 s (garage work) are dropped and counted.

**SC / VSC:** `loc_status = ratio_status × loc_green`, with `ratio_status` the median over training stops of
`loss / m_r(green)` (that race's green level, or the track prior where the race has fewer than 3 green stops).
Each status has its own residual table. 

**Predictive distribution:** `loss = loc + N(0, s_post²) + r`, with `r` drawn from the status's residual table.
`quantiles(q)` computes the exact mixture CDF and inverts it by bisection. `sample(rng, n)` is the simulator
path.

**Export:** `to_dict()` / `from_dict()` to JSON-serialisable plain data: the per-track and era terms, `μ`, `τ`,
the ratios, the residual tables, and `κ`. The Rust simulator evaluates the same formula. The round trip is tested.

## Evaluation (the gate for this step)

- **Splits:** the lap-time model's protocol (spec §6.4). Test sets are 2025 R17-24 and 2026 R14+ (R13 is
  rejected data), walk-forward with one fit per test race. Dev fold: 2025 R9-16 trained on earlier races only.
  All settings (`κ`, ridge strength, recency weighting if tried) are chosen on the dev fold. `assert_no_leakage`
  runs before every fit.
- **Scored stops:** every measurable stop in a test race except garage work. Garage work is a residual of
  more than 120 s over the race's median green stop, the same rule as in training. The count is reported.
  The decision lap is the stop's in-lap *D*. The stop is predicted from training races plus the same race's
  stops with `L ≤ D − 7` (see calibration). Also reported with no in-race information (the pre-race view).
- **Baselines:**
  - B0: global median of the training stops with the same status.
  - B1: the track's median green stop over earlier visits (global median if the track is unseen), times the
    pooled status ratio for SC/VSC. With in-race information, B1 uses the median of the race's earlier green
    stops when there are at least 3 (the same `L ≤ D − 7` rule).
- **Metrics:** MAE of the median prediction, CRPS (from the quantiles), 50 % and 90 % interval coverage. Each is
  reported by status and test set.
- **Gate:**
  1. Green MAE and CRPS at most B1 on both test sets (walk-forward, with in-race information).
  2. Green 90 % coverage within 5 points of nominal on both test sets.
  3. `ratio_vsc` and `ratio_sc` below 1.
  4. `from_dict(to_dict(m))` gives identical quantiles.

  SC accuracy is reported but not gated: the measure includes bunching (see Evidence).

## How the simulator uses it (contract for Phase 3)

`loss` is time lost against the driver's own racing pace around the stop. The simulator computes the
lap-time model's racing prediction for the in-lap (old tyre) and the out-lap (new tyre, age 0) and adds one
sampled `loss` across those two laps. Nothing is counted twice:

- The lap-time model never trains on in- or out-laps, so neither the pit lane nor the cold out-lap is in it.
- The reference here averages the driver's pace before (old tyre) and after (new tyre) the stop. Their sum over
  the two laps matches the lap-time model's old-tyre in-lap plus new-tyre out-lap to first order.
- The out-lap warm-up cost stays inside `loss`.
- Under SC the simulator applies bunching after adding the loss.

## Builder's calls

Code layout (expected: `pitstops.py` extraction, `pitloss.py` model, a report CLI like the lap-time one).
Ridge strength, the effective-sample divisor, and the bisection tolerance. Whether a recency weight on older
visits helps (dev fold decides). How to treat the 2026 R18 / R22 drying races: report them, never drop them,
as for the lap-time model.

## Deliverables

Code under `src/boxbox/models/`, tests under `tests/models/`, a write-up `docs/pitloss-model.md` (results, gate,
findings), per-race results in `docs/results/`, and a README line.
