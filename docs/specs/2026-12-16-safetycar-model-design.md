# Phase 2, step 4: safety car / VSC model — design

Status: implemented 2026-12-16, all four gates met (point estimates; bootstrap intervals vs B1 contain 0). Outcome: [../safetycar-model.md](../safetycar-model.md). Implements spec §6.1 model 4: "Per-lap hazard of SC, VSC, and red flag by track,
lap, weather and incidents so far, plus a duration distribution."

## Intent

Strategy depends on safety cars more than on anything else that can't be controlled. A stop under SC costs
about 0.64 of a green stop (pit-loss model), so "how likely is an SC in the next laps, and how long would it
last?" drives both pit timing and how far the engine can stretch a stint. The simulator (Phase 3) asks two
questions on every lap:

1. Given the race so far, what is the chance that an **SC, a VSC or a red flag starts on this lap**?
2. Once one has started, **how long does it last**, and does it escalate (VSC to SC, SC to red)?

Both answers must be distributions, sampled inside the Rust simulator, so the model must export as plain
numbers.

**Not in scope:**

- what causes incidents, and car retirements (the simulator's separate DNF hazard, spec §6.2);
- SC rules: bunching, lapped cars, no overtaking (the simulator enforces them);
- pit loss under SC (model 2);
- restart procedures.

## Data fix that comes first

2026 race control writes "VSC DEPLOYED / VSC ENDING" where 2023-2025 wrote "VIRTUAL SAFETY CAR ...", so
all 27 VSC periods of 2026 had been stored as green.

- `track_status_frame` now accepts both wordings.
- `boxbox refresh-status` rebuilt the 15 affected races from fresh race-control messages. A dry run over
  2023-2025 reproduced all 70 races exactly.
- The merged models are re-run on the corrected data and logged as new iterations in `docs/model-progress.md`.
- The pit-loss model gets one more rule as a consequence: green stops that meet an SC/VSC are "mixed" and are
  not trained on.

## Evidence (measured 2026-12-16 on corrected data)

**Definitions.**

- A *period* is a run of track status 4 (SC), 6/7 (VSC) or 5 (red).
- Its *start lap* is the leader's lap in progress when it was deployed.
- An *at-risk lap* is a leader lap at whose start no period is running. Laps fully inside a period are not
  at risk.
- A period that starts while another is running is an *escalation*, not a new event.

**Counts.**

- All 91 races: 59 SC, 59 VSC, 11 red periods. There are 5 194 at-risk laps with 115 new events
  (55 SC, 58 VSC, 2 red).
- The other red flags and some SCs are escalations: 5 SC → red, 3 VSC → SC, 1 VSC → red.

**Protocol note.** The first look used all 91 races, test races included. Every factor below was then
re-checked on the 71 non-test races only (test = 2025 R17-24 and 2026 R13 onward). Only factors that hold there
are in the model. Non-test numbers (4 059 at-risk laps, 45 SC, 40 VSC, 2 red):

| Factor (laps > 1 unless stated) | Per-lap event rate | Events / laps | Ratio to base | One-sided p |
|---|---|---|---|---|
| Base (none of the below) | 1.67 % | 61 / 3 648 | 1 | |
| Lap 1 (start) | 17.1 % | 12 / 70 | 10 | |
| Laps 2-3 | 4.4 % | 5 / 113 | 2.65 | 0.043 |
| 1-3 laps after a period ended (restart) | 3.95 % | 9 / 228 | 2.4 | 0.016 |
| Any car on intermediate or wet tyres | 4.5 % | 11 / 244 | 2.7 | 0.003 |

**What else the evidence shows:**

- **Incidents so far:** no effect beyond the restart window. The rate is 2.0 % with 0, 1 or 2 earlier periods
  (all races).
- **Race phase after lap 3:** flat within noise (1.0-2.6 % across fifths of the race). It is not modelled.
- **Era:**
  - VSC is 4× more frequent in 2026: 28.9 vs 7.1 per 1 000 at-risk laps (non-test).
  - SC is unchanged (8.3 vs 8.6).
  - Red flags are 0.57 vs 0.
  - 12 of 13 lap-1 events are SCs.
- **Track:** on non-test data, laps > 1, the spread between the 25 tracks exceeds chance (chi² 41.6 on 23 df,
  Monte Carlo p = 0.023). It did not on all races with lap 1 included (p = 0.29). So the effect is
  real-but-modest, and the model estimates its size rather than assuming it.
- **Durations** (all races):
  - SC laps: 1:5, 2:14, 3:19, 4:10, 5:6, 6:3, 7:2 (median 3). They are the same by era (means 3.15 / 3.62)
    and for lap-1 SCs.
  - VSC: median 117-123 s in both eras, max 753 s. As laps: 0 laps 20, 1 lap 26, 2 laps 13.
  - Red: 10 timed, median 1 323 s.
  - No period was running at the chequered flag.

## Approaches

- **A. Competing per-lap hazards with shared multipliers (chosen).**
  - It is a log-linear rate for SC and VSC per at-risk lap: era intercepts, multipliers for lap 1, laps 2-3,
    restart window and wet, plus a shrunk track effect.
  - Red flags, escalations and durations come from small pooled tables.
  - It uses every lap, combines factors that rarely co-occur (a wet restart), and is a dozen numbers to export.
- **B. Lookup table by cell** (era × phase × wet). Simple, but the cells that matter most (wet, restart, lap 1
  in 2026) hold 0-5 events, and it can't carry a track effect without exploding.
- **C. Race-level count** (Poisson events per race, uniform timing). Calibrated in total, but it throws away
  the lap-1 and restart timing that strategy needs.

## Model (approach A)

**Hazard.** For at-risk lap *L* of a race at track *t* in era *e*, for kind *k* ∈ {sc, vsc}:

```
log λ_k = a_k + d_k·[e = 2026] + b_k·[L = 1] + g·[L ∈ {2,3}] + r·[restart] + w·[wet] + u_t
```

- `restart` = 1-3 laps after the last period ended. `wet` = any classified car on INTERMEDIATE/WET on lap *L*.
  Both are known at the start of lap *L* in the real race and in the simulator.
- `g`, `r`, `w` and `u_t` are shared by SC and VSC: the data is too thin to split them, and their effects
  look alike. `b_k` and `d_k` are per kind, because lap 1 is SC-dominated and the 2026 change is VSC-only.
- **Red flag:** `log λ_red = a_red + b_red·[L = 1]`, pooled over eras (2 at-risk events + lap-1 reds).
- **Track effect** `u_t ~ N(0, τ²)`, estimated by empirical Bayes:
  - fit τ by maximising the Laplace-approximated marginal likelihood on the training races;
  - use each track's posterior mean;
  - unseen tracks get `u = 0` and an extra variance τ² in the predictive.
- **Priors:** `N(0, 1)` on the log scale for `d_k, b_k, g, r, w, b_red` (weak: a factor of e within one sd),
  and flat on the intercepts. Fit by Newton-Raphson on the penalised Poisson log-likelihood, alternating with
  the τ / `u_t` update. NumPy only (spec: no ML libraries).
- **Per-lap probabilities:** `P(none) = exp(−Σλ)` and `P(k) = (1 − P(none))·λ_k / Σλ`, for
  `k ∈ {sc, vsc, red}`.

**Escalation.** Two probabilities, each with a Beta(1, 1) prior on the training counts, pooled over eras:

- P(an SC turns into a red flag);
- P(a VSC turns into an SC).

**Durations.** Pooled over eras (the evidence shows no difference), each as an empirical table from the
training races:

- **SC:** a probability for each length of 1-8 laps, with add-0.5 smoothing; 8 means 8 or more.
- **VSC:** seconds, as a 99-point quantile table.
- **Red:** seconds, as a 99-point quantile table.

**Simulator contract.** The simulator calls the model with:

- `hazard(era, track, lap, restart, wet)` → probabilities for none / sc / vsc / red. Here `restart` is
  True when the lap is 1-3 laps after the last period's end lap; the simulator computes it from its own state.
- `sample_duration(kind, rng)`;
- `escalates(kind, rng)`.

`to_dict()` / `from_dict()` round-trips everything as JSON for Rust: coefficients, track effects, τ, tables
and probabilities.

## Evaluation

- **Walk-forward**, as the other models: one fit per test race, trained only on races before it. Every
  at-risk lap of the test race is scored given the true history up to that lap, one step ahead, which is what
  the simulator does.
- **Metrics:**
  - mean categorical log loss per at-risk lap (none / sc / vsc / red), and Brier;
  - per test set, expected vs observed SC and VSC counts with the model's 90 % interval (sum of per-lap
    Bernoullis, by simulation);
  - duration log score for SC laps.
- **Baselines:**
  - **B0:** constant per-kind rate per at-risk lap from the training races.
  - **B1:** B0 split into lap 1 vs other laps. This is the obvious simple model and the one to beat.
  - **B2:** each track's own historical rate per kind, falling back to B0 for unseen tracks. This is the naive
    "by track" model.
- **The test sets are small:** 8 events in 2025 R17-24 and 20 in 2026 R14-25. Differences will be inside the
  noise, so a race-block bootstrap of the model−B1 log-loss difference is reported.
- **Extra folds:** the larger non-test fold walk-forward 2024 R1-2025 R16 (about 50 events) and the dev fold
  2025 R9-16 (11 events) are reported too.
- **No settings are tuned:** the factors are fixed from the non-test evidence above, and the prior sd is fixed
  at 1. The dev fold is a sanity check, not a tuning set: 11 events can't rank settings.

## Gate

1. Walk-forward log loss per at-risk lap ≤ B1 on both test sets.
2. Observed SC and VSC counts inside the model's 90 % interval on both test sets.
3. Fitted multipliers point the right way: lap 1, laps 2-3, restart and wet > 1; the 2026 VSC effect > 1.
4. `to_dict` / `from_dict` round trip gives identical probabilities.

## Decisions after the builder check (my calls)

1. **Event table.** The implementation (`safetycar.py`) owns the definitions. Its counts become the reference,
   and the write-up logs them next to the exploratory ones above. Rules:
   - A period deployed at or after the session start but before lap 1 starts counts as a lap-1 event. Status
     changes before the session start are ignored.
   - Periods that follow each other within 5 s form a **chain** (VSC → SC, SC → red, red → restart SC). Only
     the first is a new event; the rest are escalations. A red flag's restart SC is part of the red's chain,
     and the restart window counts from the end of the whole chain.
   - A lap is at risk if no period is running at its start. A period that starts on a lap whose start was
     still under an earlier, unchained period counts as a new event on that lap, and that lap is added to
     the at-risk set.
   - `wet` = any car with a timed lap *L* on INTERMEDIATE/WET. Classification is not used.
2. **Track uncertainty is averaged into the hazard; no extra sampling.**
   - Seen tracks use the posterior mean of `u_t`.
   - Unseen tracks get the multiplier `exp(τ²/2)`.
   - `hazard` returns point probabilities, so the contract and JSON stay as written. The gate-2 count interval
     is therefore from per-lap Bernoullis only, without parameter uncertainty. This is stated in the
     write-up.
3. **Escalation timing.**
   - A child period starts when its parent ends. The parent's duration is sampled normally; at its end, with
     the escalation probability, the child starts and draws its own duration.
   - The SC table includes every SC period, including ones that came from a VSC and ones cut short by a red.
   - SC length = leader lap at the end − leader lap at deployment (the 1-7 in the evidence). An SC deployed
     on lap *L* with length *n* runs at the start of laps *L+1 … L+n* and ends during lap *L+n*.
   - VSC → red (once in 91 races) is counted as a VSC escalation, and its child is modelled as an SC.
4. **Red flags.**
   - The direct red hazard is fitted on reds that start a chain, lap-1 ones included (4 in all races).
   - Reds inside a chain come only from SC → red escalation, so nothing is counted twice.
   - `b_red` stays, under its N(0, 1) prior.
5. **If the gate fails**, the model ships as "gate partly met" with the bootstrap reported, as pit loss did.
   - Nothing changes after the test runs except bug fixes, and those are disclosed with both runs.
   - Gate 3 is checked on one fit on all non-test races. The signs over the walk-forward fits are reported.
6. **The data-fix follow-up is part of this build and PR.** That means re-running the lap-time and pit-loss
   models on the corrected data, committing their CSVs, and logging both as iterations in
   `docs/model-progress.md`.

## Left to the builder

Newton tolerances and iteration caps, numerical safeguards (clipping λ), the exact τ search (a 1-D grid is
fine), file and function names inside `src/boxbox/models/` (suggested `safetycar.py`, `safetycar_eval.py`,
`safetycar_report.py`), and the write-up `docs/safetycar-model.md` plus its section in `docs/model-progress.md`.
