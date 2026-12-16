# Safety car / VSC model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for
> tracking.

**Goal:** A per-lap hazard model for SC, VSC and red flags, plus duration and escalation tables, evaluated
walk-forward against baselines. It is exported as JSON for the Rust simulator.

**Architecture:**

- `safetycar.py` turns each race's `track_status` and `laps_flagged` into periods and an at-risk lap table,
  and holds `SafetyCarModel`: a penalised Poisson hazard with an empirical-Bayes track effect, plus pooled
  tables.
- `safetycar_eval.py` scores the model and baselines walk-forward; `safetycar_report.py` is the CLI.

**Tech Stack:** Python 3.12, NumPy, pandas, pytest, ruff. No ML libraries (spec §2).

**Spec:** `docs/specs/2026-12-16-safetycar-model-design.md`. Its "Decisions after the builder check" section
is binding.

## Global Constraints

- Test sets are `boxbox.models.split` (2025 R17-24, 2026 R13 onward; R13 is not in the store). Never tune on them.
- Walk-forward: one fit per test race, on races strictly before it (season, round order).
- No scikit-learn, statsmodels or similar; NumPy and pandas only.
- Kinds are the strings `"sc"`, `"vsc"`, `"red"`, plus `"none"` for no event. Eras are `"2022_2025"` and
  `"2026"`, from `laps_flagged.era`.
- Tracks come from `boxbox.models.dataset.assign_tracks` (as in `pitstops.pit_stops`).
- Chain gap 5 s; restart window 1-3 laps; SC table lengths 1-8 (8 = 8+), add-0.5 smoothing; 99-point quantile
  tables; prior sd 1 on all non-intercept log coefficients; escalation Beta(1, 1).

## Review Focus

1. A race with no periods at all: the risk table has every lap at risk with `y == "none"`; fit and evaluate
   work.
2. A race whose last period never ends (`t1` NaN): it ends at the last lap and is not an infinite busy range.
3. A training set with no 2026 races, or no wet laps: the coefficient falls back to its prior (≈ 0) and does
   not blow up (Newton with the prior term stays positive-definite).
4. An unseen track at predict time: `u = 0` and the multiplier `exp(τ²/2)`, with no KeyError.
5. Probabilities: for every lap, none + sc + vsc + red sums to 1, and each is in (0, 1).

---

### Task 1: Periods and the at-risk table

**Files:**

- Create: `src/boxbox/models/safetycar.py`
- Test: `tests/models/test_safetycar_events.py`

**Interfaces:**

- Produces `periods(status: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame` with columns
  `kind, t0, t1, lap0, lap1, chain, first`.
  - `lap0` is the leader lap in progress at `t0`. Before lap 1's start it is 1; before t = 0 the period is
    dropped.
  - `lap1` is the leader lap in progress at `t1`, or the last lap if `t1` is NaN.
  - `chain` is an int id; `first` is True for the first period of a chain (gap < 5 s from the previous end
    means the same chain).
- Produces `risk_laps(status: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame` with columns
  `lap, wet, restart, y`.
  - A lap is at risk if no period is running at its start, or a new chain starts on it.
  - `y` is the kind of a chain-first period starting on that lap, else `"none"`.
  - `restart` is True when the lap is 1-3 laps after the end lap of the last chain:
    `1 <= lap - last_chain_lap1 <= 3`.
  - `wet` is True when any timed lap of that lap number is on INTERMEDIATE/WET.
- Produces `event_tables(races: list[RaceKey]) -> tuple[pd.DataFrame, pd.DataFrame]`, returning
  `(risk, per)`. Both carry `race, season, round, track, era`; `risk` also has `n_laps`.

- [ ] **Step 1: Write failing tests.** Synthetic `laps` have 3 drivers, 20 laps of 100 s, leader lap starts at
  0, 100, 200 and so on. `status` frames are built by hand.
  - `test_period_laps_and_chain`: a VSC from t=450 to 520, then an SC from t=522 to 800. Expect two periods,
    one chain, `first == [True, False]`, `lap0 == [5, 6]`, `lap1 == [6, 9]`.
  - `test_unfinished_period_ends_at_last_lap`: an SC from t=1850 with no later code. Expect `lap1 == 20`.
  - `test_period_before_lap1_counts_on_lap1`: the leader lap 1 starts at t=50, and an SC runs over t=10-300.
    Expect `lap0 == 1`.
  - `test_risk_laps_skip_running_period_and_mark_restart`: one SC with `lap0 = 5`, `lap1 = 8`.
    - Laps 6-8 are not at risk.
    - Lap 5 has `y == "sc"`.
    - Laps 9, 10, 11 have `restart` True; lap 12 is False.
    - All other laps have `y == "none"`.
  - `test_escalation_is_not_a_new_event`: the VSC → SC chain above. Only lap 5 has a non-none `y`, which is
    `"vsc"`.
  - `test_new_event_on_lap_that_started_under_previous_period`: an SC runs t=400-650 (ends in lap 7), then a
    VSC starts at t=680 (also lap 7, gap 30 s). Lap 7 is at risk with `y == "vsc"`.
  - `test_wet_flag`: one driver is on INTERMEDIATE on lap 3. Expect `wet` True on lap 3 only.
  - `test_race_without_periods`: all laps are at risk, every `y` is `"none"`, and `restart` is all False.
- [ ] **Step 2:** `uv run pytest tests/models/test_safetycar_events.py -q` → FAIL (import error).
- [ ] **Step 3: Implement** in `safetycar.py`.
  - Status codes map as: 4 → sc, 6/7 → vsc, 5 → red, anything else → no period. A 6 → 7 run is one VSC.
  - The leader lap starts are `laps.groupby("lap").lap_start_t.min()`, as in the evidence script.
- [ ] **Step 4:** re-run → PASS.
- [ ] **Step 5: Reconcile on the real store.** Run `event_tables(list_races())` and print counts by kind for
  chain-first events, and at-risk laps.
  - Expected: about 5 200 at-risk laps and about 115-120 first events (55-60 sc, 58 vsc, a few red).
  - Write the actual counts into the ledger as the reference.
- [ ] **Step 6:** commit `feat(models): safety-car periods and at-risk laps`.

### Task 2: `SafetyCarModel`

**Files:**

- Modify: `src/boxbox/models/safetycar.py`
- Test: `tests/models/test_safetycar_model.py`

**Interfaces:**

- Consumes the `risk` and `per` frames from Task 1.
- Produces `SafetyCarModel(prior_sd: float = 1.0)`, with:
  - `fit(risk, per) -> self`;
  - `hazard(era: str, track: str, lap: int, restart: bool, wet: bool) -> dict[str, float]` with keys
    none / sc / vsc / red;
  - `hazard_frame(risk) -> pd.DataFrame` with columns `p_none, p_sc, p_vsc, p_red`, vectorised over rows;
  - `escalation: dict[str, float]` with keys sc, vsc;
  - `sample_duration(kind, rng) -> float` (laps for sc, seconds for vsc and red);
  - `escalates(kind, rng) -> bool`;
  - `coef: dict[str, float]`, `track_effect: dict[str, float]`, `tau: float`;
  - `to_dict() -> dict` and `SafetyCarModel.from_dict(d)`.

- [ ] **Step 1: Write failing tests on synthetic data.** Simulate 120 races × 50 laps over 10 tracks from
  known rates:
  - SC 1 %, VSC 1 %, red 0.1 %;
  - lap-1 multiplier for SC = 8;
  - restart ×2.5, wet ×2.5;
  - 2026 VSC ×3 on the last 30 races;
  - track effects drawn with τ = 0.3.

  Tests:
  - `test_recovers_multipliers`: exp(coef) for lap-1 SC, restart, wet and 2026 VSC each within a factor of
    1.6 of the truth.
  - `test_probabilities_sum_to_one_and_in_range`: true over all rows of `hazard_frame`.
  - `test_no_track_variation_gives_small_tau`: data simulated with τ = 0 gives `tau < 0.2`.
  - `test_unseen_track_uses_exp_half_tau_sq`: `hazard(..., track="NEW")` equals the pooled rate times
    exp(τ²/2), to 1e-9 relative, on λ_sc.
  - `test_missing_2026_and_wet_fall_back_to_prior`: fit on data without 2026 and without wet laps. The
    coefficients are finite, |d_vsc| < 0.5 and |w| < 0.5.
  - `test_escalation_and_durations`: `per` holds chains [VSC → SC], [SC], [SC → red], [SC].
    - P(sc escalates) = (1 + 1) / (3 + 2) = 0.4 (Beta(1, 1)).
    - P(vsc escalates) = (1 + 1) / (1 + 2).
    - SC length table probabilities sum to 1 and use add-0.5 smoothing over 1..8.
    - `sample_duration("sc")` is an int in 1..8.
  - `test_round_trip`: `from_dict(to_dict())` gives an identical `hazard_frame`.
- [ ] **Step 2:** `uv run pytest tests/models/test_safetycar_model.py -q` → FAIL.
- [ ] **Step 3: Implement.**
  - **Design matrix per kind**, rows = at-risk laps:
    - sc and vsc: intercept, 2026, lap1 (lap == 1), early (lap in {2, 3}), restart, wet;
    - red: intercept, lap1.
  - **Joint penalised Poisson.** Stack sc and vsc rows. Coefficients `a_sc, a_vsc, d_sc, d_vsc, b_sc, b_vsc`
    are per kind; `g, r, w` are shared. The track offset `u_t` is shared too.
  - **Newton:** gradient and Hessian of `Σ (y log λ − λ) − Σ β²/(2·prior_sd²)`. Intercepts are unpenalised.
  - **τ:** a grid of 0, 0.05, …, 1.0. For each τ, alternate Newton on β with the `u_t` mode, where the
    `u_t` prior is N(0, τ²). Then score the Laplace marginal:
    `Σ_t [log p(y_t | u_t*) − u_t*²/(2τ²) − ½ log(1 + τ²·H_t)]`, with `H_t = Σ λ` over the track's rows.
    Take the argmax. τ = 0 means `u ≡ 0`.
  - **Red** is fitted separately, with no track effect.
  - **Per-lap probabilities:** `P(none) = exp(−Σλ)` and `P(k) = (1 − P(none))·λ_k / Σλ`.
- [ ] **Step 4:** re-run → PASS.
- [ ] **Step 5:** commit `feat(models): safety-car hazard model with track effect, durations, escalation`.

### Task 3: Evaluation and report

**Files:**

- Create: `src/boxbox/models/safetycar_eval.py`, `src/boxbox/models/safetycar_report.py`
- Test: `tests/models/test_safetycar_eval.py`

**Interfaces:**

- Consumes `event_tables` and `SafetyCarModel`.
- Produces `evaluate_safetycar(risk, per, test: list[RaceKey], mode: str = "walk") -> pd.DataFrame`.
  - Returns one row per (method, at-risk lap of a test race), with columns
    `race, track, era, lap, y, method, p_none, p_sc, p_vsc, p_red, logloss, brier`.
  - `method` is one of B0, B1, B2, model.
  - `mode="fixed"` fits once on everything before the first test race.
- Produces `summarize_safetycar(res) -> pd.DataFrame`. For each method: mean logloss and Brier, expected and
  observed SC and VSC counts, and the model's 90 % count interval. The interval comes from 20 000 simulated
  per-lap categorical draws with seed 0.
- Produces `bootstrap_diff(res, a="model", b="B1", n=2000, seed=0) -> tuple[float, float, float]`: the mean
  logloss difference and its 90 % interval, resampling races.
- The **CLI** `python -m boxbox.models.safetycar_report --mode walk|fixed`:
  - prints summaries for both test sets, the dev fold 2025 R9-16, and the extra fold 2024 R1-2025 R16
    (walk);
  - prints the coefficients of one fit on all non-test races;
  - writes `docs/results/safetycar-{mode}.csv`.

- [ ] **Step 1: Write failing tests**, reusing the Task 2 simulator (import it from the test module, as the
  pit-loss tests do):
  - `test_baselines`: on a hand-made risk table with training rows only:
    - B0's sc probability is the count / at-risk laps rate turned into a probability;
    - B1 differs between lap 1 and other laps;
    - B2 uses the track's own rate, and B0 for an unseen track.
  - `test_walk_never_trains_on_test_or_later`: monkeypatch `SafetyCarModel.fit` to record the races it sees,
    and assert they're all before the scored race.
  - `test_logloss_matches_definition`: for a row with y = "sc" and p_sc = 0.1, logloss = −log 0.1.
  - `test_summary_counts`: observed counts equal the y counts, and expected = Σ p.
  - `test_bootstrap_identical_methods_gives_zero`.
- [ ] **Step 2:** run → FAIL.
- [ ] **Step 3: Implement.** Baseline rates use the same probability transform as the model, so their rates
  turn into probabilities in the same way.
- [ ] **Step 4:** run → PASS. Run `uv run ruff check src tests`.
- [ ] **Step 5:** commit `feat(models): safety-car walk-forward evaluation and report`.

### Task 4: Run, write up, log

**Files:**

- Create: `docs/safetycar-model.md`, `docs/results/safetycar-walk.csv` and `safetycar-fixed.csv`
- Modify:
  - `docs/model-progress.md`: the overview row; the SC section; lap-time v1.3 and pit-loss v1.2 rows for
    the VSC fix and the mixed rule;
  - `docs/pitloss-model.md` and `docs/laptime-model.md`: short notes with the new numbers;
  - `README.md`: model line and command;
  - the spec status line.

- [ ] **Step 1:** run the report in walk and fixed modes. Record the gate, both test sets, the bootstrap, the
  extra folds and the coefficients.
- [ ] **Step 2:** write `docs/safetycar-model.md`: results tables, gate, findings, known limits (count
  intervals lack parameter uncertainty; small test sets). Use the same structure as `pitloss-model.md`.
- [ ] **Step 3:** commit the re-run lap-time and pit-loss CSVs with their progress-log rows, then the SC docs.
- [ ] **Step 4:** run the full suite `uv run pytest -q` → all pass.
