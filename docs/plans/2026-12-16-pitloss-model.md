# Pit-Loss Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A per-track, per-status pit-loss distribution with in-race calibration, scored walk-forward against two baselines.

**Architecture:** `pitstops.py` turns stored laps into one row per real stop, with a measured loss.
`pitloss.py` is an empirical-Bayes model: a ridge-fitted track/era/track×era location, pooled residual quantile
tables, and SC/VSC ratios. It exports to plain dicts. `pitloss_eval.py` holds the baselines, the metrics and the
walk-forward loop; `pitloss_report.py` is the CLI.

**Tech Stack:** Python 3.12, numpy, pandas, scipy (`norm`), pytest; `uv run`.

**Spec:** `docs/specs/2026-12-16-pitloss-model-design.md`

## Global Constraints

- Test sets and dev fold are the lap-time model's: `held_out_sets` in `split.py`; dev = 2025 R9-16 trained on earlier races. No setting is chosen on a test set.
- `assert_no_leakage(train, test)` runs before every fit.
- A stop's loss is usable for in-race calibration at decision lap `D` only if its in-lap `L <= D - 7`.
- Garage work: a residual more than 120 s over the race's median green stop. It is dropped from training and scoring, and counted.
- Lap-1 stops and red-flag stops are excluded.
- Track ids come from `assign_tracks` (which includes `NAME_ALIASES`).

## Review Focus

1. A race with no green stops (all under SC, or wet): calibration and B1 must fall back to the prior, not crash or return NaN.
2. A stop whose driver has fewer than 2 reference laps (retired soon after): `reason="no_reference"`, never NaN in `loss_s` for an `ok` row.
3. An in-lap with NaN `lap_end_t`: status falls back to the in-lap's `track_status` codes (`4`→sc, `6`/`7`→vsc, else green).
4. A track seen only in the other era: location = track term + the target era's shift, with no KeyError.
5. A stop on the last lap (no out-lap): `reason="no_out_lap"`.

---

### Task 1: Stop extraction (`pitstops.py`)

**Files:**
- Create: `src/boxbox/models/pitstops.py`
- Test: `tests/models/test_pitstops.py`

**Interfaces:**
- Produces: `measure_stops(laps: pd.DataFrame, status: pd.DataFrame) -> pd.DataFrame`. Inputs are one race's `laps_flagged` and its `track_status`. Returns one row per flagged in-lap with columns `driver, lap, status ("green"|"vsc"|"sc"|"red"), loss_s, lane_s, reason ("ok"|"red"|"lap1"|"no_out_lap"|"no_tyre_change"|"no_field"|"no_reference")`. `loss_s` is NaN unless `reason == "ok"`.
- Produces: `pit_stops(races: list[RaceKey]) -> pd.DataFrame`. Same columns plus `race, season, round, track, era`, all reasons kept.
- Constants: `REF_BEFORE = 5`, `REF_AFTER = 6`, `MIN_REF_LAPS = 2`.

- [ ] **Step 1: Write the failing tests** on a synthetic race: 4 drivers, 12 laps, 90 s base laps, driver `i` is `0.5*i` s slower, MEDIUM then HARD, a `track_status` table with one green row at t=0.
  - `test_loss_is_time_lost_against_the_field`: driver B's in-lap +12 s and out-lap +11 s (lap 6/7), compound change → `loss_s == pytest.approx(23.0, abs=0.01)`, `reason == "ok"`, `status == "green"`.
  - `test_a_slow_driver_has_the_same_loss`: the same stop for driver D (1.5 s slower) gives 23.0.
  - `test_pass_through_without_tyre_change_is_not_a_stop`: every car flagged in on lap 6 and out on lap 7, compound and age carry on (`stint` increments anyway) → all `reason == "no_tyre_change"`.
  - `test_new_set_labelled_on_the_in_lap_still_counts`: in-lap already HARD age 0, out-lap HARD age 1, lap L−1 MEDIUM age 5 → `reason == "ok"`.
  - `test_status_is_read_at_pit_entry`: a track_status row `code "4"` at t just before the in-lap's `lap_end_t` → `status == "sc"`; with `code "6"` → `"vsc"`.
  - `test_red_lap1_no_out_lap_and_no_field_reasons`: a red in-lap (`track_status` contains `5`) → `"red"`; an in-lap on lap 1 → `"lap1"`; an in-lap on the last lap → `"no_out_lap"`; all 4 drivers pitting on the same laps → `"no_field"`.
  - `test_no_reference_laps`: the driver has only 1 racing lap in `[L-5, L+6]` → `"no_reference"`, `loss_s` NaN.
  - `test_missing_lap_end_falls_back_to_lap_status_codes`: `lap_end_t` NaN, in-lap `track_status "14"` → `status == "sc"`.

- [ ] **Step 2: Run them, expect ImportError.** `uv run pytest tests/models/test_pitstops.py -q`

- [ ] **Step 3: Implement `measure_stops` and `pit_stops`.**
  - Field median per lap over laps with `~is_in_lap & ~is_out_lap & lap_time_s.notna()`.
  - Offset = median of `(t − field)` over the driver's laps in `[L−5, L+6]` that are racing, not lap 1, not SC/VSC, not red.
  - Tyre change: compound(L+1) ≠ compound(L−1), or age(L+1) < age(L−1) + 2. Use lap L when L−1 is missing, with + 1.
  - Status: the last `track_status` code at or before the in-lap's `lap_end_t` (`4`→sc, `6`/`7`→vsc, `5`→red, else green). The red check also looks at the in- and out-lap `track_status` strings.
  - `lane_s = pit_exit_t − pit_in_t`.
  - `pit_stops` builds tracks with `assign_tracks` exactly like `dataset.load_rows`.

- [ ] **Step 4: Tests pass.** Then `uv run python -c "from boxbox.models.pitstops import pit_stops; from boxbox.data.store import list_races; d=pit_stops(list_races()); print(d.reason.value_counts())"`. Expected: about 2 750-2 800 `ok` (the spec measured 2 797 before the lap-1 exclusion).

- [ ] **Step 5: Commit** `feat(models): extract pit stops and their measured time loss`

### Task 2: Model (`pitloss.py`)

**Files:**
- Create: `src/boxbox/models/pitloss.py`
- Test: `tests/models/test_pitloss.py`

**Interfaces:**
- Consumes: the `pit_stops` frame (rows with `reason == "ok"`).
- Produces: `class PitLossModel(ridge: float = 2.0, ridge_te: float = 4.0, kappa: float = 2.0, garage_s: float = 120.0)`, with:
  - `fit(stops) -> PitLossModel`
  - `calibrate(known: pd.DataFrame) -> None`: this race's usable earlier stops; empty resets to the prior.
  - `location(track, era, status) -> tuple[float, float]`: the posterior mean and sd.
  - `quantiles(track, era, status, qs: np.ndarray) -> np.ndarray`
  - `sample(track, era, status, rng: np.random.Generator, n: int) -> np.ndarray`
  - `to_dict() -> dict`, `@classmethod from_dict(d) -> PitLossModel`
  - Read-outs: `ratio(status) -> float` (green = 1.0), `garage_dropped: int`.

- [ ] **Step 1: Write the failing tests** on synthetic stops: 3 tracks with true green levels 20/23/26, era `2026` +2 s, 6 races per track spread over both eras, 15 stops per race, Laplace(0, 1) noise, 3 % of stops +20 s, 1 stop +500 s, SC stops at 0.6 × level, VSC at 0.8 ×.
  - `test_recovers_track_levels_and_era_shift`: `location("T1","2026","green")[0] == approx(22.0, abs=0.5)`.
  - `test_unseen_track_gets_global_plus_era_and_wider_sd`: the mean is within 1.5 s of the mean track level + 2, and the sd is larger than a seen track's.
  - `test_ratios`: `ratio("sc") == approx(0.6, abs=0.05)`, `ratio("vsc") == approx(0.8, abs=0.05)`.
  - `test_garage_stop_is_dropped`: `garage_dropped == 1`.
  - `test_calibration_moves_location_toward_observed`: after `calibrate` with 5 stops at level + 6, the mean moves more than 3 s toward it and the sd shrinks. `calibrate(empty)` restores the prior.
  - `test_quantiles_monotone_and_cover`: on fresh synthetic stops at a seen track, empirical coverage of `[q05, q95]` is within 0.85-0.95.
  - `test_round_trip`: `from_dict(json.loads(json.dumps(m.to_dict())))` gives identical `quantiles` and the same `sample` for the same seed.
  - `test_track_seen_only_in_other_era`: no error, finite output.

- [ ] **Step 2: Run them, expect ImportError.**

- [ ] **Step 3: Implement.**
  - Race level `m_r` = median green loss per race (races with ≥ 3 green stops).
  - Solve `m_r = μ + era_e + track_t + te_{t,e}` by weighted least squares (weights = sqrt of the stop count). Ridge `ridge` on `track_t`, `ridge_te` on `te`, none on `μ` or `era_e`.
  - `τ` = sd of the WLS residuals. The between-track sd `σ_track` = sd of the fitted `track_t`.
  - Prior sd for a seen track = `τ`; for an unseen track = `sqrt(τ² + σ_track²)`.
  - Residual tables (`np.quantile` at 99 points, 0.005 … 0.995 — plus min/max at 0 and 1) from `loss − m_r` for green. For SC/VSC, `loss − ratio·m_r`, where `ratio` = median of `loss / m_r` over that status's stops.
  - Garage = a green residual over `garage_s`.
  - `calibrate`: `n` known green stops with median `x`, `n_eff = n / kappa`, `w = s0⁻² ÷ (s0⁻² + n_eff·r_var⁻¹)`, with `r_var` = the variance of the green residual table's central 90 %.
  - Quantiles: CDF `F(x) = mean_j Φ((x − loc − r_j)/s_post)`, inverted by bisection to 1e-4 s.

- [ ] **Step 4: Tests pass.**

- [ ] **Step 5: Commit** `feat(models): empirical-Bayes pit-loss model with in-race calibration`

### Task 3: Baselines, metrics and walk-forward (`pitloss_eval.py`)

**Files:**
- Create: `src/boxbox/models/pitloss_eval.py`
- Test: `tests/models/test_pitloss_eval.py`

**Interfaces:**
- Consumes: `pit_stops` frame, `PitLossModel`, `split.train_races`, `split.assert_no_leakage`.
- Produces:
  - `known_before(race_stops, decision_lap: int) -> pd.DataFrame`: rows with `lap <= decision_lap - 7`.
  - `b0(train, status) -> float`
  - `b1(train, track, status, known) -> float`
  - `crps_from_quantiles(y: float, qs: np.ndarray, levels: np.ndarray) -> float`: the mean pinball loss × 2 over `levels`.
  - `evaluate_pitloss(stops, test: list[RaceKey], mode: "fixed"|"walk", calibrated: bool = True, model_kwargs=None) -> pd.DataFrame`: one row per scored stop, with `race, track, status, y, method, pred, crps, in50, in90`. The methods are `B0`, `B1` and `model`. B0/B1 get `crps` from their training residual quantiles, shifted to their point prediction.
  - `summarize_pitloss(res) -> pd.DataFrame`: by `method × status`, columns mae, crps, cov50, cov90, n.

- [ ] **Step 1: Write the failing tests.**
  - `test_known_before_uses_the_closed_window_only`: stops on laps 3, 10 and 14, `decision_lap = 17` → laps 3 and 10 only.
  - `test_crps_of_a_perfect_point_is_zero_and_grows_with_error`
  - `test_b1_uses_race_median_with_three_known_green_stops_else_track_median_else_global`
  - `test_b1_and_model_fall_back_when_the_race_has_no_green_stops`: known = 4 SC stops → finite predictions.
  - `test_evaluate_never_trains_on_the_test_race_or_later`: patch `PitLossModel.fit` to record the races and assert all are `< test`.
  - `test_garage_stops_are_not_scored`

- [ ] **Step 2: Run them, expect failures.**

- [ ] **Step 3: Implement.** Scored stops: `reason == "ok"`, minus garage stops (residual vs the race's own median green stop > 120 s). The B0/B1 interval is the training residual table's 25/75 and 5/95 quantiles added to the point.

- [ ] **Step 4: Tests pass.** Then `uv run pytest tests/models -q` passes in full.

- [ ] **Step 5: Commit** `feat(models): pit-loss baselines and walk-forward evaluation`

### Task 4: Dev-fold tuning, report, write-up

**Files:**
- Create: `src/boxbox/models/pitloss_report.py` (CLI `--mode fixed|walk --dev`), `docs/pitloss-model.md`, `docs/results/pitloss-{fixed,walk}.csv`
- Modify: `README.md` (Models section, one line plus command), and the spec status line.

- [ ] **Step 1:** `uv run python -m boxbox.models.pitloss_report --dev` prints a grid on the dev fold (fixed cutoff):

  | Setting | Values |
  |---|---|
  | `kappa` | 1, 2, 4, 8 |
  | `ridge` | 1, 2, 5 |
  | recency weight | none / half-weight per season back |

  Pick the lowest green CRPS. Freeze the choice as the defaults and record the grid in the write-up. Implement the recency weight only if the grid includes it, as a `recency: float = 1.0` kwarg.
- [ ] **Step 2:** `--mode walk` and `--mode fixed` on the test sets. Write the CSVs and print per-status summaries, calibrated and pre-race, with and without `GRIP_TRANSITION_RACES` (imported from `report.py`).
- [ ] **Step 3:** Write `docs/pitloss-model.md`: protocol, results tables, gate status (all four, honestly), findings (the stop-definition traps, the 2026 track shifts, SC bunching), known limits. Add the README line.
- [ ] **Step 4:** Run `uv run pytest tests/models -q`, then `uv run ruff check src/boxbox/models tests/models`. Both must be clean.
- [ ] **Step 5: Commit** `docs(models): pit-loss results and write-up`
