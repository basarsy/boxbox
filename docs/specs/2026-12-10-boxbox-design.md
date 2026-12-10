# boxbox: Race Strategy Engine — Design

Repository: https://github.com/basarsy/boxbox

Date: 2026-12-10
Status: Approved 2026-12-10

## 1. Intent

A system that looks at a Formula 1 race the way a team strategist does:
the track, every car's position, gaps, tyres, track status and weather,
and which car is strong or weak in which corners and straights. It
recommends strategy calls: which tyre, when to pit, and whether to push,
manage or defend.

**Scope of the first version (decided):** pit timing and tyre choice
only. Push/manage/defend is added afterwards as its own phase (§8,
phase 6), because historical data never records pace mode, so it has to
be inferred as a hidden variable first.

**Time budget (decided):** none. Phases are sized for quality, not a
deadline, but the "never finishing" anti-goal still applies: each phase
ships something demonstrable before the next starts.

**Why:** This is a self-learning and portfolio project. The owner is a
recent Computer Engineering graduate with a strong backend background
(Java/Spring, .NET, Kafka, Docker) who wants to learn how AI systems are
actually built, the hard way. The project has to teach the underlying
ML, and also give the resume a credible ML-systems project with
measured results.

**Success means:** the strategies it recommends would have won races or
gained positions. Concretely, a backtest over held-out real races shows
that the engine's strategies gain positions/points compared with the
strategies teams actually used, and the simulator that measures this has
been shown to reproduce real races closely enough to trust.

## 2. Goals, non-goals, anti-goals

**Goals**
- Replay any past race (2023 onward) lap by lap: track map with car
  positions, gaps, tyres, track status and weather, plus the engine's
  recommendation and the reasoning behind it.
- Learned models, designed and trained by the owner, for lap time and
  tyre degradation, pit loss, overtaking, safety car / VSC likelihood,
  rival pit behaviour, and per-car corner/straight strengths.
- A stochastic race simulator for all 20 cars.
- A strategy engine that picks decisions by Monte Carlo search over the
  simulator.
- A backtest harness with honest, leak-free evaluation.
- A reinforcement-learning agent trained in the simulator that must beat
  the search engine in head-to-head backtests.

**Non-goals (for now)**
- Live mode during real races. The architecture should allow it later
  (a live feed replaces the replay source), but it is not built.
- The F1 video game or its telemetry.
- Natural-language explanations by an LLM. Reasoning is shown as
  numbers ("pit now: P4 expected, 61% undercut success on #16").
- Car setup, fuel-saving and ERS deployment strategy beyond the coarse
  push/manage/defend pace mode of phase 6.
- Betting or fantasy use.

**Anti-goals: failures even if the code "works"**
- **Leakage.** The backtest uses information that wasn't available at
  the decision moment: models trained on the race being tested,
  degradation fitted on that race's full data, or real future rainfall
  used as a perfect forecast. Any of these makes the results worthless.
- **Winning only in the sim.** An engine or RL agent that beats the real
  teams only because the simulator is wrong (e.g. "never pit" because
  degradation is underestimated). Simulator validation against real races
  is a gate, not an afterthought.
- **Library-wrapping.** If the core models are an off-the-shelf
  `fit()`, the learning goal fails even if accuracy is good.
- **Never finishing.** Over-polishing early phases so the strategy part
  (the impressive part) never arrives. Each phase ships something
  demonstrable.

## 3. Constraints and decisions already made

- **"From scratch" line (decided):** the owner builds a small
  automatic-differentiation engine in NumPy once, to learn backprop.
  After that, PyTorch handles tensors and autograd, and the building
  blocks `torch.nn` layers, `torch.optim` and `torch.distributions` are
  allowed. Phase 0 includes writing SGD and Adam by hand once, so the
  optimisers aren't black boxes. *(My call: this matches "PyTorch handles
  the calculus".)* Every model architecture, loss, training loop, the
  simulator, the search and the RL algorithm (PPO) are the owner's own
  code. No scikit-learn /
  LightGBM / XGBoost models, no ready-made RL libraries
  (stable-baselines etc.). NumPy/pandas/Polars for data handling are fine.
- **Data (decided, revised 2026-12-10):** **OpenF1** (api.openf1.org, free,
  no account) for timing, laps, stints, pit stops, car telemetry, x/y
  positions, weather and race control messages. **MultiViewer's circuit
  API** (api.multiviewer.app) for corner positions. FastF1 was the
  original choice, but since v3.10 it requires a paid F1TV subscription,
  which would stop anyone else reproducing results from the public repo.
  No HTML scraping: these are public JSON APIs.
- **Overall approach (decided):** A + C, then B (see §4).
- **Language (decided):** Python 3.12 for data, models, search, backtest,
  RL and the API. **The race simulator is written in Rust**, exposed to
  Python as a native module (PyO3 + maturin). The viewer front end is
  React + TypeScript. The name "F1" stays out of the project name
  (trademark); descriptions may say "for Formula 1".
- **Toolchain note:** Python is not yet installed on the dev machine;
  setup (Python 3.12, Rust toolchain, Node) is the first plan step.
- **Viewer:** FastAPI backend and a React + TypeScript front end that
  draws the track on a canvas. *(My call: the owner already knows React/TS
  and backend APIs, so the UI is quick to build and the effort goes into
  the AI.)*
- **Hardware:** a personal Windows machine; CPU-first, and any GPU is a
  bonus. Models are small, and the simulator must be fast enough on CPU
  (see §6.4 performance target).

## 4. Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | Learned component models + race simulator + Monte Carlo search | Interpretable, backtestable, mirrors real team tooling; strength capped by simulator fidelity | **Foundation** |
| B | RL agent trained in the simulator | Teaches RL and may find non-obvious strategies; needs A's simulator anyway, exploits sim flaws, harder to explain | **Final phase**, must beat A |
| C | Imitation of real team decisions | Easy supervised target; inherits teams' mistakes, can't beat them as a brain | **Used inside A** to model *rivals'* pit behaviour |

Picked: A as the engine, C as the rival-behaviour model inside the
simulator, B last, judged by head-to-head against A.

## 5. Data

### 5.1 Scope
- Seasons **2023–2026**. OpenF1 starts in 2023, so 2022 isn't available;
  the `2022_2025` era label names the regulation set, not data coverage.
- **Regulation eras:** 2026 brought a new car and power-unit rulebook
  (active aero, manual overtake mode replacing DRS, a different
  energy split). Pace, overtaking and degradation behaviour differ
  between eras. Every row carries an `era` field (`2022_2025`,
  `2026`), and the models treat it as an input. The overtaking model must
  represent "DRS available" and "overtake mode available" as separate
  features.
- Races only for decisions; practice/qualifying data may be used for
  priors (e.g. long-run pace from FP2) at the builder's discretion.

### 5.2 Ingestion
- OpenF1 → cleaned tables in a local Parquet store. Raw API responses are
  cached on disk and requests are rate-limited, so a race is
  downloaded once. *(My call: Parquet + DuckDB for querying; no database
  server needed.)*
- Core tables: `laps` (driver, lap, time, sectors, compound, tyre age,
  stint, pit in/out, track status, position), `telemetry` (resampled per
  car to fixed distance steps), `positions` (X/Y over time for the map),
  `weather`, `race_control`, `track_layout` (centreline, corners,
  mini-sector boundaries).
- **Lap cleaning:** flag rather than delete in/out laps, SC/VSC laps,
  yellow-flag laps, lap 1, and laps with traffic (gap to car ahead below a
  threshold). Each model chooses which flags to exclude.

### 5.3 Corner and straight strengths
- Split each track into ~25 mini-sectors (from telemetry distance) and
  tag each as low/medium/high-speed corner, traction zone, or straight.
- For each car, race and mini-sector, compute time and min/max speed
  relative to the field median on comparable laps (similar tyre age and
  fuel, clean air).
- These per-car strength profiles feed the overtaking model (a car that
  is strong on the straight after a slow corner gets more chances) and
  the viewer.

## 6. Components

### 6.0 Mini autograd engine (learning step)

**Revised 2026-12-10:** the owner does this as a guided notebook
(`notebooks/00-micrograd.ipynb`, a scalar engine following Karpathy's
micrograd lecture) rather than a full tensor engine. The owner's role on
the rest of the project is lead engineer: understanding, reviewing and
directing each component, with every model explained before it is built.
The original description below is kept for reference.

NumPy, scalar and then small tensor operations, with backward pass. Done when:
gradients match finite differences and PyTorch on a test suite, and it
trains a small MLP on a toy problem. Not used in later phases; it exists
to learn how backprop works.

### 6.1 Models (all PyTorch, owner-designed)
Each model has a written baseline to beat (simple heuristic or
average) and is evaluated on **held-out races**, never random held-out
laps.

1. **Lap time / tyre degradation.** Structured model:
   `lap_time = base(car, driver, track, era) + fuel_effect(fuel_remaining)
   + deg(compound, tyre_age, track_temp) + traffic_penalty(gap_ahead) + noise`.
   Pace mode is absent in v1. The structure must allow a `pace_mode`
   term to be added in phase 6 without redesigning the model.
   Components with physical meaning are separate learned terms (not one
   black box) so they can be inspected and used by the simulator. Outputs a
   distribution (mean + spread), not a point estimate. Covers dry
   compounds and intermediates/wets; wet data is sparse, so the builder
   should use stronger priors there.
2. **Pit loss.** Per-track distribution of total time lost for a stop
   (pit lane + stationary), and separately under SC/VSC.
3. **Overtaking.** Probability that the following car passes within a lap,
   given gap, pace delta, tyre compound/age delta, DRS/overtake-mode
   availability, track overtaking difficulty and the two cars' strength
   profiles. Labels are on-track position changes (pit-induced changes
   removed). Also models the defending car's time loss.
4. **Safety car / VSC.** Per-lap hazard of SC, VSC, and red flag by
   track, lap, weather and incidents so far, plus a duration distribution.
5. **Rival pit policy (approach C).** Probability that a car pits on this
   lap and with which compound, given its state and the race state. Used
   to drive the other 19 cars in the simulator.
6. **Weather.** Historical weather is used as observed, up to the current
   lap. For the future, the engine gets a **forecast**: actual future
   conditions with noise and lead-time-dependent uncertainty added, so it
   is never a perfect oracle. *(Builder sets the noise model; it must be
   documented and configurable.)*

### 6.2 Race simulator
- Lap-by-lap, stochastic, all 20 cars. Per-lap events: lap times from
  model 1, overtakes from model 3, SC/VSC from model 4, rival pits from
  model 5, pit time from model 2.
- **State:** order, gaps, per-car compound/tyre age/compounds used/stops,
  fuel estimate, track status, weather, laps remaining (pace mode is
  added in phase 6).
- **Rules enforced:** the two-dry-compounds rule in dry races, pit lane
  closed periods, SC bunching and no overtaking under SC/VSC, lapped
  cars, and DNF probability (simple per-lap hazard).
- **Controllable car(s):** any car can be controlled by an external
  policy (search engine, RL agent, or "replay what the real team did").
- **Seeded and reproducible:** the same seed gives the same race. It must
  support **common random numbers**, so two strategies are compared under
  the same random events.
- **Implementation (decided): Rust core** (`crates/boxbox-sim`), called
  from Python through PyO3. Rollouts run in parallel across CPU cores
  (e.g. rayon) and release the Python GIL.
- **Models inside Rust:** the simulator cannot call PyTorch every lap.
  Each learned model therefore has an **export format**: its parameters
  (structured coefficients and small MLP weights) are written to a file,
  and Rust evaluates the forward pass natively. This puts a constraint on
  §6.1: models used by the simulator must stay small and exportable (no
  arbitrary PyTorch graphs). A **parity test** checks that Rust and
  PyTorch outputs for each exported model match within tolerance.
- **Reference implementation:** a deliberately simple, slow Python
  simulator with the same rules is written first and kept as a test
  oracle. Given the same seed and inputs, the Rust and Python sims must
  produce statistically matching results. *(My call: this catches rule
  bugs in Rust, and writing it first is the fastest way to get the rules
  right.)*
- **Performance target:** one full race simulation in ≤ 5 ms on CPU
  (vectorised over many rollouts), so a decision with ~1,000 rollouts
  per candidate × ~10 candidates takes a few seconds.
- **Validation gate:** before any strategy results count, simulate each
  held-out race from the real start with real decisions replayed.
  Compare distributions with reality: finishing order (rank correlation),
  stint lengths, number of on-track overtakes, lap-time distribution, and
  SC frequency. Thresholds are set by the builder and recorded.

### 6.3 Strategy engine (search)
- At each decision point (every lap, or on events such as SC, rain or
  a rival pitting): enumerate candidate actions, e.g. stay out / pit for
  {S, M, H, I, W}. Pace mode {push, manage, defend} multiplies this set
  in phase 6.
- For each candidate, run N rollouts to the flag. The controlled car
  follows the candidate now, then a **default plan** for the rest of
  the race (a small pit-window optimiser over remaining stints); rivals
  follow model 5.
- Choose by expected points, and show expected position, its spread, and
  the key probabilities (undercut success, chance of being passed).
- Later upgrade, at the builder's discretion: MCTS instead of
  one-step-then-default-plan.

### 6.4 Backtest harness
- **Splits:** models are trained only on races strictly before the test
  race (walk-forward). There are two test sets, reported separately by
  era: the last 8 races of 2025 and the second half of 2026. There is no
  separate "excluded" hold-out. *(My call: walk-forward alone prevents
  leakage, and keeping 2025 in training for 2026 preserves scarce data.)*
- **Who controls what:** in a trial, one driver is controlled. The other
  19 cars follow the rival model (model 5) in **both** arms, so they react
  to the controlled car's strategy in the same way. The two arms are
  "engine policy" and "real team decisions replayed", with the same seed.
  *(My call: replaying rivals' real decisions would let the engine's
  undercuts go uncovered and inflate the gains.)*
- **What one trial is:** the trial starts from the real race state at the
  first lap after the opening lap with green-flag running. The controlled
  car follows its arm's policy until the flag. The engine re-decides only
  at **decision points**: every 5 laps, and immediately on SC/VSC, a
  weather change, or a car within 3 places pitting. Each driver in a
  test race is evaluated in turn (teammates are not jointly controlled).
  Searches inside the outer simulation use fewer rollouts (≈200 per
  candidate). *(My call: this keeps a full test set to an overnight CPU
  run.)*
- **Counterfactual gain (in-sim):** per trial, the difference in expected
  finishing position and points between the arms over M outer seeds.
  Report mean positions gained, mean points gained, % of trials improved,
  and per-driver breakdowns.
- **Scope fallback:** if wet races or the 2026 era can't pass the
  simulator validation gate, they're reported as "out of scope /
  low-confidence" and phase 4 ships on the cases that pass. A failing
  subset never blocks the milestone. *(My call, per the "never
  finishing" anti-goal.)*
- **Reality checks (outside the sim):** for real decisions that clearly
  worked or failed (successful undercuts, SC stops, wrong tyre in rain),
  record whether the engine recommended the same call at that moment.
- Results go into a generated report (Markdown/HTML with charts) — the
  resume artefact.

### 6.5 RL agent (approach B)
- The simulator wrapped as an environment (reset/step, observation and
  action spaces mirroring §6.3). PPO implemented by the owner in PyTorch.
- Trained on simulated races from training-split tracks/seasons only.
- **Head-to-head:** the same backtest as §6.4, with the RL agent, the
  search engine and the real team decisions compared under common random
  numbers.
- Guard against sim exploitation: also evaluate on a deliberately
  perturbed simulator (e.g. degradation ±20%). An agent that collapses
  there is overfit to simulator flaws.

### 6.6 Replay viewer
- Choose a race, then scrub or play laps.
- **Main view: the time-based race circle (decided).** Every track becomes
  one circle where **arc length is proportional to time**: each part of the
  lap gets a slice of the circle equal to its share of a reference lap time
  for that race. The full circle is one reference lap, so angular distance
  between cars reads directly as their time gap.
  - Reference lap: the median clean green-flag lap of the race, computed
    from data available up to the current lap (no future data).
    *(My call.)*
  - A car's angle is its distance along the lap, mapped through the
    reference lap's cumulative-time curve.
  - On the circle: start/finish line, corner ticks (T1…Tn), arc segments
    coloured by type (slow corner / fast corner / straight / traction
    zone), DRS or overtake-mode zones, and the pit lane drawn as an inner
    arc from pit entry to pit exit angle.
  - Cars are dots coloured by team, with a ring in the tyre-compound colour.
    Lapped cars carry a "−1L" style tag.
  - **Prediction overlays:** for the selected car, a "pit now" ghost at the
    predicted rejoin angle (pit-loss time behind), with a shaded band
    spanning the best-to-worst case; the engine's recommended plan shown
    as upcoming pit markers; undercut/overcut targets highlighted.
  - The real track outline is shown as a small inset with the same car
    positions, for orientation. *(My call.)*
- Timing tower (gaps, tyres, stops); track status and weather strip;
  per-car strength profile on hover, drawn on the circle's segments.
- "Strategy" panel for a selected car: the engine's recommendation at
  this lap, candidate table (expected points/position, spread), and the
  key probabilities. The panel also shows the RL agent's choice once it
  exists.
- Recommendations for a race can be precomputed by the backtest and
  served as files, so the viewer stays snappy.

## 7. Architecture

```
boxbox/
  pyproject.toml           # maturin-built mixed Python/Rust project
  crates/boxbox-sim/       # Rust simulator core + PyO3 bindings
  src/boxbox/
    data/        # OpenF1 ingest, cleaning, Parquet store, track layout
    features/    # mini-sectors, strength profiles, lap flags
    autograd/    # phase 0 learning engine (standalone)
    models/      # laptime, pitloss, overtake, safetycar, rivalpit, weather
    sim/         # Python reference sim, model export, Rust bindings wrapper
    engine/      # candidate generation, Monte Carlo search, default plan
    backtest/    # walk-forward splits, counterfactual runner, report
    rl/          # env wrapper, PPO, training scripts
    api/         # FastAPI: races, replay frames, recommendations
  web/           # React + TS viewer
  tests/
  docs/
```

Dependency direction: `data → features → models → sim → engine/rl →
backtest → api`. The simulator depends on model *interfaces*, not
implementations, so a trivial heuristic model can stand in for any
learned one. This lets the simulator be built and tested before the
models are good.

## 8. Phases (build order)

Each phase ends with something demonstrable.

0. **Autograd engine.** Gradient checks pass; trains a toy MLP.
1. **Data + replay viewer.** Any 2023–2026 race replays in the browser
   on the time-based circle (plus inset map), with timing tower, tyres,
   status and weather. No AI yet.
2. **Models.** Each model beats its baseline on held-out races; strength
   profiles visible in the viewer.
3. **Simulator + search.** Python reference sim → Rust sim with parity
   tests and the performance target met → search engine. The simulator
   passes the validation gate, and engine recommendations appear in the
   viewer.
4. **Backtest + report.** Counterfactual gains on the test set, with
   the reality-check table. *This is the first resume-ready milestone.*
5. **RL agent.** PPO agent, head-to-head report, perturbed-sim robustness.
6. **Pace modes.** A hidden-variable model (e.g. a hidden Markov model or
   a mixture model fitted with EM) infers push/manage/defend per lap from
   lap-time and telemetry patterns. Then a `pace_mode` term in the lap
   time and overtaking models, pace actions in the engine and the RL
   agent, and a re-run backtest comparing pit+tyre only against pit+tyre+pace.

## 9. Testing

- pytest throughout. Unit tests for rule enforcement (two-compound rule,
  SC bunching, lapped cars), simulator determinism under a seed, and
  common-random-numbers correctness.
- **Leakage tests:** an automated check that no model used for a test
  race saw that race or later ones.
- Model tests compare against recorded baselines, so regressions show up.
- Autograd: gradient checks against finite differences and PyTorch.

## 10. Left to the builder

- Exact model architectures, loss functions and hyperparameters, within
  the §6.1 structure.
- Mini-sector count and corner classification thresholds.
- Simulator validation thresholds (recorded with justification).
- Forecast noise model for weather.
- Candidate action set granularity and rollout counts, within the §6.2
  performance target.
- Report format and charts.
- Viewer visual design.
