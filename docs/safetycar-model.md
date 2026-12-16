# Safety car / VSC model: what was built, what it scores, what it cannot do

Phase 2, model 4 (spec §6.1): the per-lap chance that an SC, a VSC or a red flag starts, how long it lasts,
and whether it escalates.

- Design: [specs/2026-12-16-safetycar-model-design.md](specs/2026-12-16-safetycar-model-design.md)
- Plan: [plans/2026-12-16-safetycar-model.md](plans/2026-12-16-safetycar-model.md)
- Code: `src/boxbox/models/safetycar.py`, `safetycar_eval.py`, `safetycar_report.py`

## Reproduce

```bash
uv run boxbox refresh-status --season 2026                 # once: the 2026 VSC data fix (below)
uv run python -m boxbox.models.safetycar_report --mode walk  # about 2 min; also --mode fixed
```

Per-lap predictions for every set are in `docs/results/safetycar-{walk,fixed}.csv`.

## First, a data bug: 2026 had no VSCs

2026 race control writes "VSC DEPLOYED / VSC ENDING". 2023-2025 wrote "VIRTUAL SAFETY CAR DEPLOYED / ENDING",
and `track_status_frame` only knew the long form. So **all 27 VSC periods of 2026 were stored as green**: in
the track status, in every lap's status codes and in the replay.

- **The fix:** both wordings are accepted (`transform.py`).
- **The repair:** `boxbox refresh-status` re-reads race control for stored races and rebuilds track status,
  lap codes and the replay. It does not re-download telemetry.
  - It changed exactly the 15 races of 2026 that have VSC messages.
  - A dry run over all 70 races of 2023-2025 reproduced them exactly.
  - All 27 VSCs now last 24-325 s and end with TRACK CLEAR (or an SC).
- **Knock-on effects** on the merged models are logged in [model-progress.md](model-progress.md):
  - Pit loss: 2026 VSC stops had counted as green. The mislabelled VSC also made the transition rule hide
    green stops that met a VSC. Those are now marked "mixed" and never trained on.
  - Lap time: re-run on the corrected data.

## Events

- A **period** is a run of track status 4 (SC), 6/7 (VSC) or 5 (red).
- Periods less than 5 s apart form a **chain**. Only the first period of a chain is a new event; the rest are
  escalations.
- A lap is **at risk** if no period is running at the leader's lap start, or a new chain starts on it.
- Nothing from the chequered flag on counts. Australia 2023 shows a red flag after the finish (track closed).
  The first run counted it as a race event; the final review caught it, and it is fixed.

Counts over the 91 races:

- 5 214 at-risk laps.
- 118 new events: 55 SC, 59 VSC, 4 red.
- 10 escalations: 5 SC → red, 4 VSC → SC, 1 VSC → red.

## The model

For at-risk lap *L* at track *t*, kinds SC and VSC:

```
log λ_k = a_k + d_k·[2026] + b_k·[L = 1] + g·[L ∈ {2,3}] + r·[1-3 laps after a period ended] + w·[wet] + u_t
```

- The lap-1 and era terms are per kind. The others, and the track effect `u_t ~ N(0, τ²)`, are shared.
- Red flags have their own `a_red + b_red·[L = 1]`.
- The model is a penalised Poisson regression with prior sd 1 on all multipliers, fitted by Newton's method.
- τ is chosen by empirical Bayes, maximising a Laplace marginal likelihood over a grid.
- An unseen track gets the multiplier `exp(τ²/2)`.
- Escalation probabilities use Beta(1, 1). Durations are pooled tables: SC laps 1-8, VSC and red in seconds.
- Everything exports through `to_dict()` / `from_dict()` for the Rust simulator.

**Fit on all 71 non-test races.** Multipliers on the per-lap rate:

| Term | Multiplier |
|---|---|
| Lap 1, SC | 13.3 |
| Lap 1, VSC | 1.9 |
| Laps 2-3 | 1.98 |
| Restart window | 1.47 |
| Wet (any car on inters or wets) | 2.25 |
| 2026, VSC | 3.38 |
| 2026, SC | 0.93 |
| Lap 1, red | 10.6 |

Other fitted values from the same fit:

- Base rates per at-risk lap: SC 0.8 %, VSC 0.7 %, red 0.1 %.
- τ = 0.2, a modest track effect. The highest track is Australia (+0.21), the lowest Monaco and Hungary (−0.12).
- P(SC escalates) = 0.12, P(VSC escalates) = 0.12.
- SC length: 1 lap 9 %, 2 laps 24 %, 3 laps 28 %, 4 laps 18 %, 5 laps 13 %, 6+ laps 9 %.

## Results (2026-12-16)

Walk-forward: one fit per test race, trained only on earlier races. Every at-risk lap is scored one step ahead.
Log loss is per at-risk lap over the outcomes none / SC / VSC / red; lower is better.

- B1 and B2 add 5 laps at the B0 rate to each of their cells, so a kind never seen in a cell (e.g. a VSC on
  lap 1) does not get probability 0 and infinite log loss.
- Numbers are from run 2, after the post-finish red flag fix. Run 1 differed by at most 0.0005 per lap, with the
  same ordering.

| Set | Model | B1 (lap-1 split) | B0 (constant) | B2 (per track) |
|---|---|---|---|---|
| **Test 2025 R17-24** (8 events) | **0.0929** | 0.0976 | 0.1019 | 0.1062 |
| **Test 2026 R14-25** (20 events) | **0.1571** | 0.1597 | 0.1568 | 0.1717 |
| Dev 2025 R9-16 | **0.1329** | 0.1348 | 0.1439 | 0.1622 |
| Extra 2024 R1-2025 R16 (40 races) | **0.1077** | 0.1085 | 0.1144 | 0.1301 |

**Race-block bootstrap**, model − B1, mean per-lap log loss with 90 % interval:

| Set | Difference | 90 % interval |
|---|---|---|
| Test 2025 | −0.0047 | [−0.0105, +0.0004] |
| Test 2026 | −0.0027 | [−0.0109, +0.0059] |
| Extra fold | −0.0008 | [−0.0046, +0.0028] |

- The model has the lowest log loss on every set except 2026, where B0 ties it (+0.0003).
- Every interval for model − B1 contains zero. **The test sets are too small to prove the model is better
  than B1**; they show it is not worse.
- Against B0 the model is significantly better on 2025 and on the extra fold. Against B2 it is better on
  every point estimate; the 2026 interval against B2 contains 0 ([−0.033, +0.001]).
- **Brier score** tells the same story, except in 2026, where the model (0.0590) equals B1 and is slightly
  worse than B0 (0.0581).
- **Fixed-cutoff mode**, one fit on everything before each test set, gives the same picture: 0.0932 against
  B1's 0.0976 on 2025, and 0.1568 against 0.1603 on 2026.

**Counts:** expected against observed, with the model's 90 % interval.

| Set | SC expected (interval) | SC observed | VSC expected (interval) | VSC observed |
|---|---|---|---|---|
| Test 2025 | 4.6 (1-8) | 3 | 3.2 (1-6) | 5 |
| Test 2026 | 7.3 (3-12) | 7 | 16.8 (10-24) | 13 |

The baselines expected about 7 VSCs in 2026 R14-25, against 13 observed, which is outside their interval
(3-12). They pool over eras and so miss the 2026 VSC change. The model has it.

### Gate from the design doc

| Gate | Result |
|---|---|
| 1. Walk-forward log loss ≤ B1 on both test sets | **Met** on point estimates (0.0929 vs 0.0976; 0.1571 vs 0.1597). The bootstrap intervals contain 0. |
| 2. Observed SC and VSC counts inside the model's 90 % interval | **Met** for SC and VSC on both test sets. |
| 3. Lap 1, laps 2-3, restart, wet > 1; 2026 VSC > 1 | **Met** (13.3 / 1.98 / 1.47 / 2.25 / 3.38). |
| 4. `to_dict` / `from_dict` round trip | **Met** (test). |

## Findings

1. **Starts and restarts are where it happens.**
   - Lap 1 carries 13× the base SC rate, and laps 2-3 about 2×.
   - The first three laps after a restart carry about 1.5× (2.4× raw; part of the raw effect belongs to the
     track and weather terms).
   - The count of earlier incidents adds nothing beyond that window.
2. **2026 changed VSC use, not SC use.** VSC rates are 3.4× the 2023-2025 level; SC rates are unchanged (0.93).
   The extra VSCs are short (median 117 s).
3. **Wet laps double the rate** (2.25×).
4. **Track matters a little.** τ = 0.2 is about ±20 % between typical tracks. A per-track rate alone (B2) is
   worse than ignoring track: about 4.6 events per track is far too few to estimate a track's own rate.
5. **Race phase after lap 3 is flat** within noise, so it is not modelled.
6. **Early walk-forward fits are unstable.** With few training races (the start of the extra fold), the
   restart multiplier ranged 0.78-2.03 and wet 1.01-2.52. From mid-2024 on they settle. The 2025 test fits have
   no 2026 data, so `d_vsc` is held at its prior (1.0).

## Known limits

- **The test sets are small** (8 and 20 events). The ordering against B1 is consistent on every set but not
  significant on any.
- **The count intervals ignore parameter uncertainty.** They come from per-lap draws given the fitted rates,
  so they are somewhat too narrow.
- **The empirical-Bayes τ runs slightly low with few tracks.** On synthetic data with 12 tracks it estimated
  0.1-0.3 against realised spreads of 0.22-0.31.
- **Escalation and duration tables are pooled over eras.** The evidence showed no era difference, but there are
  only 13 SCs in 2026 so far.
- **Red flags are rare** (4 direct events, 6 escalations). Their rate is a rough guide only.
- **Causes are not modelled** (crash vs debris vs weather), nor the link to car retirements, which the
  simulator's DNF hazard handles separately.
