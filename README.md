# boxbox

Race-strategy tooling: Python plus a Rust simulator crate (PyO3 / maturin).

## Prerequisites

- **Rust**, via [rustup](https://rustup.rs) with the MSVC toolchain. On Windows that needs the Visual
  Studio Build Tools with the "Desktop development with C++" workload. `uv sync` builds the Rust
  extension, so it fails without this.
- **Node** 26 or newer (developed on v26.14.0) for the viewer in `web/`.
- **uv** (installed below).
- **Graphviz** binaries on `PATH` (`winget install Graphviz.Graphviz`), only for the `notebooks` group.

## Setup

```bash
winget install --id astral-sh.uv -e
uv python install 3.12
uv sync
uv run maturin develop --uv
uv run pytest -v
```

After changing Rust: `uv run maturin develop --uv`

## Data

Race data comes from [OpenF1](https://openf1.org) (free, no account; seasons 2023-2026) and is stored per race as Parquet under `data/store` (override with `BOXBOX_DATA`).

```bash
uv run boxbox ingest --season 2024 --round 5
uv run boxbox ingest --season 2023-2026
```

API responses are cached in `data/openf1_cache` (always run from the repo root so the cache is reused).
OpenF1 rate-limits aggressively: a race takes about 11 minutes from a cold cache, then seconds when re-run.

Derive the replay artifacts (flagged laps, track layout, reference laps, frames) from the raw store:

```bash
uv run boxbox build --season 2024 --round 5
uv run boxbox build --all
```

### Full backfill (2023-2026, overnight)

```bash
uv run boxbox ingest --season 2023-2026 && uv run boxbox build --all
```

That is roughly 90 races at about 11 minutes each, so around 16 hours. It is resumable: a race is only
considered ingested once its `meta.json` is written, and `ingest` skips any race that has one, so after an
interruption (or a failed race, which is printed as `SKIP season/round: reason` and left without
`meta.json`) re-running the same command carries on with what is missing. Use `--force` to re-ingest a
race from the cache after a transform change. Record the final `SKIP` list here once the backfill has run.

### Data quality

Some OpenF1 races are broken at the source. `ingest` and `build` refuse a race whose location feed froze
while the cars were still moving (more than 10 % of samples above 100 km/h with an unchanged position),
printing `SKIP season/round: DefectiveTelemetry: ...`. Details, evidence and how to investigate a
suspect race: [docs/data-quality.md](docs/data-quality.md). How the pit lane is detected and why its
thresholds are what they are: [docs/pit-lane-detection.md](docs/pit-lane-detection.md).

Known skipped races (91 of 92 ingested races are kept):

| Race | Reason |
|---|---|
| 2026 round 13 (Hungarian GP) | Location feed dead from about 22 minutes in, speed channel degraded from about lap 10. |

Races ingested and checked so far: 2024 round 1 (Bahrain, dry), 2024 round 21 (Sao Paulo, wet with a
red flag) and 2026 round 1 (Australia, 2026 regulations). The `network` tests
(`uv run pytest -m network`) use `data/openf1_cache`, so they are fast after the first run.

## Models (Phase 2, in progress)

**Progress of every model, iteration by iteration (what changed, why, effect):
[docs/model-progress.md](docs/model-progress.md).**

The lap-time / tyre-degradation model, its walk-forward evaluation and the baselines it must beat live in
`src/boxbox/models/`. What it scores, what it cannot do yet and what was tried:
[docs/laptime-model.md](docs/laptime-model.md). Design: [docs/specs/2026-12-13-laptime-model-design.md](docs/specs/2026-12-13-laptime-model-design.md).

```bash
uv run python -m boxbox.models.report --mode fixed   # about 3.5 min
```

The pit-loss model (time a stop costs per track and track status, with in-race calibration):
[docs/pitloss-model.md](docs/pitloss-model.md). Design: [docs/specs/2026-12-16-pitloss-model-design.md](docs/specs/2026-12-16-pitloss-model-design.md).

```bash
uv run python -m boxbox.models.pitloss_report --mode walk   # about 3 min
```

The safety car / VSC model (per-lap chance of an SC, VSC or red flag, durations, escalation):
[docs/safetycar-model.md](docs/safetycar-model.md). Design: [docs/specs/2026-12-16-safetycar-model-design.md](docs/specs/2026-12-16-safetycar-model-design.md).

```bash
uv run python -m boxbox.models.safetycar_report --mode walk   # about 2 min
```

After upgrading from a store ingested before this fix, run `uv run boxbox refresh-status --season 2026` once:
2026 VSC periods used to be stored as green.

## Viewer

```bash
npm --prefix web install
npm --prefix web run dev
```

The viewer expects the API at http://127.0.0.1:8000 and is served from
http://localhost:5173 or http://127.0.0.1:5173. For real data, build the races first, then start the
API and the viewer in two shells:

```bash
uv run boxbox serve          # API at http://127.0.0.1:8000
npm --prefix web run dev     # viewer at http://localhost:5173
```

### Using the viewer

- The status bar shows the race picker, the flag at the playhead (filled with the flag colour when not green),
  the lap, the weather and a **Legend** toggle that explains every colour.
- Click a driver in the timing tower, or a car on the circle or map, to focus on them: other cars fade, the
  cars ahead and behind show their gaps, and a driver card appears. Click the driver again or press Esc to clear.
- The race control feed under the tower shows the last 5 messages.

| Key | Action |
|---|---|
| Space | Play / pause |
| ← / → | Back / forward 10 s |
| Shift+← / Shift+→ | Previous / next lap |
| 1–5 | Speed 1x, 2x, 4x, 8x, 16x |
| Esc | Clear driver focus |

Playback bounds come from `frames_t0` and `frames_t1` on the race detail endpoint
(`/api/races/{season}/{round}`): the first and last frame times of the built race.

### Manual check with the synthetic race

```bash
# 1. build a synthetic store (repo-relative, git-ignored under data/)
uv run python -c "
import sys, os; sys.path.insert(0, '.')
from pathlib import Path
from tests.fixtures.synthetic_race import make_synthetic_race
from boxbox.replay.build import build_race
root = Path('data/synth'); root.mkdir(parents=True, exist_ok=True)
k = make_synthetic_race(root); os.environ['BOXBOX_DATA'] = str(root); build_race(k)"
# 2. serve it (Git Bash)
BOXBOX_DATA=data/synth uv run boxbox serve
# 3. in another shell
npm --prefix web run dev
```

In PowerShell, step 2 is:

```powershell
$env:BOXBOX_DATA="data/synth"; uv run boxbox serve
```

Open the viewer and check:

- Play, pause, the 1/2/4/8/16x buttons and dragging the timeline all work.
- A red band appears on the timeline; during it the cars freeze.
- CCC disappears from the circle and shows `OUT` in the tower.
- BBB carries a `-1L` tag.
- The pit dot moves on the inner arc.
- Clicking a tower row labels that car (otherwise only the top 3 are labelled).
- The inset map shows the track outline with moving car dots.
