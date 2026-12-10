# boxbox

Race-strategy tooling: Python plus a Rust simulator crate (PyO3 / maturin).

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

Races ingested and checked so far: 2024 round 1 (Bahrain, dry), 2024 round 21 (Sao Paulo, wet with a
red flag) and 2026 round 1 (Australia, 2026 regulations). The `network` tests
(`uv run pytest -m network`) use `data/openf1_cache`, so they are fast after the first run.

## Viewer

```bash
npm --prefix web install
npm --prefix web run dev
```

The viewer expects the API at http://127.0.0.1:8000 and is served from
http://localhost:5173 or http://127.0.0.1:5173.

Playback bounds: `t0` is the first frame time of the `[0, 120]` s frames window, `t1` the end of
the last track-status span from `/timeline`.

### Manual check with the synthetic race

```bash
# 1. build a synthetic store
uv run python -c "
import sys, os; sys.path.insert(0, '.')
from pathlib import Path
from tests.fixtures.synthetic_race import make_synthetic_race
from boxbox.replay.build import build_race
root = Path('/tmp/boxbox-synth'); root.mkdir(exist_ok=True)
k = make_synthetic_race(root); os.environ['BOXBOX_DATA'] = str(root); build_race(k)"
# 2. serve it
BOXBOX_DATA=/tmp/boxbox-synth uv run uvicorn --factory boxbox.api.app:create_app
# 3. in another shell
npm --prefix web run dev
```

Open the viewer and check:

- Play, pause, the 1/2/4/8/16x buttons and dragging the timeline all work.
- A red band appears on the timeline; during it the cars freeze.
- CCC disappears from the circle and shows `OUT` in the tower.
- BBB carries a `-1L` tag.
- The pit dot moves on the inner arc.
- Clicking a tower row labels that car (otherwise only the top 3 are labelled).
- The inset map shows the track outline with moving car dots.
