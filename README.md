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

API responses are cached in `data/openf1_cache`.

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
