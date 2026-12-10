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

The viewer expects the API at http://127.0.0.1:8000.
