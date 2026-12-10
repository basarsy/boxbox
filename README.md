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
