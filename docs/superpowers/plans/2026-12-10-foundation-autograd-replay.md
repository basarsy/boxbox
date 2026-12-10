# boxbox Foundation: Toolchain, Autograd (Phase 0), Data + Circle Replay (Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A working mixed Python/Rust repo. It includes a hand-built NumPy autograd engine with hand-written SGD/Adam (phase 0), plus an OpenF1 data pipeline and a browser replay of any 2023–2026 race on the time-based race circle (phase 1).

**Architecture:** A maturin "mixed" project. Python package `boxbox` lives in `src/boxbox`, and the Rust crate `crates/boxbox-sim` is exposed to Python as `boxbox._sim`. Phase 1 only proves the Rust bridge works; the real simulator comes in phase 3. Ingest writes per-race Parquet/JSON into a local store. A build step derives flags, the track layout, per-lap reference laps and replay frames. FastAPI serves them, and a Vite React+TS app draws the circle on a canvas.

**Tech Stack:**
- Python: Python 3.12 managed by uv, NumPy, pandas, pyarrow, DuckDB, httpx (OpenF1 client), FastAPI, uvicorn, pytest; PyTorch is used only as a test oracle in phase 0.
- Rust: Rust 1.100, PyO3, maturin.
- Web: Node 26, Vite, React, TypeScript, Vitest.

**Spec:** `docs/superpowers/specs/2026-12-10-boxbox-design.md`

## Global Constraints

- Python 3.12. The simulator crate is Rust via PyO3 + maturin; the viewer is React + TypeScript.
- Data sources: OpenF1 (api.openf1.org) and the MultiViewer circuit API only; no HTML scraping (FastF1 dropped: needs a paid F1TV subscription since v3.10). Storage is local Parquet (+ JSON for layouts), queryable with DuckDB. No database server.
- Seasons 2023–2026 (OpenF1 coverage); every lap row carries `era`: `"2026"` for season 2026, otherwise `"2022_2025"`.
- From-scratch line: `boxbox.autograd` uses NumPy only (PyTorch may appear **only in its tests** as an oracle). No scikit-learn / LightGBM / XGBoost / ready-made RL libraries anywhere.
- Circle mapping: **arc length is proportional to time.** The full circle is one reference lap. The reference lap for lap k uses only laps < k (no future data).
- Lap cleaning **flags** laps; it never deletes them.
- Network-dependent tests are marked `@pytest.mark.network` and excluded by default.
- Commits are authored by the repo owner only. Commit messages and files never mention AI tools or assistants. No co-author trailers.
- The project name is `boxbox`; "F1" is not used in package/module names.

## Review Focus

1. **Start of race, before any clean lap exists.** For laps 1–2 the reference lap falls back to the qualifying pole lap × 1.08, so the circle still renders (test in Task 7).
2. **Red-flag suspension.** Cars must stay where they stopped and not be interpolated across the gap. The timeline shows the red flag (tests in Task 8 and Task 11).
3. **Retirements (DNF).** The car leaves the circle after its last data, and the tower shows `OUT` (tests in Task 8 and Task 9).
4. **Missing or partial telemetry for a driver/lap.** Frames hold the last known position for ≤2 s gaps, then mark the car `stale`, without crashing or jumping (test in Task 8).
5. **Crossing start/finish.** Interpolating from 359° to 1° must go forward 2°, not backwards 358°; lapped cars carry the correct `-1L` tag across the line (tests in Task 8 and Task 10).

---

## File Structure

```
boxbox/
  pyproject.toml                 # maturin backend, deps, pytest config, console script
  .gitignore                     # data/, .venv/, target/, node_modules/, web/dist/
  README.md                      # setup + run commands
  crates/boxbox-sim/Cargo.toml
  crates/boxbox-sim/src/lib.rs   # PyO3 module `_sim` (phase 1: version() only)
  src/boxbox/__init__.py
  src/boxbox/cli.py              # `boxbox ingest`, `boxbox build`, `boxbox serve`
  src/boxbox/autograd/tensor.py  # Tensor + ops + backward
  src/boxbox/autograd/gradcheck.py
  src/boxbox/autograd/nn.py      # Module, Linear, MLP, mse_loss
  src/boxbox/autograd/optim.py   # SGD, Adam
  src/boxbox/data/era.py
  src/boxbox/data/store.py       # race dirs, read/write tables, list races
  src/boxbox/data/transform.py   # pure OpenF1 → boxbox table transforms
  src/boxbox/data/ingest.py      # OpenF1 session loading (network); data/openf1.py = HTTP client
  src/boxbox/features/lap_flags.py
  src/boxbox/features/track_layout.py
  src/boxbox/features/circle.py  # ReferenceLap, angle mapping
  src/boxbox/replay/frames.py
  src/boxbox/replay/build.py     # build_race(): flags, layout, refs, frames → store
  src/boxbox/api/app.py
  tests/...                      # mirrors src; tests/fixtures/synthetic_race.py
  web/                           # Vite React TS app
    src/api.ts
    src/circle/geometry.ts
    src/circle/interpolate.ts
    src/components/RaceCircle.tsx
    src/components/TimingTower.tsx
    src/components/TimelineBar.tsx
    src/components/InsetMap.tsx
    src/playback/usePlayback.ts
    src/App.tsx
```

Store layout (root from env `BOXBOX_DATA`, default `./data/store`):
`{root}/{season}/{round:02d}/` containing `laps.parquet`, `telemetry.parquet`, `track_status.parquet`, `weather.parquet`, `race_control.parquet`, `results.parquet`, `quali_ref.parquet`, `meta.json`. After build it also contains `laps_flagged.parquet`, `layout.json`, `refs.parquet`, `frames.parquet`.

---

### Task 1: Toolchain and mixed Python/Rust scaffold

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `README.md`, `crates/boxbox-sim/Cargo.toml`, `crates/boxbox-sim/src/lib.rs`, `src/boxbox/__init__.py`, `tests/test_bridge.py`

**Interfaces:**
- Produces: `boxbox._sim.version() -> str` (returns the crate version, e.g. `"0.1.0"`); `boxbox.__version__: str`.

- [ ] **Step 1: Install uv and Python 3.12**

Run: `winget install --id astral-sh.uv -e` then, in a new shell, `uv python install 3.12`
Expected: `uv python list --only-installed` shows a 3.12.x entry.

- [ ] **Step 2: Write `pyproject.toml`**

- Build backend: `maturin>=1.7`. `[tool.maturin]`: `python-source = "src"`, `module-name = "boxbox._sim"`, `manifest-path = "crates/boxbox-sim/Cargo.toml"`, `features = ["pyo3/extension-module"]`.
- `requires-python = ">=3.12,<3.13"`.
- Dependencies: numpy, pandas, pyarrow, duckdb, fastf1, fastapi, uvicorn.
- Dev group: pytest, torch, httpx, ruff, maturin.
- `[project.scripts] boxbox = "boxbox.cli:main"`.
- pytest: `addopts = "-m 'not network'"`, `markers = ["network: needs internet (OpenF1)"]`, `testpaths = ["tests"]`.

- [ ] **Step 3: Write the Rust crate.** `Cargo.toml`: `crate-type = ["cdylib"]`, `pyo3` with `abi3-py312`. `lib.rs`: `#[pymodule] fn _sim` exporting `version()` = `env!("CARGO_PKG_VERSION")`.

- [ ] **Step 4: Write the failing test** `tests/test_bridge.py`

```python
def test_rust_bridge_reports_version():
    from boxbox import _sim
    assert _sim.version() == "0.1.0"
```

- [ ] **Step 5: Build and run**

Run: `uv sync` then `uv run maturin develop --uv` then `uv run pytest -v`
Expected: `test_rust_bridge_reports_version PASSED`.

- [ ] **Step 6: README.** Setup (Step 1, Step 5 commands) and "after changing Rust: `uv run maturin develop --uv`". `.gitignore` as in File Structure.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "chore: scaffold mixed Python/Rust project"
```

---

> **Decision (2026-12-10): Tasks 2–3 are replaced** by the owner's guided learning notebook `notebooks/00-micrograd.ipynb` (a scalar autograd engine and a tiny neural net, following Karpathy's micrograd lecture). They are kept below for reference only and are **not executed**. Task 1 must add a `notebooks` dependency group (`ipykernel`, `matplotlib`, `graphviz`) so `uv sync` keeps the notebook environment working. Graphviz itself is installed system-wide, with `C:\Program Files\Graphviz\bin` on the user PATH.

### Task 2: Autograd tensor core (phase 0), not executed, see decision above

**Files:**
- Create: `src/boxbox/autograd/__init__.py`, `src/boxbox/autograd/tensor.py`, `src/boxbox/autograd/gradcheck.py`
- Test: `tests/autograd/test_tensor.py`

**Interfaces:**
- Produces:
  - `Tensor(data, requires_grad: bool = False)`: `.data: np.ndarray` (float64), `.grad: np.ndarray | None`, `.shape`.
  - Ops (each returns a `Tensor`): `+ - * / @`, unary `-`, `** float`, `.sum(axis=None, keepdims=False)`, `.mean(axis=None, keepdims=False)`, `.relu()`, `.tanh()`, `.exp()`, `.log()`, `.reshape(*shape)`, `.T`.
  - `.backward()`: only on a scalar; seeds grad = 1.0, uses a topological order, and accumulates `.grad` (`+=`).
  - Broadcasting is supported; gradients are reduced back to the operand shape by `_unbroadcast(grad, shape) -> np.ndarray`.
  - `numeric_grad(f: Callable[[], Tensor], params: list[Tensor], eps: float = 1e-6) -> list[np.ndarray]` (central differences).

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, torch, pytest
from boxbox.autograd.tensor import Tensor
from boxbox.autograd.gradcheck import numeric_grad

rng = np.random.default_rng(0)

@pytest.mark.parametrize("op", [
    lambda a, b: (a + b).sum(), lambda a, b: (a - b).sum(), lambda a, b: (a * b).sum(),
    lambda a, b: (a / (b * b + 1.0)).sum(), lambda a, b: (a @ b.T).tanh().sum(),
    lambda a, b: (a.relu() * b).mean(), lambda a, b: (a.exp() + (b * b + 1.0).log()).sum(),
    lambda a, b: (a ** 3.0).sum() + b.reshape(12).sum(),
])
def test_ops_match_numeric_gradients(op):
    a = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    b = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    op(a, b).backward()
    na, nb = numeric_grad(lambda: op(a, b), [a, b])
    assert np.allclose(a.grad, na, atol=1e-5) and np.allclose(b.grad, nb, atol=1e-5)

def test_broadcasting_gradient_is_reduced_to_operand_shape():
    a = Tensor(rng.normal(size=(5, 3)), requires_grad=True)
    bias = Tensor(rng.normal(size=(3,)), requires_grad=True)
    ((a + bias) * (a + bias)).sum().backward()
    assert bias.grad.shape == (3,)
    assert np.allclose(bias.grad, (2 * (a.data + bias.data)).sum(axis=0))

def test_reused_node_accumulates_gradient():
    x = Tensor(np.array(3.0), requires_grad=True)
    (x * x + x).backward()
    assert x.grad == pytest.approx(7.0)

def test_composite_matches_pytorch():
    xa, wa = rng.normal(size=(4, 3)), rng.normal(size=(3, 2))
    x, w = Tensor(xa, requires_grad=True), Tensor(wa, requires_grad=True)
    ((x @ w).tanh() ** 2.0).mean().backward()
    xt = torch.tensor(xa, requires_grad=True); wt = torch.tensor(wa, requires_grad=True)
    ((xt @ wt).tanh() ** 2).mean().backward()
    assert np.allclose(w.grad, wt.grad.numpy(), atol=1e-10)
    assert np.allclose(x.grad, xt.grad.numpy(), atol=1e-10)

def test_backward_on_non_scalar_raises():
    with pytest.raises(ValueError):
        Tensor(np.ones(3), requires_grad=True).backward()
```

- [ ] **Step 2: Run to verify they fail.** `uv run pytest tests/autograd -v` → FAIL (ImportError).
- [ ] **Step 3: Implement `tensor.py` and `gradcheck.py`** per Interfaces. Each op stores a closure `_backward` that adds into parent grads. Scalars passed to ops are wrapped as constant Tensors.
- [ ] **Step 4: Run.** `uv run pytest tests/autograd -v` → all PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(autograd): tensor ops with reverse-mode autodiff"`

---

### Task 3: Hand-built layers and optimisers, toy training (phase 0 done)

**Files:**
- Create: `src/boxbox/autograd/nn.py`, `src/boxbox/autograd/optim.py`
- Test: `tests/autograd/test_nn_optim.py`

**Interfaces:**
- Consumes: `Tensor` (Task 2).
- Produces:
  - `Module.parameters() -> list[Tensor]`.
  - `Linear(n_in: int, n_out: int, rng: np.random.Generator)`, with weights initialised U(±1/√n_in); `__call__(x: Tensor) -> Tensor`.
  - `MLP(sizes: list[int], rng)`, with tanh between layers and a linear last layer.
  - `mse_loss(pred: Tensor, target: Tensor) -> Tensor`.
  - `SGD(params, lr: float, momentum: float = 0.0)`.
  - `Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)`, with bias correction as in torch.optim.Adam (no weight decay).
  - Both optimisers provide `.step()` and `.zero_grad()`.

- [ ] **Step 1: Write the failing tests**

```python
def test_adam_matches_torch_for_ten_steps():
    # same quadratic loss sum((w - 3)^2) from identical init w0 = rng.normal(size=5)
    # run 10 steps of our Adam(lr=0.1) and torch.optim.Adam(lr=0.1)
    # assert np.allclose(ours, theirs, atol=1e-8)

def test_sgd_momentum_matches_torch_for_ten_steps():
    # same setup, SGD(lr=0.05, momentum=0.9) vs torch.optim.SGD(lr=0.05, momentum=0.9), atol=1e-10

def test_mlp_learns_sine():
    # rng seed 0; x = 256 points uniform on [-pi, pi]; y = sin(x)
    # MLP([1, 32, 32, 1]), Adam(lr=1e-2), full-batch, 3000 steps
    # assert final mse < 0.01

def test_zero_grad_clears_gradients():
    # after backward + zero_grad, every param.grad is all zeros (or None)
```

(Write the bodies as described in each comment; the assertions and constants are fixed.)

- [ ] **Step 2: Run to verify fail.** `uv run pytest tests/autograd/test_nn_optim.py -v` → FAIL.
- [ ] **Step 3: Implement `nn.py` and `optim.py`** per Interfaces.
- [ ] **Step 4: Run.** → all PASS. `test_mlp_learns_sine` should take under 30 s.
- [ ] **Step 5: Commit** `git commit -m "feat(autograd): layers, SGD and Adam; toy sine fit"`

---

### Task 4: Store, era, and FastF1 transforms + ingest

**Files:**
- Create: `src/boxbox/data/era.py`, `src/boxbox/data/store.py`, `src/boxbox/data/transform.py`, `src/boxbox/data/ingest.py`, `src/boxbox/cli.py`
- Test: `tests/data/test_store.py`, `tests/data/test_transform.py`, `tests/data/test_ingest_network.py`

**Interfaces:**
- Produces:
  - `era_for_season(season: int) -> str`: `"2026"` if season == 2026; `"2022_2025"` for 2022–2025; raises `ValueError` otherwise.
  - `RaceKey(NamedTuple): season: int; round: int`.
  - `store_root() -> Path` (env `BOXBOX_DATA`, default `./data/store`).
  - `race_dir(key) -> Path`.
  - `write_table(key, name: str, df) -> None` and `read_table(key, name: str) -> pd.DataFrame` (Parquet).
  - `write_json(key, name, obj)` and `read_json(key, name)`.
  - `list_races() -> list[RaceKey]`: dirs that contain `meta.json`, sorted.
  - `laps_frame(fastf1_laps: pd.DataFrame, season: int) -> pd.DataFrame`, with columns `driver:str, lap:int, lap_time_s:float|NaN, s1_s, s2_s, s3_s, compound:str, tyre_age:int, stint:int, pit_in:bool, pit_out:bool, track_status:str, position:float, lap_start_t:float, lap_end_t:float, era:str`. Times are session seconds.
  - `telemetry_frame(per_lap: list[tuple[str, int, pd.DataFrame]]) -> pd.DataFrame`, with columns `driver, lap, t, dist_m, x, y, speed, throttle, brake, drs`. `dist_m` is distance from the lap start; `t` is session seconds.
  - `ingest_race(key: RaceKey, force: bool = False) -> RaceKey` (network). It loads session `"R"` with laps, telemetry, weather and messages, plus session `"Q"` for the pole lap's (`dist_m`, `t` from lap start) → `quali_ref`. It writes all raw tables and `meta.json` (`name, total_laps, drivers: [{code, number, team, color}]`).
  - CLI: `boxbox ingest --season 2024 --round 5` and `boxbox ingest --season 2022-2026` (all rounds; skips testing events and sessions FastF1 can't load, logging `SKIP s/r: reason`).
  - FastF1 cache: `data/fastf1_cache`.

- [ ] **Step 1: Write the failing tests**

```python
def test_era_boundaries():
    assert era_for_season(2022) == "2022_2025" and era_for_season(2025) == "2022_2025"
    assert era_for_season(2026) == "2026"
    with pytest.raises(ValueError): era_for_season(2021)

def test_store_round_trip_and_listing(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    k = RaceKey(2024, 5); write_table(k, "laps", pd.DataFrame({"a": [1]})); write_json(k, "meta", {"name": "X"})
    assert read_table(k, "laps")["a"].tolist() == [1]
    assert list_races() == [k]
    assert race_dir(k) == tmp_path / "2024" / "05"

def test_laps_frame_converts_fastf1_columns():
    # build a 2-row DataFrame with FastF1 column names: Driver, LapNumber, LapTime (Timedelta / NaT),
    # Sector1Time.., Compound, TyreLife, Stint, PitInTime (NaT or Timedelta), PitOutTime, TrackStatus ("1", "41"),
    # Position, LapStartTime
    # assert lap_time_s == 92.5, NaT -> NaN, pit_in True only where PitInTime not NaT,
    # lap_end_t == lap_start_t + lap_time_s, era == "2026" for season 2026, track_status kept as str

def test_telemetry_frame_concatenates_with_driver_and_lap():
    # two (driver, lap, df) tuples with SessionTime/Distance/X/Y/Speed/Throttle/Brake/DRS -> 1 frame,
    # dist_m starts at ~0 for each lap, t in seconds

@pytest.mark.network
def test_ingest_real_race(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    k = ingest_race(RaceKey(2024, 1))
    laps = read_table(k, "laps")
    assert laps["driver"].nunique() == 20 and laps["lap"].max() == 57
    assert len(read_table(k, "quali_ref")) > 100
```

- [ ] **Step 2: Run** `uv run pytest tests/data -v` → FAIL.
- [ ] **Step 3: Implement** `era.py`, `store.py`, `transform.py`, then `ingest.py` and `cli.py` (argparse).
- [ ] **Step 4: Run** `uv run pytest tests/data -v` → PASS. Then `uv run pytest tests/data -m network -v` → PASS (downloads about 100 MB the first time).
- [ ] **Step 5: Commit** `git commit -m "feat(data): parquet store, FastF1 transforms and ingest CLI"`

---

### Task 4R: Switch the data source to OpenF1 (supersedes Task 4's FastF1 transforms + ingest)

> **Decision (2026-12-10):** FastF1 3.10 requires a paid F1TV subscription, so the owner chose **OpenF1** (free, no account; seasons 2023–2026). Task 4's `era.py`, `store.py` and its store tests stay as built. Its FastF1 `transform.py`/`ingest.py` are rewritten here. **Every store table keeps the exact schema from Task 4 + rulings R3–R6**, so Tasks 5–12 are unaffected. The only exceptions are the corners source (see `corners_frame`) and the seasons range.

**Files:**
- Create: `src/boxbox/data/openf1.py` (HTTP client: cache, rate limit, retries; also fetches the MultiViewer circuit)
- Rewrite: `src/boxbox/data/transform.py`, `src/boxbox/data/ingest.py`, `tests/data/test_transform.py`, `tests/data/test_ingest_network.py`
- Modify: `pyproject.toml` (drop `fastf1`; add `httpx` to runtime deps), `src/boxbox/cli.py` (seasons 2023–2026), `README.md`

**Interfaces:**
- Consumes: `RaceKey`, store functions, `era_for_season` (Task 4, unchanged).
- Produces:
  - `OpenF1Client(cache_dir: Path, min_interval_s: float = 0.4, max_retries: int = 5)`.
    - `get(endpoint: str, params: dict[str, str | int]) -> list[dict]` → `https://api.openf1.org/v1/{endpoint}`. Keys may carry comparison operators (`{"date>": "..."}`). Raw JSON is cached on disk under `cache_dir`, keyed by a hash of the full URL. A 404 or `{"detail": "No results found."}` returns `[]`. HTTP 429/5xx retries with exponential backoff and honours `Retry-After`. The User-Agent is `boxbox`.
    - `circuit(circuit_key: int, year: int) -> dict` → `https://api.multiviewer.app/api/v1/circuits/{circuit_key}/{year}`, cached the same way.
    - Default cache dir: `data/openf1_cache`.
  - `find_session(client, key: RaceKey, session_name: str) -> dict | None`. Rounds are 1-based among the year's meetings sorted by `date_start`, excluding meetings whose name contains "Testing". It returns the OpenF1 session dict with that `session_name` ("Race" / "Qualifying"), or `None` if the session is missing or `is_cancelled`.
  - Time base: `t` = seconds since the **race session's** `date_start` (ISO-8601 UTC). Helper `to_t(iso: str, t0: datetime) -> float`.
  - Pure transforms in `transform.py` take OpenF1 record lists (`list[dict]`) and return DataFrames:
    - `track_status_frame(race_control: list[dict], t0) -> DataFrame[t, code, message]`. Codes follow the Task 4 convention:
      - `"1"` green: starts at t = 0, and is set again on a track-wide GREEN/CLEAR.
      - `"2"` yellow: while any sector has an active YELLOW/DOUBLE YELLOW; a sector CLEAR removes it.
      - `"4"` SC: "SAFETY CAR DEPLOYED".
      - `"5"` red: flag RED.
      - `"6"` VSC: "VIRTUAL SAFETY CAR DEPLOYED".
      - `"7"` VSC ending: "VIRTUAL SAFETY CAR ENDING".
      - Output one row per change.
    - `laps_frame(laps, stints, pits, positions, track_status: DataFrame, driver_codes: dict[int, str], t0, season) -> DataFrame` with the **same columns as Task 4 + R3**:
      - `lap_start_t` comes from `date_start`.
      - `lap_time_s` = `lap_duration` (None → NaN).
      - `lap_end_t` = start + duration; if the duration is missing, use the next lap's start; if neither exists, NaN.
      - `compound` and `tyre_age` come from the stints: `tyre_age = tyre_age_at_start + lap − lap_start`.
      - `pit_in` = a `/pit` record exists with this `lap_number`; `pit_in_t` = that record's `date`.
      - `pit_out` = `is_pit_out_lap`; `pit_out_t` = the previous lap's pit `date` + `pit_duration`.
      - `track_status` = the distinct codes active during [start, end], concatenated in order of appearance (e.g. `"14"`).
      - `position` = the last `/position` value at or before `lap_end_t`.
      - `era` = `era_for_season(season)`.
    - `telemetry_frame(car_data, location, laps_df, driver: str, t0) -> DataFrame[driver, lap, t, dist_m, x, y, speed, throttle, brake, drs]`:
      - Rows are on `location` timestamps, with `car_data` attached by nearest time (`merge_asof`, tolerance 0.3 s).
      - `lap` is assigned from the `laps_df` start/end intervals for that driver; rows outside every lap are dropped.
      - `dist_m` is the cumulative trapezoid integral of speed (km/h ÷ 3.6) over t, restarting at 0 each lap.
    - `results_frame(session_result, drivers) -> DataFrame[R4 columns]`. `status` is:
      - `"Finished"`, or `"+N Lap"` (from `gap_to_leader` like `"+1 LAP"`);
      - `"DNF"`/`"DNS"`/`"DSQ"` from the flags.
      - If `session_result` is empty, use the final `/position` with status `"Finished"`.
      - The colour is `"#" + team_colour` (fallback `"#888888"`).
    - `weather_frame(weather, t0)` with the R5 columns (`rain` = `rainfall > 0`) and `race_control_frame(race_control, t0)` with the R5 columns (`text` = `message`).
    - `corners_frame(circuit: dict, ref_x, ref_y, ref_dist) -> DataFrame[number, letter, dist_m]`. Each MultiViewer corner `trackPosition` (same x/y units as OpenF1 location) is projected to its nearest point on a reference lap's path. `letter` = the corner's `letter` field or `""`. Output is sorted by `number`.
    - `lap_trace(car_data, location, lap: dict, t0) -> DataFrame[dist_m, t, x, y]` for one lap, with `t` measured from the lap start. It is used for `quali_ref` (the fastest Qualifying lap by `lap_duration`) and for the corner-projection reference (the race's fastest lap).
  - `ingest_race(key, force=False, client=None) -> RaceKey | None` writes the same tables and `meta.json` as Task 4 + R3–R6. It returns `None` (logging `SKIP s/r: reason`) if the race session can't be found. Car data and location are fetched **per driver** to keep responses small.
  - CLI: `--season 2023-2026`. `era_for_season` is unchanged (`2022_2025` names the regulation set).

- [ ] **Step 1: Write the failing tests** (pure transforms, using small hand-built OpenF1-shaped dict lists):
  - `test_track_status_sequence`: race control (yellow S3 → clear S3 → SC deployed → green → red) → codes `["1","2","1","4","1","5"]` at the right `t`.
  - `test_laps_frame_pits_stints_status`: 2 drivers × 4 laps. Driver 1 pits on lap 2 (pit record lap 2, date, `pit_duration` 22.0) → lap 2 has `pit_in` with `pit_in_t`; lap 3 has `pit_out` with `pit_out_t = pit_in_t + 22.0`; the tyre age resets at the stint change; an SC during lap 3 → `track_status` contains `"4"`; a missing `lap_duration` on lap 1 → `lap_end_t` = the next lap's start; season 2024 → `era == "2022_2025"`.
  - `test_telemetry_distance_integrates_speed`: a constant 360 km/h for 10 s → `dist_m` at the end ≈ 1000 (±1); it restarts at 0 on the next lap.
  - `test_results_status_mapping`: Finished, `+1 LAP` → `"+1 Lap"`, dnf → `"DNF"`, and the colour gets `#`.
  - `test_corners_projected_onto_reference_path`: a circular path with 4 corners at 0°, 90°, 180° and 270° → `dist_m` ≈ 0, L/4, L/2 and 3L/4.
  - `test_client_caches_and_retries(tmp_path)`: uses `httpx.MockTransport`. The first call returns 429 then 200 → one result. A second identical call makes no HTTP request (served from cache). "No results found." → `[]`.
  - Keep the Task 4 store/era tests passing.
  - Network test `test_ingest_real_race` (2024 round 1) asserts:
    - 20 drivers and `lap.max() == 57`;
    - `quali_ref` has > 100 rows;
    - `corners` has ≥ 15 rows, with strictly increasing `dist_m` all < 6000;
    - `track_status` contains `"1"`;
    - for clean laps, the median of each lap's max `dist_m` is between 5200 and 5600 (Bahrain ≈ 5412 m).
- [ ] **Step 2: Run** `uv run pytest tests/data -v` → FAIL.
- [ ] **Step 3: Implement** `openf1.py`, `transform.py`, `ingest.py`; update the CLI and pyproject (`uv lock`).
- [ ] **Step 4: Run** `uv run pytest tests/data -v` → PASS, then `uv run pytest tests/data -m network -v` → PASS. Fix any real-data quirks and add a unit test for each.
- [ ] **Step 5: Commit** `git commit -m "feat(data): switch ingest to OpenF1"`

---

### Task 5: Lap flags

**Files:**
- Create: `src/boxbox/features/__init__.py`, `src/boxbox/features/lap_flags.py`
- Test: `tests/features/test_lap_flags.py`

**Interfaces:**
- Consumes: `laps_frame` output (Task 4).
- Produces: `flag_laps(laps: pd.DataFrame, traffic_gap_s: float = 1.0) -> pd.DataFrame`. It returns the same rows plus these boolean columns:
  - `is_in_lap` = `pit_in`.
  - `is_out_lap` = `pit_out`.
  - `is_lap1` = `lap == 1`.
  - `is_sc_vsc`: any of `"4"`, `"6"`, `"7"` in `track_status`.
  - `is_red`: `"5"` in `track_status`.
  - `is_yellow`: `"2"` in `track_status`.
  - `is_traffic`: `gap_ahead_s < traffic_gap_s`, where `gap_ahead_s` is this lap's `lap_end_t` minus the previous car's `lap_end_t` on the same lap number, and the leader gets `inf`.
  - `is_clean`: none of the above, and `lap_time_s` is not NaN.
  - Also adds the float column `gap_ahead_s`.

- [ ] **Step 1: Failing tests:**
  - `test_flags_each_condition`: one row per condition; each row has only its own flag, and `is_clean` is False for all of them.
  - `test_clean_lap`: a green lap with a 2.5 s gap → `is_clean`.
  - `test_traffic_uses_same_lap_previous_car`: three cars finishing lap 10 at t = 100.0, 100.6 and 103.0 → `gap_ahead_s` is [inf, 0.6, 2.4] and `is_traffic` is [F, T, F].
  - `test_row_count_unchanged`.
- [ ] **Step 2: Run** `uv run pytest tests/features/test_lap_flags.py -v` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(features): lap flags for cleaning"`

---

### Task 6: Track layout

**Files:**
- Create: `src/boxbox/features/track_layout.py`
- Test: `tests/features/test_track_layout.py`

**Interfaces:**
- Consumes: telemetry frame columns (Task 4) and the `corners` table (Task 4R: number, letter, dist_m).
- Produces dataclasses:
  - `Corner(number: int, letter: str, dist_m: float)`.
  - `MiniSector(index: int, start_m: float, end_m: float, kind: str)`, where `kind ∈ {"slow","medium","fast","straight","traction"}`.
  - `TrackLayout(lap_length_m: float, centre_dist: np.ndarray, centre_x: np.ndarray, centre_y: np.ndarray, corners: list[Corner], mini_sectors: list[MiniSector], pit_entry_m: float, pit_exit_m: float, drs_zones: list[tuple[float, float]])`.
- Functions:
  - `build_layout(ref_lap: pd.DataFrame, corners: pd.DataFrame, in_laps: list[pd.DataFrame], out_laps: list[pd.DataFrame], drs_laps: list[pd.DataFrame], n_mini: int = 25) -> TrackLayout`.
  - `layout_to_dict(l) -> dict` and `layout_from_dict(d) -> TrackLayout` (JSON-safe).
- Rules (defaults; the spec leaves the thresholds to the builder):
  - **Mini-sectors:** equal distance, `n_mini` of them.
  - **Kind:** `straight` if throttle ≥ 98 for ≥ 80% of samples; else `slow` if min speed < 120 km/h, `medium` if < 200, else `fast`. A non-straight sector directly after a `slow` one becomes `traction`.
  - **Pit entry:** for each in-lap, the first distance after which the car stays > 25 m from the nearest centreline point. Pit exit is the same idea on out-laps: the first distance after which the car stays ≤ 25 m. Take the median across cars.
  - **DRS zones:** distance ranges where `drs >= 10` on ≥ 30% of `drs_laps` samples at that distance (5 m bins), merged into contiguous ranges. Empty list if there is no DRS data (e.g. 2026).

- [ ] **Step 1: Failing tests** use synthetic laps on a 1000 m circle (radius ≈ 159.15 m):
  - `test_mini_sectors_cover_lap_without_gaps`: 25 sectors; the first starts at 0, the last ends at `lap_length_m`, and the sectors are contiguous.
  - `test_sector_kinds`: speed/throttle profiles crafted per sector produce `straight`, `slow`, `traction`, `medium` and `fast` where expected.
  - `test_pit_entry_and_exit_from_deviation`: in-laps leave the circle (radius + 40 m) from 950 m; out-laps rejoin at 120 m → `pit_entry_m ≈ 950 ± 5` and `pit_exit_m ≈ 120 ± 5`.
  - `test_drs_zones_merged`: DRS open 100–300 m on 50% of laps → one zone ≈ (100, 300) ± 5.
  - `test_no_drs_data_gives_empty_zones`.
  - `test_layout_json_round_trip`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(features): track layout with mini-sectors, pit lane and DRS zones"`

---

### Task 7: Reference lap and time-based circle mapping

**Files:**
- Create: `src/boxbox/features/circle.py`
- Test: `tests/features/test_circle.py`

**Interfaces:**
- Consumes: `flag_laps` output (Task 5), telemetry frame (Task 4), `quali_ref` table (Task 4).
- Produces:
  - `ReferenceLap(dist_m: np.ndarray, t_s: np.ndarray, total_s: float)`: `t_s` is the monotonic cumulative time from 0 to `total_s`, and `dist_m` runs from 0 to the lap length.
  - `fallback_from_quali(quali_ref: pd.DataFrame, factor: float = 1.08) -> ReferenceLap`: the pole lap shape with time scaled by `factor`.
  - `reference_lap(laps_flagged, telemetry, upto_lap: int, fallback: ReferenceLap) -> ReferenceLap`. It uses clean laps with `lap < upto_lap`. `total_s` = their median `lap_time_s`. The shape comes from the clean lap whose time is closest to that median, with time rescaled so its end equals `total_s`. If there are no clean laps, it returns `fallback`.
  - `reference_laps_by_lap(laps_flagged, telemetry, quali_ref) -> dict[int, ReferenceLap]`: one entry per lap 1..total_laps.
  - `angle_at(ref: ReferenceLap, dist_m: np.ndarray) -> np.ndarray`: radians in [0, 2π), equal to `2π · t(dist)/total_s` with linear interpolation; `dist` wraps modulo the lap length.
  - `ghost_angle(ref, angle: float, seconds_behind: float) -> float`: `(angle − 2π·seconds_behind/total_s) mod 2π`. Phase 3 uses it; it's tested now so the property is fixed.

- [ ] **Step 1: Failing tests**

```python
def test_arc_is_proportional_to_time():
    # ref: 1000 m lap, first 500 m takes 20 s, last 500 m takes 60 s (total 80 s)
    assert angle_at(ref, np.array([500.0]))[0] == pytest.approx(2 * np.pi * 20 / 80)
    # any two points dt seconds apart on the ref lap differ by 2*pi*dt/80

def test_angle_wraps_at_lap_length():
    assert angle_at(ref, np.array([1000.0]))[0] == pytest.approx(0.0, abs=1e-9)

def test_reference_uses_only_earlier_laps():
    # clean laps: laps 2-3 at 90 s, laps 4-6 at 100 s
    # reference_lap(..., upto_lap=4).total_s == 90   (only laps 2-3 visible)
    # reference_lap(..., upto_lap=7).total_s == 100  (median of 90,90,100,100,100)

def test_falls_back_to_quali_before_any_clean_lap():
    # only lap 1 (is_lap1) exists -> reference_lap(..., upto_lap=2) is fallback; fallback.total_s == pole_time*1.08

def test_ghost_angle_is_seconds_behind():
    assert ghost_angle(ref, 0.5, 20.0) == pytest.approx((0.5 - 2*np.pi*20/80) % (2*np.pi))
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(features): time-based circle mapping with leak-free reference lap"`

---

### Task 8: Replay frames and race build

**Files:**
- Create: `src/boxbox/replay/__init__.py`, `src/boxbox/replay/frames.py`, `src/boxbox/replay/build.py`, `tests/fixtures/synthetic_race.py`
- Modify: `src/boxbox/cli.py` (add `build`)
- Test: `tests/replay/test_frames.py`, `tests/replay/test_build.py`

**Interfaces:**
- Consumes: Tasks 4–7.
- Produces:
  - `build_frames(telemetry, laps_flagged, results, refs: dict[int, ReferenceLap], hz: float = 4.0, hold_s: float = 2.0) -> pd.DataFrame`. It produces one row per (grid time `t`, driver), with columns `t, driver, lap, dist_m, angle, x, y, in_pit, laps_down, retired, stale`.
    - The grid runs from race start to the leader's finish at `1/hz` steps.
    - Position is linearly interpolated from telemetry samples within `hold_s` of `t`. Beyond that, it holds the last value and sets `stale=True`.
    - `in_pit`: `t` is between the car's PitInTime and PitOutTime (from the laps' `pit_in` row end and the `pit_out` row start).
    - `laps_down`: `floor(leader_progress − car_progress)`, where progress = `(lap − 1) + angle/2π`.
    - `retired`: `t` > the car's last telemetry `t` and results status is not Finished/+N Lap; retired rows are emitted once and then dropped.
  - `build_race(key: RaceKey) -> None`: reads the raw tables and writes `laps_flagged.parquet`, `layout.json`, `refs.parquet` (columns `lap, dist_m, t_s, total_s`) and `frames.parquet`.
  - CLI: `boxbox build --season S --round R` or `--all`.
  - `make_synthetic_race(root: Path) -> RaceKey`: 3 drivers (AAA, BBB, CCC) on a 1000 m circle over 6 laps. BBB pits on lap 3. CCC retires on lap 4. There's a 30 s red-flag stop on lap 5 with no telemetry during it. CCC has a 1.5 s telemetry gap on lap 2. AAA laps BBB by lap 6. The race writes all raw tables + `meta.json` + `quali_ref`. Used by Tasks 8–9.

- [ ] **Step 1: Failing tests** (all on `make_synthetic_race`):
  - `test_angles_increase_and_wrap_forward`: for AAA, consecutive angle deltas mod 2π are all in [0, π).
  - `test_short_gap_interpolates_without_stale`: CCC on lap 2 → no `stale` rows.
  - `test_red_flag_holds_position`: during the stop, every car's `dist_m` is constant, `stale` is True, and there is no movement.
  - `test_retired_car_leaves_circle`: CCC has no non-retired rows after its last telemetry.
  - `test_lapped_car_flag`: BBB has `laps_down == 1` once lapped, including the frames either side of the start/finish line.
  - `test_in_pit_window`: BBB is `in_pit` only between its pit in and pit out times.
  - `test_build_race_writes_artifacts`: after `build_race`, all four outputs exist and `refs` covers laps 1..6.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(replay): replay frames and race build"`

---

### Task 9: Replay API

**Files:**
- Create: `src/boxbox/api/__init__.py`, `src/boxbox/api/app.py`
- Modify: `src/boxbox/cli.py` (add `serve`, which runs uvicorn on `127.0.0.1:8000`)
- Test: `tests/api/test_app.py`

**Interfaces:**
- Consumes: store + build outputs (Tasks 4, 8).
- Produces `create_app() -> FastAPI` (reads `store_root()`), with these routes (all JSON; 404 for unknown race or lap):
  - `GET /api/races` → `[{season, round, name}]` for races from `list_races()` that also have `frames.parquet` (i.e. are built).
  - `GET /api/races/{season}/{round}` → `meta.json` + `layout` (dict) + `total_laps`.
  - `GET /api/races/{season}/{round}/circle/{lap}` → `{total_s, corners: [{number, letter, angle}], sectors: [{index, start_angle, end_angle, kind}], pit: {entry_angle, exit_angle}, drs: [{start_angle, end_angle}]}`. All angles use that lap's reference lap.
  - `GET /api/races/{season}/{round}/frames?t0=&t1=` → columnar `{t: [...], cars: {DRV: {angle: [...], lap: [...], x: [...], y: [...], in_pit: [...], laps_down: [...], retired: [...], stale: [...]}}}`. The window is capped at 120 s (422 if larger).
  - `GET /api/races/{season}/{round}/tower?t=` → `[{position, driver, gap_to_leader_s, interval_s, compound, tyre_age, stops, status}]`, sorted by position.
    - Gaps come from line-crossing times at each car's latest completed lap; lapped cars show `"+1L"` in `gap_to_leader_s` as a string.
    - `status` ∈ `{"RUN","PIT","OUT"}`.
  - `GET /api/races/{season}/{round}/timeline` → `{track_status: [{t0, t1, code}], weather: [{t, air_c, track_c, rain: bool}], messages: [{t, text}]}`.
  - CORS allows `http://localhost:5173`.

- [ ] **Step 1: Failing tests** (TestClient + `make_synthetic_race` + `build_race` in a tmp store):
  - `test_races_lists_built_race`.
  - `test_circle_angles_in_range_and_pit_present`: all angles are in [0, 2π); there are 25 sectors.
  - `test_frames_window_cap`: a 121 s window → 422.
  - `test_frames_shape`: every car's arrays have the same length as `t`.
  - `test_tower_shows_out_and_lapped`: at the end, CCC has `status == "OUT"` and BBB has gap `"+1L"`.
  - `test_timeline_contains_red_flag`: a `code == "5"` interval covers the stop.
  - `test_unknown_race_404`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `git commit -m "feat(api): replay API"`

---

### Task 10: Viewer scaffold and circle rendering

**Files:**
- Create: `web/` via `npm create vite@latest web -- --template react-ts`; add `vitest`
- Create: `web/src/api.ts`, `web/src/circle/geometry.ts`, `web/src/circle/interpolate.ts`, `web/src/components/RaceCircle.tsx`
- Test: `web/src/circle/geometry.test.ts`, `web/src/circle/interpolate.test.ts`

**Interfaces:**
- Consumes: the Task 9 JSON shapes (typed in `api.ts` as `RaceMeta`, `CircleInfo`, `FramesChunk`, `TowerRow`, `Timeline`, plus `fetchX` functions; base URL `http://127.0.0.1:8000`).
- Produces:
  - `angleToXY(angle: number, cx: number, cy: number, r: number): {x: number; y: number}`: angle 0 is at the top (12 o'clock) and increases clockwise.
  - `interpolateAngle(a0: number, a1: number, f: number): number`: always moves forward, taking the shortest *forward* path mod 2π.
  - `<RaceCircle circle={CircleInfo} cars={CarDot[]} size={number} />` draws on a canvas:
    - the track ring with sectors coloured by kind;
    - corner ticks labelled `T{n}{letter}`;
    - start/finish at the top;
    - the pit lane as an inner arc from `entry_angle` clockwise to `exit_angle`;
    - DRS arcs;
    - car dots with team colour and tyre-compound ring, a `-1L` tag when `laps_down ≥ 1`, and pit cars drawn on the inner arc.
  - `CarDot = {driver, angle, color, compound, lapsDown, inPit}`.

- [ ] **Step 1: Failing tests**

```ts
test("angle 0 is top, pi/2 is right (clockwise)", () => {
  expect(angleToXY(0, 0, 0, 10)).toMatchObject({ x: 0, y: -10 });
  const p = angleToXY(Math.PI / 2, 0, 0, 10); expect(p.x).toBeCloseTo(10); expect(p.y).toBeCloseTo(0);
});
test("interpolation crosses the line forward", () => {
  const a0 = 2 * Math.PI - 0.02, a1 = 0.02;
  expect(interpolateAngle(a0, a1, 0.5)).toBeCloseTo(0, 6);
});
test("interpolation never goes backwards", () => {
  expect(interpolateAngle(1.0, 1.2, 0.5)).toBeCloseTo(1.1);
});
```

- [ ] **Step 2: Run** `npm --prefix web run test -- --run` → FAIL.
- [ ] **Step 3: Implement** geometry, interpolation, `api.ts` and `RaceCircle`.
- [ ] **Step 4: Run** → PASS. Manual check: render `RaceCircle` with a hard-coded `CircleInfo` and see the ring, ticks, pit arc and dots.
- [ ] **Step 5: Commit** `git commit -m "feat(web): race circle rendering"`

---

### Task 11: Playback, timing tower, timeline, inset map (phase 1 viewer complete)

**Files:**
- Create: `web/src/playback/usePlayback.ts`, `web/src/components/TimingTower.tsx`, `web/src/components/TimelineBar.tsx`, `web/src/components/InsetMap.tsx`
- Modify: `web/src/App.tsx`
- Test: `web/src/playback/usePlayback.test.ts`

**Interfaces:**
- Consumes: `api.ts`, `interpolateAngle`, `RaceCircle` (Task 10).
- Produces: `usePlayback({ t0, t1 }): { t, playing, speed, play(), pause(), seek(t), setSpeed(1|2|4|8|16) }`. It is time-driven by `requestAnimationFrame` and clamps to [t0, t1]. The app:
  - loads frames in 120 s windows ahead of `t` (prefetching the next window);
  - interpolates car angles between frame samples with `interpolateAngle`, except where `stale` is set (it holds the position instead);
  - refetches `circle/{lap}` when the leader's lap changes;
  - polls `tower?t=` at 2 Hz;
  - has a race picker (from `/api/races`);
  - shows a `TimelineBar` with track-status colour bands (green/yellow/SC/VSC/red), a weather strip and a scrub handle;
  - shows an `InsetMap` with the real track outline (layout centreline) and car dots from frame x/y.

- [ ] **Step 1: Failing tests:**
  - `test seek clamps to range`.
  - `test play advances t by speed × elapsed` (with fake timers).
  - `test stale samples hold position` (a pure helper `carAngleAt(frames, driver, t)` exported from `usePlayback.ts` returns the last angle when the next sample is `stale`).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Manual check** with the synthetic race. Serve a tmp store via `BOXBOX_DATA`, then run `npm --prefix web run dev`, and confirm:
  - play/scrub works;
  - the red-flag band appears and cars freeze during it;
  - CCC disappears and shows `OUT`;
  - the BBB `-1L` tag appears;
  - the pit dot moves on the inner arc.
- [ ] **Step 6: Commit** `git commit -m "feat(web): playback, timing tower, timeline and inset map"`

---

### Task 12: Real-data end-to-end and backfill

**Files:**
- Modify: `README.md` (data commands)
- Test: `tests/test_e2e_network.py`

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Failing test** (`@pytest.mark.network`): `test_ingest_build_serve_real_race`. It ingests and builds 2024 R1 and 2026 R1 into a tmp store, then uses TestClient to assert:
  - `/circle/30` has 25 sectors;
  - `/tower?t=` mid-race returns 20 rows;
  - `/frames` over 60 s returns data for ≥ 18 cars;
  - the 2026 race's `drs` list is allowed to be empty;
  - the 2026 laps have `era == "2026"`.
- [ ] **Step 2: Run** `uv run pytest tests/test_e2e_network.py -m network -v` → FAIL first, then fix any real-data mismatches (column names, missing channels), with a unit test added for each fix.
- [ ] **Step 3: Backfill** `uv run boxbox ingest --season 2023-2026` then `uv run boxbox build --all`. Expected: every race is either built or logged as `SKIP` with a reason. Record the skip list in the README.
- [ ] **Step 4: Manual check** of three real races in the viewer: one dry, one wet (e.g. a 2024 wet race), and one with a red flag. The circle, pit arc, tower, timeline and inset should look right.
- [ ] **Step 5: Commit** `git commit -m "test: real-data end-to-end; document backfill"`

---

## Out of this plan (next plans)

Phase 2: models + strength profiles. Phase 3: Python reference simulator → Rust simulator → search. Phase 4: backtest + report. Phase 5: RL. Phase 6: pace modes. Each gets its own plan, written when we get there.
