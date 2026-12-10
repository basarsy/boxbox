import json

import pandas as pd
from fixtures.synthetic_race import make_synthetic_race

from boxbox.data import store
from boxbox.replay.build import build_race


def test_build_race_writes_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    build_race(key)
    d = store.race_dir(key)
    for name in ["laps_flagged.parquet", "layout.json", "refs.parquet", "frames.parquet"]:
        assert (d / name).exists(), name
    refs = pd.read_parquet(d / "refs.parquet")
    assert list(refs.columns) == ["lap", "dist_m", "t_s", "total_s"]
    assert sorted(refs["lap"].unique()) == [1, 2, 3, 4, 5, 6]
    layout = json.loads((d / "layout.json").read_text())
    assert abs(layout["lap_length_m"] - 1000.0) < 35  # fixture laps are 970-1030 m
    frames = pd.read_parquet(d / "frames.parquet")
    assert {"t", "driver", "angle", "x", "y", "laps_down", "stale"} <= set(frames.columns)
    assert "is_clean" in pd.read_parquet(d / "laps_flagged.parquet").columns


def test_cli_build(tmp_path, monkeypatch):
    from boxbox.cli import main

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    main(["build", "--all"])
    assert (store.race_dir(key) / "frames.parquet").exists()
