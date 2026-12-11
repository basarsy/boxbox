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


def test_cli_build_all_skips_failing_race_and_exits_nonzero(tmp_path, monkeypatch, capsys):
    import pytest

    from boxbox import cli
    from boxbox.data.store import RaceKey

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    ok = make_synthetic_race(tmp_path)
    bad = RaceKey(2024, 2)
    built = []

    monkeypatch.setattr(cli, "list_races", lambda: [bad, ok])

    def fake_build(key):
        if key == bad:
            raise ValueError("boom")
        built.append(key)

    monkeypatch.setattr(cli, "build_race", fake_build)
    with pytest.raises(SystemExit) as e:
        cli.main(["build", "--all"])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "SKIP 2024/2: boom" in out and "BUILT 2024/1" in out
    assert built == [ok]


def test_cli_build_all_exit_zero_when_all_ok(tmp_path, monkeypatch):
    from boxbox import cli

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    make_synthetic_race(tmp_path)
    cli.main(["build", "--all"])  # returns normally


def test_failed_rebuild_leaves_no_stale_frames(tmp_path, monkeypatch):
    import pytest

    from boxbox.replay import build as build_mod

    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    build_race(key)
    frames = store.race_dir(key) / "frames.parquet"
    assert frames.exists()

    def boom(*a, **k):
        raise RuntimeError("frames failed")

    monkeypatch.setattr(build_mod, "build_frames", boom)
    with pytest.raises(RuntimeError):
        build_race(key)
    assert (store.race_dir(key) / "laps_flagged.parquet").exists()
    assert not frames.exists()


def test_build_race_without_corner_map(tmp_path, monkeypatch):
    # MultiViewer has no corner map for some circuits; ingest then stores an empty corners table
    monkeypatch.setenv("BOXBOX_DATA", str(tmp_path))
    key = make_synthetic_race(tmp_path)
    store.write_table(key, "corners", pd.DataFrame({"number": pd.Series(dtype=int), "letter": pd.Series(dtype=str),
                                                     "dist_m": pd.Series(dtype=float)}))
    build_race(key)
    layout = json.loads((store.race_dir(key) / "layout.json").read_text())
    assert layout["corners"] == []
