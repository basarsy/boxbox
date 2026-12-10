import json
import os
from pathlib import Path
from typing import NamedTuple

import pandas as pd


class RaceKey(NamedTuple):
    season: int
    round: int


def store_root() -> Path:
    return Path(os.environ.get("BOXBOX_DATA", "./data/store"))


def race_dir(key: RaceKey) -> Path:
    return store_root() / str(key.season) / f"{key.round:02d}"


def write_table(key: RaceKey, name: str, df: pd.DataFrame) -> None:
    d = race_dir(key)
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / f"{name}.parquet", index=False)


def read_table(key: RaceKey, name: str) -> pd.DataFrame:
    return pd.read_parquet(race_dir(key) / f"{name}.parquet")


def write_json(key: RaceKey, name: str, obj) -> None:
    d = race_dir(key)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")


def read_json(key: RaceKey, name: str):
    return json.loads((race_dir(key) / f"{name}.json").read_text(encoding="utf-8"))


def list_races() -> list[RaceKey]:
    root = store_root()
    out = []
    if not root.exists():
        return out
    for meta in root.glob("*/*/meta.json"):
        try:
            out.append(RaceKey(int(meta.parent.parent.name), int(meta.parent.name)))
        except ValueError:
            continue
    return sorted(out)
