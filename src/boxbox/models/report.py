"""Run the lap-time evaluation on the stored races and write the per-race results.

    uv run python -m boxbox.models.report --mode fixed     # one model per test set (about 3 minutes)
    uv run python -m boxbox.models.report --mode walk      # one model per test race (spec §6.4, about 30 minutes)
"""

import argparse
from pathlib import Path

import pandas as pd

from boxbox.data.store import list_races
from boxbox.models.dataset import load_rows
from boxbox.models.evaluate import evaluate, summarize
from boxbox.models.split import held_out_sets

# Races where the track dried or the start was delayed in rain: a 13 s grip change that no calibration window
# can see coming. Reported separately, never dropped (docs/laptime-model.md).
GRIP_TRANSITION_RACES = {"2026-18", "2026-22"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fixed", "walk"], default="fixed")
    ap.add_argument("--out", type=Path, default=Path("docs/results"))
    args = ap.parse_args()
    races = list_races()
    rows = load_rows(races)
    frames = []
    for name, test in held_out_sets(races).items():
        res, _ = evaluate(rows, test, mode=args.mode)
        res["set"] = name
        frames.append(res)
        print(f"== {name} ({len(test)} races)")
        print("all races\n", summarize(res).round(3).to_string())
        print("without grip-transition races\n", summarize(res[~res["race"].isin(GRIP_TRANSITION_RACES)]).round(3).to_string())
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"laptime-{args.mode}.csv"
    pd.concat(frames).to_csv(path, index=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
