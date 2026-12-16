"""Score the pit-loss model on the stored races (design: docs/specs/2026-12-16-pitloss-model-design.md).

    uv run python -m boxbox.models.pitloss_report --dev           # settings grid on the dev fold (2025 R9-16)
    uv run python -m boxbox.models.pitloss_report --mode walk     # test sets, one fit per test race
    uv run python -m boxbox.models.pitloss_report --mode fixed    # test sets, one fit per test set
"""

import argparse
import itertools
from pathlib import Path

import pandas as pd

from boxbox.data.store import list_races
from boxbox.models.pitloss_eval import evaluate_pitloss, summarize_pitloss
from boxbox.models.pitstops import pit_stops
from boxbox.models.report import GRIP_TRANSITION_RACES
from boxbox.models.split import held_out_sets

DEV_SEASON, DEV_ROUNDS = 2025, range(9, 17)
GRID = {"kappa": [2.0, 4.0, 8.0, 16.0, 32.0], "ridge": [1.0, 2.0, 5.0], "recency": [1.0, 0.5]}


def dev_grid(stops: pd.DataFrame, races) -> pd.DataFrame:
    dev = [k for k in races if k.season == DEV_SEASON and k.round in DEV_ROUNDS]
    rows = []
    for values in itertools.product(*GRID.values()):
        kw = dict(zip(GRID, values, strict=True))
        s = summarize_pitloss(evaluate_pitloss(stops, dev, mode="fixed", model_kwargs=kw))
        g = s.xs("green", level="status")
        rows.append({**kw, **{f"model_{c}": g.loc["model", c] for c in ("crps", "mae", "cov90")},
                     "B1_crps": g.loc["B1", "crps"], "B1_mae": g.loc["B1", "mae"]})
    return pd.DataFrame(rows).sort_values("model_crps")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fixed", "walk"], default="fixed")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("docs/results"))
    args = ap.parse_args()
    races = list_races()
    stops = pit_stops(races)
    print(stops["reason"].value_counts().to_string())
    if args.dev:
        print(dev_grid(stops, races).round(3).to_string(index=False))
        return
    frames = []
    for name, test in held_out_sets(races).items():
        for calibrated in (True, False):
            res = evaluate_pitloss(stops, test, mode=args.mode, calibrated=calibrated)
            res["set"], res["calibrated"] = name, calibrated
            frames.append(res)
            tag = "in-race" if calibrated else "pre-race"
            print(f"== {name} ({len(test)} races), {tag}")
            print(summarize_pitloss(res).round(3).to_string())
            dry = res[~res["race"].isin(GRIP_TRANSITION_RACES)]
            if len(dry) < len(res):
                print("without grip-transition races\n", summarize_pitloss(dry).round(3).to_string())
            print("transition stops (reported, never trained on)\n",
                  summarize_pitloss(res, kind="transition").round(3).to_string())
            print("mixed stops: green entry, SC/VSC during the stop (reported, never trained on)\n",
                  summarize_pitloss(res, kind="mixed").round(3).to_string())
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"pitloss-{args.mode}.csv"
    pd.concat(frames).to_csv(path, index=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
