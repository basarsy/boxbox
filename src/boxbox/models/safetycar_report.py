"""Safety-car model report: ``python -m boxbox.models.safetycar_report --mode walk|fixed``."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from boxbox.data.store import list_races
from boxbox.models.safetycar import SafetyCarModel, event_tables
from boxbox.models.safetycar_eval import (
    bootstrap_diff,
    evaluate_safetycar,
    summarize_safetycar,
)
from boxbox.models.split import held_out_sets


def _ids(keys) -> set[str]:
    return {f"{k.season}-{k.round:02d}" for k in keys}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="safetycar_report")
    p.add_argument("--mode", choices=["walk", "fixed"], default="walk")
    p.add_argument("--out", type=Path, default=Path("docs/results"))
    args = p.parse_args(argv)
    pd.set_option("display.width", 200)

    races = list_races()
    risk, per = event_tables(races)
    held = held_out_sets(races)
    sets = {f"test {name}": keys for name, keys in held.items()}
    sets["dev 2025 R9-16"] = [k for k in races if k.season == 2025 and 9 <= k.round <= 16]
    sets["extra 2024 R1-2025 R16"] = [k for k in races if k.season == 2024 or (k.season == 2025 and k.round <= 16)]

    test_ids = set().union(*(_ids(v) for v in held.values()))
    m = SafetyCarModel().fit(risk[~risk["race"].isin(test_ids)], per[~per["race"].isin(test_ids)])
    print("== fit on all non-test races: multipliers exp(coef), tau, escalation, SC length pmf")
    print({k: round(float(np.exp(v)), 3) for k, v in m.coef.items()}, "tau", m.tau)
    print("escalation", {k: round(v, 3) for k, v in m.escalation.items()}, "sc pmf", np.round(m.sc_pmf, 3).tolist())

    frames = []
    for name, keys in sets.items():
        res = evaluate_safetycar(risk, per, keys, mode=args.mode)
        res["set"] = name
        frames.append(res)
        print(f"\n== {name} ({len(keys)} races, {args.mode})")
        print(summarize_safetycar(res).round(4).to_string())
        for b in ("B1", "B0", "B2"):
            d, lo, hi = bootstrap_diff(res, "model", b)
            print(f"model - {b} log loss per lap: {d:+.5f}  90% [{lo:+.5f}, {hi:+.5f}]")
        c = res.attrs["coef"]
        if len(c):
            lo_hi = {k: (round(float(np.exp(c[k].min())), 2), round(float(np.exp(c[k].max())), 2))
                     for k in ("b_sc", "g", "r", "w", "d_vsc")}
            print("multiplier range over fits:", lo_hi, "tau range", (c["tau"].min(), c["tau"].max()))
        res.attrs.clear()  # pandas compares attrs on concat; the coefficient tables are printed above
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"safetycar-{args.mode}.csv"
    pd.concat(frames).to_csv(path, index=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
