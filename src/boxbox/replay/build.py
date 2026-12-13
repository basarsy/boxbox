"""Derive replay artifacts from the raw store: flagged laps, layout, references, frames."""

import pandas as pd

from boxbox.data import store
from boxbox.data.quality import check_telemetry
from boxbox.data.store import RaceKey
from boxbox.features.circle import reference_laps_by_lap
from boxbox.features.lap_flags import flag_laps
from boxbox.features.track_layout import build_layout, layout_to_dict
from boxbox.replay.frames import build_frames


def _refs_table(refs) -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame({"lap": lap, "dist_m": r.dist_m, "t_s": r.t_s, "total_s": r.total_s})
            for lap, r in sorted(refs.items())
        ],
        ignore_index=True,
    )


def build_race(key: RaceKey) -> None:
    laps = store.read_table(key, "laps")
    tel = store.read_table(key, "telemetry")
    results = store.read_table(key, "results")
    corners = store.read_table(key, "corners")
    quali_ref = store.read_table(key, "quali_ref")
    check_telemetry(tel)  # before anything is deleted or written: a defective race must not be built

    # frames is written last; drop the old one first so a failed rebuild cannot serve a mixed set
    (store.race_dir(key) / "frames.parquet").unlink(missing_ok=True)

    flagged = flag_laps(laps)
    store.write_table(key, "laps_flagged", flagged)

    by_lap = {k: g for k, g in tel.groupby(["driver", "lap"])}

    def lap_tel(row) -> pd.DataFrame:
        return by_lap.get((row.driver, row.lap), tel.iloc[0:0])

    clean = flagged[flagged["is_clean"]]
    pool = clean if len(clean) else flagged.dropna(subset=["lap_time_s"])
    if pool.empty:
        raise ValueError(f"{key}: no timed laps")
    best = pool.loc[pool["lap_time_s"].idxmin()]
    ref_lap = lap_tel(best)
    in_laps = [lap_tel(r) for r in flagged[flagged["pit_in"].fillna(False).astype(bool)].itertuples()]
    out_laps = [lap_tel(r) for r in flagged[flagged["pit_out"].fillna(False).astype(bool)].itertuples()]
    # DRS opens only within 1 s of the car ahead, so traffic laps are the informative ones
    drs_ok = flagged[~(flagged["is_in_lap"] | flagged["is_out_lap"] | flagged["is_lap1"]
                       | flagged["is_sc_vsc"] | flagged["is_red"]) & flagged["lap_time_s"].notna()]
    drs_laps = [lap_tel(r) for r in drs_ok.itertuples()]
    layout = build_layout(ref_lap, corners, in_laps, out_laps, drs_laps)
    store.write_json(key, "layout", layout_to_dict(layout))

    refs = reference_laps_by_lap(flagged, tel, quali_ref)
    store.write_table(key, "refs", _refs_table(refs))

    store.write_table(key, "frames", build_frames(
        tel, flagged, results, refs, pit_entry_m=layout.pit_entry_m, pit_exit_m=layout.pit_exit_m
    ))
