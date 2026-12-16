"""Turn stored races into one flat table of lap rows for the lap-time model."""

import numpy as np
import pandas as pd

from boxbox.data.store import RaceKey, read_json, read_table

GAP_CAP_S = 10.0  # a gap this big (or a leader's inf) means clean air; the model sees "no traffic"

_NOT_USABLE = ["is_in_lap", "is_out_lap", "is_lap1", "is_sc_vsc", "is_red", "is_yellow"]


def race_id(key: RaceKey) -> str:
    return f"{key.season}-{key.round:02d}"


SAME_CIRCUIT_M = 300.0  # surveyed lap length of one circuit varies by tens of metres between years; a new circuit by hundreds


# Grand Prix names that were reused for a circuit that already had another name. "Barcelona Grand Prix" (2026) is
# Catalunya, the "Spanish Grand Prix" until 2025. Lap length still decides: an alias on a different circuit splits.
NAME_ALIASES = {"Barcelona Grand Prix": "Spanish Grand Prix"}


def assign_tracks(entries: list[tuple[str, float | None]]) -> list[str]:
    """Track id per ``(grand prix name, lap length in m)``, in the order given.

    "Spanish Grand Prix" was Barcelona until 2025 and a different circuit in 2026, so the name alone would give one
    track two layouts. Within a name, a lap length within ``SAME_CIRCUIT_M`` of an earlier circuit's mean is that
    circuit; otherwise it is a new one, named ``"<name> #2"`` and so on. Unknown lengths keep the plain name.
    Names in ``NAME_ALIASES`` are replaced first.
    """
    clusters: dict[str, list[list[float]]] = {}
    out = []
    for name, length in entries:
        name = NAME_ALIASES.get(name, name)
        if length is None or not np.isfinite(length):
            out.append(name)
            continue
        groups = clusters.setdefault(name, [])
        for idx, g in enumerate(groups):
            if abs(length - float(np.mean(g))) <= SAME_CIRCUIT_M:
                g.append(length)
                out.append(name if idx == 0 else f"{name} #{idx + 1}")
                break
        else:
            groups.append([length])
            out.append(name if len(groups) == 1 else f"{name} #{len(groups)}")
    return out


def build_race_rows(
    key: RaceKey, laps: pd.DataFrame, meta: dict, weather: pd.DataFrame, track: str | None = None
) -> pd.DataFrame:
    """One row per lap with model inputs. ``usable`` marks laps the model trains and is scored on.

    Traffic laps are usable (the model has a traffic term); in/out laps, lap 1, SC/VSC, red and
    yellow laps and laps without a time are not (other models own those).
    """
    out = pd.DataFrame(
        {
            "driver": laps["driver"].to_numpy(),
            "lap": laps["lap"].to_numpy(),
            "lap_time_s": laps["lap_time_s"].astype(float).to_numpy(),
            "compound": laps["compound"].to_numpy(),
            "tyre_age": laps["tyre_age"].astype(float).to_numpy(),
            "era": laps["era"].to_numpy(),
        }
    )
    out["usable"] = (~laps[_NOT_USABLE].any(axis=1) & laps["lap_time_s"].notna()).to_numpy()
    out["gap_ahead_s"] = laps["gap_ahead_s"].astype(float).fillna(GAP_CAP_S).clip(upper=GAP_CAP_S).to_numpy()
    out["fuel_frac"] = 1.0 - out["lap"] / meta["total_laps"]
    start = laps["lap_start_t"].astype(float).fillna(0.0).to_numpy()
    out["track_c"] = np.interp(start, weather["t"], weather["track_c"]) if len(weather) else np.nan
    out["rain"] = np.interp(start, weather["t"], weather["rain"].astype(float)) if len(weather) else 0.0
    teams = {d["code"]: d["team"] for d in meta["drivers"]}
    out["team"] = out["driver"].map(teams)
    out["season"] = key.season
    out["round"] = key.round
    out["race"] = race_id(key)
    out["car"] = [f"{key.season}-{t}" for t in out["team"]]
    out["track"] = track or meta["name"]
    return out


def load_rows(races: list[RaceKey]) -> pd.DataFrame:
    races = sorted(races)
    metas = {k: read_json(k, "meta") for k in races}
    tracks = assign_tracks([(metas[k]["name"], read_json(k, "layout").get("lap_length_m")) for k in races])
    frames = [
        build_race_rows(k, read_table(k, "laps_flagged"), metas[k], read_table(k, "weather"), track=t)
        for k, t in zip(races, tracks, strict=True)
    ]
    return pd.concat(frames, ignore_index=True)
