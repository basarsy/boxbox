import type { TowerRow } from "../api";
import { compoundColor } from "../circle/palette";
import { placesGained } from "../viewer/derive";

interface Props {
  row: TowerRow;
  ahead: TowerRow | null;
  behind: TowerRow | null;
  color: string;
  team: string;
}

const secs = (v: number | string | null, sign: string) =>
  v == null ? "–" : typeof v === "string" ? v : `${sign}${v.toFixed(3)}`;

export function DriverCard({ row, ahead, behind, color, team }: Props) {
  const gained = placesGained(row);
  return (
    <div className="card" style={{ borderLeftColor: color }}>
      <div className="card-head">
        <strong>{row.driver}</strong> <span className="muted">{team}</span>
        {row.status !== "RUN" && <span className={`badge ${row.status.toLowerCase()}`}>{row.status}</span>}
      </div>
      <div>
        P{row.position}
        {gained != null && gained !== 0 && (
          <span className={gained > 0 ? "up" : "down"}> {gained > 0 ? `▲${gained}` : `▼${-gained}`}</span>
        )}
        {row.grid != null && <span className="muted"> (started P{row.grid})</span>}
      </div>
      <div>Leader {row.position === 1 ? "–" : secs(row.gap_to_leader_s, "+")}</div>
      <div>Ahead {ahead ? `${ahead.driver} ${secs(row.interval_s, "+")}` : "–"}</div>
      <div>Behind {behind ? `${behind.driver} ${secs(behind.interval_s, "−")}` : "–"}</div>
      <div>
        Tyre <span style={{ color: compoundColor(row.compound) }}>{row.compound ?? "?"}</span>
        {row.tyre_age != null ? `, ${row.tyre_age} laps` : ""} · Stops {row.stops}
      </div>
    </div>
  );
}
