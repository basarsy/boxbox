import type { TowerRow } from "../api";
import { compoundColor } from "../circle/palette";
import { placesGained } from "../viewer/derive";

interface Props {
  rows: TowerRow[];
  colors: Record<string, string>;
  selected: string | null;
  onSelect: (driver: string) => void;
}

function gap(v: number | string | null): string {
  if (v == null) return "";
  if (typeof v === "string") return v;
  return v === 0 ? "Leader" : `+${v.toFixed(3)}`;
}

function Gained({ n }: { n: number | null }) {
  if (n == null || n === 0) return null;
  return <span className={n > 0 ? "up" : "down"}>{n > 0 ? `\u25B2${n}` : `\u25BC${-n}`}</span>;
}

export function TimingTower({ rows, colors, selected, onSelect }: Props) {
  return (
    <table className="tower">
      <tbody>
        {rows.map((r) => (
          <tr
            key={r.driver}
            className={[r.driver === selected ? "selected" : "", r.status === "OUT" ? "out" : ""].join(" ")}
            onClick={() => onSelect(r.driver)}
          >
            <td>{r.position}</td>
            <td style={{ borderLeft: `4px solid ${colors[r.driver] ?? "#888"}` }}>{r.driver}</td>
            <td>
              {r.status === "RUN" ? gap(r.gap_to_leader_s) : <span className={`badge ${r.status.toLowerCase()}`}>{r.status}</span>}
            </td>
            <td>{r.status === "OUT" ? "" : gap(r.interval_s)}</td>
            <td style={{ color: compoundColor(r.compound) }}>
              {r.compound ? r.compound[0] : "?"}
              {r.tyre_age != null ? ` ${r.tyre_age}` : ""}
            </td>
            <td>{r.stops}</td>
            <td><Gained n={placesGained(r)} /></td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
