import { COMPOUND_COLORS, SECTOR_COLORS, STATUS_COLORS, STATUS_LABELS } from "../circle/palette";

const SECTOR_NAMES: Record<string, string> = {
  straight: "Straight", fast: "Fast corner", medium: "Medium corner", slow: "Slow corner", traction: "Traction zone",
};

function Item({ color, label, dashed }: { color: string; label: string; dashed?: boolean }) {
  return (
    <li>
      <span className="swatch" style={dashed ? { borderTop: `2px dashed ${color}` } : { background: color }} />
      {label}
    </li>
  );
}

export function Legend() {
  const statuses = ["1", "2", "4", "6", "5"];
  return (
    <div className="legend">
      <div>
        <h4>Ring</h4>
        <ul>
          {Object.entries(SECTOR_COLORS).map(([k, c]) => <Item key={k} color={c} label={SECTOR_NAMES[k] ?? k} />)}
          <Item color="#00d2be" label="DRS zone (outer arc)" />
          <Item color="#888" label="Pit lane (inner arc)" dashed />
        </ul>
      </div>
      <div>
        <h4>Tyre ring</h4>
        <ul>
          {Object.entries(COMPOUND_COLORS).filter(([k]) => k !== "UNKNOWN").map(([k, c]) => (
            <Item key={k} color={c} label={k[0] + k.slice(1).toLowerCase()} />
          ))}
        </ul>
      </div>
      <div>
        <h4>Timeline</h4>
        <ul>
          {statuses.map((s) => <Item key={s} color={STATUS_COLORS[s]} label={STATUS_LABELS[s]} />)}
          <Item color="#3a3f4b" label="Weather: dry" />
          <Item color="#1e6fdc" label="Weather: rain" />
        </ul>
      </div>
    </div>
  );
}
