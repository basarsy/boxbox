import type { Timeline } from "../api";
import { STATUS_COLORS } from "../circle/palette";
import { lapAt } from "../viewer/derive";

const TINTS: [string, string][] = [
  ["RED FLAG", STATUS_COLORS["5"]],
  ["VIRTUAL SAFETY CAR", STATUS_COLORS["6"]],
  ["VSC", STATUS_COLORS["6"]],
  ["SAFETY CAR", STATUS_COLORS["4"]],
  ["DOUBLE YELLOW", STATUS_COLORS["2"]],
  ["YELLOW", STATUS_COLORS["2"]],
];

const tint = (text: string) => TINTS.find(([p]) => text.toUpperCase().startsWith(p))?.[1];

export function MessageFeed({ items, laps }: { items: Timeline["messages"]; laps: Timeline["laps"] }) {
  return (
    <div className="feed">
      <h4>Race control</h4>
      {items.length === 0 && <div className="muted">No messages yet</div>}
      {items.map((m, i) => {
        const lap = lapAt(laps, m.t);
        const c = tint(m.text);
        return (
          <div key={`${m.t}-${i}`} className="msg" style={c ? { borderLeftColor: c } : undefined}>
            <span className="muted">{lap != null ? `L${lap}` : `t ${Math.round(m.t)} s`}</span> {m.text}
          </div>
        );
      })}
    </div>
  );
}
