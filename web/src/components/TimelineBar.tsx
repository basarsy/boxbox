import type { Timeline } from "../api";
import { STATUS_COLORS } from "../circle/palette";
import { weatherRuns } from "../viewer/derive";


interface Props {
  timeline: Timeline;
  t0: number;
  t1: number;
  t: number;
  onSeek: (t: number) => void;
}

export function TimelineBar({ timeline, t0, t1, t, onSeek }: Props) {
  const span = Math.max(t1 - t0, 1e-9);
  const pct = (x: number) => `${(Math.min(Math.max((x - t0) / span, 0), 1) * 100).toFixed(3)}%`;
  const seekFromEvent = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    onSeek(t0 + ((e.clientX - r.left) / r.width) * span);
  };
  return (
    <div
      className="timeline"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        seekFromEvent(e);
      }}
      onPointerMove={(e) => {
        if (e.buttons) seekFromEvent(e);
      }}
    >
      {timeline.track_status.map((s, i) => (
        <div
          key={i}
          className="band"
          title={`status ${s.code}`}
          style={{
            left: pct(s.t0),
            width: `${(((Math.min(s.t1, t1) - Math.max(s.t0, t0)) / span) * 100).toFixed(3)}%`,
            background: STATUS_COLORS[s.code] ?? "#555",
          }}
        />
      ))}
      <div className="ticks">
        {timeline.laps.filter((l) => l.t >= t0 && l.t <= t1).map((l) => (
          <div key={l.lap} className={l.lap % 10 === 0 ? "tick major" : "tick"} style={{ left: pct(l.t) }}>
            {l.lap % 10 === 0 && <span>{l.lap}</span>}
          </div>
        ))}
      </div>
      <div className="weather">
        {weatherRuns(timeline.weather, t1).map((w, i) => {
          const start = Math.max(w.t0, t0);
          const end = Math.min(w.t1, t1);
          return (
            <div
              key={i}
              title={`${w.rain ? "rain" : "dry"} ${Math.round(start)}–${Math.round(end)} s`}
              style={{
                left: pct(start),
                width: `${((Math.max(end - start, 0) / span) * 100).toFixed(3)}%`,
                background: w.rain ? "#1e6fdc" : "#3a3f4b",
              }}
            />
          );
        })}
      </div>
      <div className="handle" style={{ left: pct(t) }} />
    </div>
  );
}
