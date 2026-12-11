import type { Timeline } from "../api";
import { STATUS_COLORS } from "../circle/palette";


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
      <div className="weather">
        {timeline.weather.map((w, i) => {
          const start = Math.max(w.t, t0);
          const end = Math.min(timeline.weather[i + 1]?.t ?? t1, t1);
          return (
            <div
              key={i}
              title={`air ${w.air_c ?? "?"} C, track ${w.track_c ?? "?"} C`}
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
