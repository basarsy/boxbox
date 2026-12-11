import type { ReactNode } from "react";
import type { Timeline } from "../api";
import type { StatusInfo } from "../viewer/derive";

interface Props {
  picker: ReactNode;
  status: StatusInfo | null;
  lap: number | null;
  totalLaps: number;
  weather: Timeline["weather"][number] | null;
  speed: number;
  onToggleLegend: () => void;
}

const deg = (v: number | null) => (v == null ? "?" : `${Math.round(v)}°`);

export function StatusBar({ picker, status, lap, totalLaps, weather, speed, onToggleLegend }: Props) {
  return (
    <div className="statusbar">
      {picker}
      {status && (
        <span
          className={`flag ${status.green ? "green" : "alert"}`}
          style={status.green ? undefined : { background: status.color }}
        >
          {status.green && <span className="dot" style={{ background: status.color }} />}
          {status.label}
        </span>
      )}
      <span>Lap {lap ?? "–"}/{totalLaps}</span>
      {weather && (
        <span>
          Air {deg(weather.air_c)} Track {deg(weather.track_c)} {weather.rain ? "rain" : "dry"}
        </span>
      )}
      <span>{speed}x</span>
      <button className="legend-toggle" onClick={onToggleLegend}>Legend</button>
    </div>
  );
}
