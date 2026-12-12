import type { Timeline, TowerRow } from "../api";
import { STATUS_COLORS, STATUS_LABELS } from "../circle/palette";

type Status = Timeline["track_status"][number];
type Message = Timeline["messages"][number];
type Lap = Timeline["laps"][number];
type Weather = Timeline["weather"][number];

export interface StatusInfo { code: string; label: string; color: string; green: boolean }

export function statusAt(track: Status[], t: number): StatusInfo | null {
  if (track.length === 0) return null;
  let s = track[0];
  for (const x of track) if (x.t0 <= t) s = x;
  return {
    code: s.code,
    label: STATUS_LABELS[s.code] ?? `STATUS ${s.code}`,
    color: STATUS_COLORS[s.code] ?? "#555",
    green: s.code === "1",
  };
}

export function feedAt(msgs: Message[], t: number, n = 5): Message[] {
  return msgs.filter((m) => m.t <= t).slice(-n).reverse();
}

export function lapAt(laps: Lap[], t: number): number | null {
  let lap: number | null = null;
  for (const l of laps) if (l.t <= t) lap = l.lap;
  return lap;
}

/** Start of the current lap if more than 2 s into it, otherwise the previous lap's start. */
export function prevLapStart(laps: Lap[], t: number): number | null {
  const before = laps.filter((l) => l.t <= t);
  if (before.length === 0) return null;
  const cur = before[before.length - 1];
  if (t - cur.t > 2 || before.length === 1) return cur.t;
  return before[before.length - 2].t;
}

export function nextLapStart(laps: Lap[], t: number): number | null {
  return laps.find((l) => l.t > t)?.t ?? null;
}

export interface WeatherRun { t0: number; t1: number; rain: boolean; air_c: number | null; track_c: number | null }

export function weatherRuns(w: Weather[], t1: number): WeatherRun[] {
  const runs: WeatherRun[] = [];
  for (const x of w) {
    const rain = Boolean(x.rain);
    const last = runs[runs.length - 1];
    if (last && last.rain === rain) continue;
    if (last) last.t1 = x.t;
    runs.push({ t0: x.t, t1, rain, air_c: x.air_c, track_c: x.track_c });
  }
  return runs;
}

/** Latest reading at or before t; the first reading if t is before all of them. */
export function weatherAt(w: Weather[], t: number): Weather | null {
  if (w.length === 0) return null;
  let r = w[0];
  for (const x of w) if (x.t <= t) r = x;
  return r;
}

export function placesGained(row: TowerRow): number | null {
  return row.grid == null || row.status === "OUT" ? null : row.grid - row.position;
}

export function neighbours(rows: TowerRow[], driver: string) {
  const i = rows.findIndex((r) => r.driver === driver);
  if (i < 0) return { ahead: null, behind: null, self: null };
  // retired cars sit at the bottom of the tower and are not on track, so they are never a neighbour
  if (rows[i].status === "OUT") return { ahead: null, behind: null, self: rows[i] };
  const running = (r: TowerRow | undefined) => (r && r.status !== "OUT" ? r : null);
  return { ahead: running(rows[i - 1]), behind: running(rows[i + 1]), self: rows[i] };
}

export function focusOpacity(driver: string, focus: string | null, near: Set<string>): number {
  if (focus == null || driver === focus) return 1;
  return near.has(driver) ? 0.6 : 0.25;
}

export function toggleFocus(current: string | null, picked: string): string | null {
  return current === picked ? null : picked;
}
