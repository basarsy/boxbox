export const API_BASE = "http://127.0.0.1:8000";

export type SectorKind = "slow" | "medium" | "fast" | "straight" | "traction";
export type Compound = "SOFT" | "MEDIUM" | "HARD" | "INTERMEDIATE" | "WET" | "UNKNOWN";

export interface RaceSummary { season: number; round: number; name: string }

export interface DriverInfo { code: string; number: number; team: string; color: string }

export interface Layout {
  lap_length_m: number;
  centre_dist: number[];
  centre_x: number[];
  centre_y: number[];
  corners: { number: number; letter: string; dist_m: number }[];
  mini_sectors: { index: number; start_m: number; end_m: number; kind: SectorKind }[];
  pit_entry_m: number | null;
  pit_exit_m: number | null;
  drs_zones: [number, number][];
}

export interface RaceMeta {
  name: string;
  total_laps: number;
  frames_t0: number;
  frames_t1: number;
  drivers: DriverInfo[];
  layout: Layout;
  [key: string]: unknown;
}

export interface CircleInfo {
  total_s: number;
  corners: { number: number; letter: string; angle: number }[];
  sectors: { index: number; start_angle: number; end_angle: number; kind: SectorKind }[];
  pit: { entry_angle: number | null; exit_angle: number | null };
  drs: { start_angle: number; end_angle: number }[];
}

export interface CarFrames {
  angle: (number | null)[];
  lap: (number | null)[];
  x: (number | null)[];
  y: (number | null)[];
  in_pit: (boolean | null)[];
  laps_down: (number | null)[];
  retired: (boolean | null)[];
  stale: (boolean | null)[];
}

export interface FramesChunk { t: number[]; cars: Record<string, CarFrames> }

export interface TowerRow {
  position: number;
  driver: string;
  gap_to_leader_s: number | string | null;
  interval_s: number | string | null;
  compound: Compound | null;
  tyre_age: number | null;
  stops: number;
  status: "RUN" | "PIT" | "OUT";
  grid: number | null;
}

export interface Timeline {
  track_status: { t0: number; t1: number; code: string }[];
  weather: { t: number; air_c: number | null; track_c: number | null; rain: boolean | number | null }[];
  messages: { t: number; text: string }[];
  laps: { lap: number; t: number }[];
}

async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(API_BASE + path);
  if (!res.ok) throw new Error(`${path}: ${res.status}`);
  return (await res.json()) as T;
}

const race = (s: number, r: number) => `/api/races/${s}/${r}`;

export const fetchRaces = () => getJson<RaceSummary[]>("/api/races");
export const fetchRace = (s: number, r: number) => getJson<RaceMeta>(race(s, r));
export const fetchCircle = (s: number, r: number, lap: number) =>
  getJson<CircleInfo>(`${race(s, r)}/circle/${lap}`);
export const fetchFrames = (s: number, r: number, t0: number, t1: number) =>
  getJson<FramesChunk>(`${race(s, r)}/frames?t0=${t0}&t1=${t1}`);
export const fetchTower = (s: number, r: number, t: number) =>
  getJson<TowerRow[]>(`${race(s, r)}/tower?t=${t}`);
export const fetchTimeline = (s: number, r: number) => getJson<Timeline>(`${race(s, r)}/timeline`);
