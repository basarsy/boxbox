import { useEffect, useMemo, useRef, useState } from "react";
import {
  fetchCircle, fetchFrames, fetchRace, fetchRaces, fetchTimeline, fetchTower,
  type CircleInfo, type FramesChunk, type RaceMeta, type RaceSummary, type Timeline, type TowerRow,
} from "./api";
import { InsetMap, type MapDot } from "./components/InsetMap";
import { RaceCircle, type CarDot } from "./components/RaceCircle";
import { TimelineBar } from "./components/TimelineBar";
import { TimingTower } from "./components/TimingTower";
import { carAngleAt, carStateAt, carXYAt, usePlayback, type Speed } from "./playback/usePlayback";

const WINDOW_S = 120;
const SPEEDS: Speed[] = [1, 2, 4, 8, 16];

interface Loaded { meta: RaceMeta; timeline: Timeline; first: FramesChunk; t0: number; t1: number }

/** Race bounds: t0 = first frame time of the [0, 120] window; t1 = end of the last track-status span. */
async function loadRace(season: number, round: number): Promise<Loaded> {
  const [meta, timeline, first] = await Promise.all([
    fetchRace(season, round),
    fetchTimeline(season, round),
    fetchFrames(season, round, 0, WINDOW_S),
  ]);
  const t0 = first.t[0] ?? 0;
  const t1 = timeline.track_status.at(-1)?.t1 ?? t0;
  return { meta, timeline, first, t0, t1 };
}

function Viewer({ season, round, data }: { season: number; round: number; data: Loaded }) {
  const { meta, timeline, t0, t1 } = data;
  const pb = usePlayback({ t0, t1 });
  const [chunks, setChunks] = useState<Map<number, FramesChunk>>(() => new Map([[0, data.first]]));
  const requested = useRef(new Set<number>([0]));
  const [tower, setTower] = useState<TowerRow[]>([]);
  const [circles, setCircles] = useState<Map<number, CircleInfo>>(new Map());
  const circleReq = useRef(new Set<number>());
  const [selected, setSelected] = useState<string | null>(null);
  const tRef = useRef(pb.t);
  useEffect(() => { tRef.current = pb.t; }, [pb.t]);

  const colors = useMemo(
    () => Object.fromEntries(meta.drivers.map((d) => [d.code, d.color.startsWith("#") ? d.color : `#${d.color}`])),
    [meta],
  );

  // frames: current 120 s window plus the next one (prefetch)
  const win = Math.max(0, Math.floor((pb.t - t0) / WINDOW_S));
  useEffect(() => {
    for (const k of [win, win + 1]) {
      if (requested.current.has(k) || t0 + k * WINDOW_S > t1) continue;
      requested.current.add(k);
      fetchFrames(season, round, t0 + k * WINDOW_S, t0 + (k + 1) * WINDOW_S)
        .then((c) => setChunks((m) => new Map(m).set(k, c)))
        .catch(() => requested.current.delete(k));
    }
  }, [win, season, round, t0, t1]);

  // tower: poll at 2 Hz
  useEffect(() => {
    let seq = 0;
    let latest = 0;
    const poll = () => {
      const mine = ++seq;
      fetchTower(season, round, tRef.current)
        .then((rows) => {
          if (mine > latest) { latest = mine; setTower(rows); }
        })
        .catch(() => {});
    };
    poll();
    const id = setInterval(poll, 500);
    return () => clearInterval(id);
  }, [season, round]);

  const frames = chunks.get(win) ?? chunks.get(win - 1) ?? data.first;
  const leader = tower[0]?.driver;
  const lap = Math.max(1, (leader ? carStateAt(frames, leader, pb.t)?.lap : null) ?? 1);

  // circle layout of the leader's current lap, cached by lap
  useEffect(() => {
    if (circleReq.current.has(lap)) return;
    circleReq.current.add(lap);
    fetchCircle(season, round, lap)
      .then((c) => setCircles((m) => new Map(m).set(lap, c)))
      .catch(() => circleReq.current.delete(lap));
  }, [lap, season, round]);
  const circle = circles.get(lap) ?? circles.get([...circles.keys()].at(-1) ?? -1) ?? null;

  const compounds = useMemo(() => new Map(tower.map((r) => [r.driver, r.compound])), [tower]);
  const { cars, dots } = useMemo(() => {
    const cars: CarDot[] = [];
    const dots: MapDot[] = [];
    for (const d of meta.drivers) {
      const angle = carAngleAt(frames, d.code, pb.t);
      if (angle == null) continue;
      const s = carStateAt(frames, d.code, pb.t);
      const color = colors[d.code];
      cars.push({
        driver: d.code, angle, color, compound: compounds.get(d.code) ?? null,
        lapsDown: s?.lapsDown ?? 0, inPit: s?.inPit ?? false,
      });
      const xy = carXYAt(frames, d.code, pb.t);
      if (xy) dots.push({ driver: d.code, ...xy, color });
    }
    return { cars, dots };
  }, [frames, pb.t, meta, colors, compounds]);

  const labelled = useMemo(() => {
    const s = new Set(tower.slice(0, 3).map((r) => r.driver));
    if (selected) s.add(selected);
    return s;
  }, [tower, selected]);

  return (
    <div className="viewer">
      <div className="main">
        {circle ? <RaceCircle circle={circle} cars={cars} size={640} labelled={labelled} /> : <p>Loading circle...</p>}
        <div className="controls">
          <button onClick={pb.playing ? pb.pause : pb.play}>{pb.playing ? "Pause" : "Play"}</button>
          {SPEEDS.map((s) => (
            <button key={s} className={s === pb.speed ? "active" : ""} onClick={() => pb.setSpeed(s)}>{s}x</button>
          ))}
          <span>lap {lap}/{meta.total_laps} &middot; t {pb.t.toFixed(1)} s</span>
        </div>
        <TimelineBar timeline={timeline} t0={t0} t1={t1} t={pb.t} onSeek={pb.seek} />
      </div>
      <div className="side">
        <InsetMap layout={meta.layout} dots={dots} size={220} />
        <TimingTower rows={tower} colors={colors} selected={selected} onSelect={setSelected} />
      </div>
    </div>
  );
}

export default function App() {
  const [races, setRaces] = useState<RaceSummary[]>([]);
  const [sel, setSel] = useState<RaceSummary | null>(null);
  const [loaded, setLoaded] = useState<{ key: string; data: Loaded } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchRaces()
      .then((r) => { setRaces(r); setSel(r[0] ?? null); })
      .catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!sel) return;
    let live = true;
    loadRace(sel.season, sel.round)
      .then((d) => live && setLoaded({ key: `${sel.season}/${sel.round}`, data: d }))
      .catch((e: Error) => live && setError(e.message));
    return () => { live = false; };
  }, [sel]);

  const selKey = sel ? `${sel.season}/${sel.round}` : null;
  const data = loaded && loaded.key === selKey ? loaded.data : null;
  return (
    <div className="app">
      <header>
        <select
          value={sel ? `${sel.season}/${sel.round}` : ""}
          onChange={(e) => setSel(races.find((r) => `${r.season}/${r.round}` === e.target.value) ?? null)}
        >
          {races.map((r) => (
            <option key={`${r.season}/${r.round}`} value={`${r.season}/${r.round}`}>
              {r.season} R{r.round} {r.name}
            </option>
          ))}
        </select>
        {error && <span className="error">{error}</span>}
      </header>
      {sel && data && <Viewer key={`${sel.season}/${sel.round}`} season={sel.season} round={sel.round} data={data} />}
    </div>
  );
}
