import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  fetchCircle, fetchFrames, fetchRace, fetchRaces, fetchTimeline, fetchTower,
  type CircleInfo, type FramesChunk, type RaceMeta, type RaceSummary, type Timeline, type TowerRow,
} from "./api";
import { DriverCard } from "./components/DriverCard";
import { InsetMap, type MapDot } from "./components/InsetMap";
import { Legend } from "./components/Legend";
import { MessageFeed } from "./components/MessageFeed";
import { RaceCircle, type CarDot, type Focus } from "./components/RaceCircle";
import { StatusBar } from "./components/StatusBar";
import { TimelineBar } from "./components/TimelineBar";
import { TimingTower } from "./components/TimingTower";
import { evictWindows, near, retryDelayMs, windowIndex, windowRange, windowsToLoad } from "./playback/windows";
import { carAngleAt, carStateAt, carXYAt, usePlayback, type Speed } from "./playback/usePlayback";
import { feedAt, lapAt, neighbours, nextLapStart, prevLapStart, statusAt, toggleFocus, weatherAt } from "./viewer/derive";
import { keyAction } from "./viewer/keys";

const SPEEDS: Speed[] = [1, 2, 4, 8, 16];

interface Loaded { meta: RaceMeta; timeline: Timeline }

async function loadRace(season: number, round: number): Promise<Loaded> {
  const [meta, timeline] = await Promise.all([fetchRace(season, round), fetchTimeline(season, round)]);
  return { meta, timeline };
}

function Viewer({ season, round, data, picker }: { season: number; round: number; data: Loaded; picker: ReactNode }) {
  const { meta, timeline } = data;
  const t0 = meta.frames_t0;
  const t1 = meta.frames_t1;
  const pb = usePlayback({ t0, t1 });
  const [chunks, setChunks] = useState<Map<number, FramesChunk>>(() => new Map());
  const requested = useRef(new Set<number>());
  const wanted = useRef(0);
  const tokens = useRef(new Map<number, number>());
  const nextToken = useRef(0);
  const [frameError, setFrameError] = useState<string | null>(null);
  const [tower, setTower] = useState<TowerRow[]>([]);
  const [circles, setCircles] = useState<Map<number, CircleInfo>>(new Map());
  const circleReq = useRef(new Set<number>());
  const [selected, setSelected] = useState<string | null>(null);
  const [legend, setLegend] = useState(false);
  const { getT } = pb;

  const colors = useMemo(
    () => Object.fromEntries(meta.drivers.map((d) => [d.code, d.color.startsWith("#") ? d.color : `#${d.color}`])),
    [meta],
  );

  // frames: absolute 120 s windows; keep win-1..win+1, load current and next, retry on failure
  const win = windowIndex(pb.t);
  const mounted = useRef(true);
  const timers = useRef(new Set<ReturnType<typeof setTimeout>>());
  useEffect(() => {
    mounted.current = true;
    const pending = timers.current;
    return () => {
      mounted.current = false;
      pending.forEach(clearTimeout);
    };
  }, []);
  useEffect(() => {
    wanted.current = win;
    requested.current = evictWindows(requested.current, win);
    // a load is abandoned once its window is no longer near; only its own token may clear `requested`
    const release = (k: number, token: number) => {
      if (tokens.current.get(k) === token) {
        tokens.current.delete(k);
        requested.current.delete(k);
      }
    };
    const load = (k: number, token: number, attempt: number) => {
      if (!mounted.current || !near(k, wanted.current)) return release(k, token);
      const [a, b] = windowRange(k);
      fetchFrames(season, round, a, b)
        .then((c) => {
          if (!mounted.current || !near(k, wanted.current)) return release(k, token);
          setFrameError(null);
          setChunks((m) => evictWindows(new Map(m).set(k, c), wanted.current));
        })
        .catch((e: Error) => {
          if (!mounted.current || !near(k, wanted.current)) return release(k, token);
          setFrameError(`frames ${k}: ${e.message} (retrying)`);
          const id = setTimeout(() => {
            timers.current.delete(id);
            load(k, token, attempt + 1);
          }, retryDelayMs(attempt));
          timers.current.add(id);
        });
    };
    for (const k of windowsToLoad(getT(), t0, t1)) {
      if (requested.current.has(k)) continue;
      requested.current.add(k);
      const token = ++nextToken.current;
      tokens.current.set(k, token);
      load(k, token, 0);
    }
  }, [win, season, round, t0, t1, getT]);

  // tower: 2 Hz while playing; once on pause and (debounced) on seek; one request in flight
  const seekKey = pb.playing ? null : pb.t;
  useEffect(() => {
    let inflight = false;
    let again = false;
    let alive = true;
    const poll = () => {
      if (inflight) { again = true; return; }
      inflight = true;
      fetchTower(season, round, getT())
        .then((rows) => { if (alive) setTower(rows); })
        .catch(() => {})
        .finally(() => {
          inflight = false;
          if (again && alive) { again = false; poll(); }
        });
    };
    let id: ReturnType<typeof setTimeout> | ReturnType<typeof setInterval>;
    if (pb.playing) {
      poll();
      id = setInterval(poll, 500);
    } else {
      id = setTimeout(poll, 120);
    }
    return () => { alive = false; clearInterval(id); clearTimeout(id); };
  }, [season, round, pb.playing, seekKey, getT]);

  const frames = chunks.get(win) ?? null;
  const leader = tower[0]?.driver;
  const lap = frames && leader ? (carStateAt(frames, leader, pb.t)?.lap ?? null) : null;

  // circle layout of the leader's current lap, cached by lap
  useEffect(() => {
    if (lap == null || circleReq.current.has(lap)) return;
    circleReq.current.add(lap);
    fetchCircle(season, round, lap)
      .then((c) => setCircles((m) => new Map(m).set(lap, c)))
      .catch(() => circleReq.current.delete(lap));
  }, [lap, season, round]);
  const circle = useMemo(() => {
    const want = lap ?? 1;
    let best: number | null = null;
    for (const k of circles.keys()) if (best == null || Math.abs(k - want) < Math.abs(best - want)) best = k;
    return best == null ? null : (circles.get(best) ?? null);
  }, [circles, lap]);

  const compounds = useMemo(() => new Map(tower.map((r) => [r.driver, r.compound])), [tower]);
  const { cars, dots } = useMemo(() => {
    const cars: CarDot[] = [];
    const dots: MapDot[] = [];
    if (!frames) return { cars, dots };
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

  const pick = (d: string) => setSelected((cur) => toggleFocus(cur, d));
  const prevLap = prevLapStart(timeline.laps, pb.t);
  const nextLap = nextLapStart(timeline.laps, pb.t);
  const { play, pause, seek, setSpeed, playing } = pb;
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const a = keyAction({
        key: e.key, shiftKey: e.shiftKey, ctrlKey: e.ctrlKey, metaKey: e.metaKey, altKey: e.altKey,
        targetTag: (e.target as HTMLElement | null)?.tagName ?? "",
      });
      if (!a) return;
      e.preventDefault();
      const t = getT();
      if (a.kind === "toggle") (playing ? pause : play)();
      else if (a.kind === "seek") seek(t + a.dt);
      else if (a.kind === "lap") {
        const to = a.dir < 0 ? prevLapStart(timeline.laps, t) : nextLapStart(timeline.laps, t);
        if (to != null) seek(to);
      } else if (a.kind === "speed") setSpeed(a.speed);
      else setSelected(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [getT, play, pause, seek, setSpeed, playing, timeline]);
  const focus = useMemo<Focus>(() => {
    if (!selected) return { driver: null, near: new Set(), gaps: {} };
    const { ahead, behind, self } = neighbours(tower, selected);
    const fmt = (v: number | string | null, sign: string) =>
      v == null ? "" : typeof v === "string" ? v : `${sign}${v.toFixed(1)}`;
    const near = new Set<string>();
    const gaps: Record<string, string> = {};
    if (ahead) { near.add(ahead.driver); gaps[ahead.driver] = fmt(self?.interval_s ?? null, "+"); }
    if (behind) { near.add(behind.driver); gaps[behind.driver] = fmt(behind.interval_s, "\u2212"); }
    return { driver: selected, near, gaps };
  }, [selected, tower]);

  const labelled = useMemo(() => {
    const s = new Set(tower.slice(0, 3).map((r) => r.driver));
    if (selected) s.add(selected);
    return s;
  }, [tower, selected]);

  const status = statusAt(timeline.track_status, pb.t);
  const weather = weatherAt(timeline.weather, pb.t);
  const feed = useMemo(() => feedAt(timeline.messages, pb.t), [timeline, pb.t]);
  const lapNow = lap ?? lapAt(timeline.laps, pb.t);
  const card = selected ? neighbours(tower, selected) : null;
  const driverInfo = meta.drivers.find((d) => d.code === selected);

  return (
    <>
      <StatusBar
        picker={picker} status={status} lap={lapNow} totalLaps={meta.total_laps}
        weather={weather} speed={pb.speed} onToggleLegend={() => setLegend((v) => !v)}
      />
      {legend && <Legend />}
      <div className="viewer">
        <div className="main">
          {circle ? (
            <RaceCircle circle={circle} cars={cars} size={640} labelled={labelled} focus={focus} onPick={pick} />
          ) : <p>Loading circle...</p>}
          {!frames && <p>Loading frames...</p>}
          {frameError && <p className="error">{frameError}</p>}
          <div className="controls">
            <button disabled={prevLap == null} title="Previous lap (Shift+←)" onClick={() => prevLap != null && pb.seek(prevLap)}>⏮</button>
            <button onClick={pb.playing ? pb.pause : pb.play} title="Play/pause (Space)">{pb.playing ? "Pause" : "Play"}</button>
            <button disabled={nextLap == null} title="Next lap (Shift+→)" onClick={() => nextLap != null && pb.seek(nextLap)}>⏭</button>
            {SPEEDS.map((s) => (
              <button key={s} className={s === pb.speed ? "active" : ""} onClick={() => pb.setSpeed(s)}>{s}x</button>
            ))}
            <span>t {pb.t.toFixed(1)} s</span>
          </div>
          <TimelineBar timeline={timeline} t0={t0} t1={t1} t={pb.t} onSeek={pb.seek} />
        </div>
        <div className="side">
          <InsetMap layout={meta.layout} dots={dots} size={220} focus={selected} near={focus.near} onPick={pick} />
          {card?.self && (
            <DriverCard
              row={card.self} ahead={card.ahead} behind={card.behind}
              color={colors[card.self.driver] ?? "#888"} team={driverInfo?.team ?? ""}
            />
          )}
          <TimingTower rows={tower} colors={colors} selected={selected} onSelect={pick} />
          <MessageFeed items={feed} laps={timeline.laps} />
        </div>
      </div>
    </>
  );
}

export default function App() {
  const [races, setRaces] = useState<RaceSummary[]>([]);
  const [sel, setSel] = useState<RaceSummary | null>(null);
  const [loaded, setLoaded] = useState<{ key: string; data: Loaded } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [racesLoaded, setRacesLoaded] = useState(false);

  useEffect(() => {
    fetchRaces()
      .then((r) => { setRaces(r); setSel(r[0] ?? null); setRacesLoaded(true); })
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
  const picker = racesLoaded && races.length === 0 ? (
    <span className="empty">No races built yet — run `uv run boxbox build --all`</span>
  ) : (
    <select
      value={sel ? `${sel.season}/${sel.round}` : ""}
      onChange={(e) => {
        setError(null);
        setSel(races.find((r) => `${r.season}/${r.round}` === e.target.value) ?? null);
      }}
    >
      {races.map((r) => (
        <option key={`${r.season}/${r.round}`} value={`${r.season}/${r.round}`}>
          {r.season} R{r.round} {r.name}
        </option>
      ))}
    </select>
  );
  return (
    <div className="app">
      {error && <span className="error">{error}</span>}
      {sel && data ? (
        <Viewer key={`${sel.season}/${sel.round}`} season={sel.season} round={sel.round} data={data} picker={picker} />
      ) : (
        <div className="statusbar">{picker}</div>
      )}
    </div>
  );
}
