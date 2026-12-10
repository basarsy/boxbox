import { useEffect, useMemo, useSyncExternalStore } from "react";
import type { FramesChunk } from "../api";
import { interpolateAngle } from "../circle/interpolate";

export type Speed = 1 | 2 | 4 | 8 | 16;

export interface PlaybackState {
  t: number;
  playing: boolean;
  speed: Speed;
}

function lastIndexAtOrBefore(ts: number[], t: number): number {
  let lo = 0;
  let hi = ts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (ts[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Latest track x/y sample at or before t (for the inset map), or null if unknown/retired. */
export function carXYAt(frames: FramesChunk, driver: string, t: number): { x: number; y: number } | null {
  const car = frames.cars[driver];
  if (!car || frames.t.length === 0 || t < frames.t[0]) return null;
  const i = lastIndexAtOrBefore(frames.t, t);
  const x = car.x[i];
  const y = car.y[i];
  return car.retired[i] || x == null || y == null ? null : { x, y };
}

/**
 * Angle of a car at session time t, or null when it should not be drawn.
 * Holds the previous angle if the next sample is stale or missing; retired cars are hidden.
 */
export function carAngleAt(frames: FramesChunk, driver: string, t: number): number | null {
  const car = frames.cars[driver];
  const ts = frames.t;
  if (!car || ts.length === 0 || t < ts[0]) return null;
  const i = lastIndexAtOrBefore(ts, t);
  const prev = car.angle[i];
  if (car.retired[i] || prev == null) return null;
  const j = i + 1;
  if (j >= ts.length) return prev;
  const next = car.angle[j];
  if (car.stale[j] || next == null) return prev;
  return interpolateAngle(prev, next, (t - ts[i]) / (ts[j] - ts[i]));
}

/** Time-driven playback clock (framework independent so it can be tested without a DOM). */
export class PlaybackClock {
  private state: PlaybackState;
  private listeners = new Set<() => void>();
  private raf: number | null = null;
  private last = 0;

  readonly t0: number;
  readonly t1: number;

  constructor(t0: number, t1: number) {
    this.t0 = t0;
    this.t1 = t1;
    this.state = { t: t0, playing: false, speed: 1 };
  }

  getState = (): PlaybackState => this.state;
  /** Stable accessor for the current time (safe in effect dependency lists). */
  getT = (): number => this.state.t;

  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  private set(patch: Partial<PlaybackState>) {
    this.state = { ...this.state, ...patch };
    this.listeners.forEach((fn) => fn());
  }

  private clamp(t: number) {
    return Math.min(this.t1, Math.max(this.t0, t));
  }

  seek = (t: number) => this.set({ t: this.clamp(t) });
  setSpeed = (speed: Speed) => this.set({ speed });

  private tick = () => {
    const now = performance.now();
    const t = this.clamp(this.state.t + ((now - this.last) / 1000) * this.state.speed);
    this.last = now;
    if (t >= this.t1) {
      this.raf = null;
      this.set({ t, playing: false });
      return;
    }
    this.set({ t });
    this.raf = requestAnimationFrame(this.tick);
  };

  play = () => {
    if (this.state.playing) return;
    if (this.state.t >= this.t1) this.set({ t: this.t0 });
    this.last = performance.now();
    this.set({ playing: true });
    this.raf = requestAnimationFrame(this.tick);
  };

  pause = () => {
    if (this.raf != null) cancelAnimationFrame(this.raf);
    this.raf = null;
    if (this.state.playing) this.set({ playing: false });
  };
}

export function usePlayback({ t0, t1 }: { t0: number; t1: number }) {
  const clock = useMemo(() => new PlaybackClock(t0, t1), [t0, t1]);
  useEffect(() => () => clock.pause(), [clock]);
  const state = useSyncExternalStore(clock.subscribe, clock.getState);
  return { ...state, getT: clock.getT, play: clock.play, pause: clock.pause, seek: clock.seek, setSpeed: clock.setSpeed };
}

/** Discrete state (lap, pit, laps down) from the latest sample at or before t. */
export function carStateAt(
  frames: FramesChunk,
  driver: string,
  t: number,
): { lap: number | null; inPit: boolean; lapsDown: number } | null {
  const car = frames.cars[driver];
  if (!car || frames.t.length === 0 || t < frames.t[0]) return null;
  const i = lastIndexAtOrBefore(frames.t, t);
  return { lap: car.lap[i], inPit: !!car.in_pit[i], lapsDown: car.laps_down[i] ?? 0 };
}
