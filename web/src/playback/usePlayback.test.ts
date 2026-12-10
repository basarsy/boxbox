import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { CarFrames, FramesChunk } from "../api";
import { PlaybackClock, carAngleAt } from "./usePlayback";

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("requestAnimationFrame", (cb: (ts: number) => void) =>
    setTimeout(() => cb(performance.now()), 16),
  );
  vi.stubGlobal("cancelAnimationFrame", (id: number) => clearTimeout(id));
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("PlaybackClock", () => {
  it("seek clamps to range", () => {
    const c = new PlaybackClock(10, 100);
    c.seek(-5);
    expect(c.getState().t).toBe(10);
    c.seek(500);
    expect(c.getState().t).toBe(100);
    c.seek(42);
    expect(c.getState().t).toBe(42);
  });

  it("play advances t by speed x elapsed", () => {
    const c = new PlaybackClock(0, 1000);
    c.play();
    vi.advanceTimersByTime(1000);
    expect(c.getState().t).toBeCloseTo(1, 1);
    c.setSpeed(8);
    const before = c.getState().t;
    vi.advanceTimersByTime(1000);
    expect(c.getState().t - before).toBeCloseTo(8, 0);
    c.pause();
    const paused = c.getState().t;
    vi.advanceTimersByTime(1000);
    expect(c.getState().t).toBe(paused);
    expect(c.getState().playing).toBe(false);
  });

  it("getT is stable across ticks and reads the live time", () => {
    const c = new PlaybackClock(0, 1000);
    const g = c.getT;
    c.play();
    vi.advanceTimersByTime(500);
    expect(c.getT).toBe(g);
    expect(g()).toBe(c.getState().t);
    expect(g()).toBeGreaterThan(0.3);
  });

  it("stops at t1", () => {
    const c = new PlaybackClock(0, 2);
    c.setSpeed(16);
    c.play();
    vi.advanceTimersByTime(1000);
    expect(c.getState().t).toBe(2);
    expect(c.getState().playing).toBe(false);
  });
});

function car(p: Partial<CarFrames>): CarFrames {
  const n = p.angle?.length ?? 0;
  const nul = Array<null>(n).fill(null);
  return {
    angle: [], lap: nul, x: nul, y: nul, in_pit: nul, laps_down: nul,
    retired: Array<boolean>(n).fill(false), stale: Array<boolean>(n).fill(false), ...p,
  };
}

describe("carAngleAt", () => {
  const mk = (c: Partial<CarFrames>, t = [0, 1, 2]): FramesChunk => ({ t, cars: { AAA: car(c) } });

  it("interpolates between samples", () => {
    const f = mk({ angle: [0, 1, 2] });
    expect(carAngleAt(f, "AAA", 0.5)).toBeCloseTo(0.5);
  });

  it("stale samples hold position", () => {
    const f = mk({ angle: [1, 3, 3], stale: [false, true, true] });
    expect(carAngleAt(f, "AAA", 0.5)).toBe(1);
  });

  it("null next sample holds position", () => {
    const f = mk({ angle: [1, null as unknown as number, 3] });
    expect(carAngleAt(f, "AAA", 0.5)).toBe(1);
  });

  it("retired car is hidden", () => {
    const f = mk({ angle: [1, 2, null as unknown as number], retired: [false, true, true] });
    expect(carAngleAt(f, "AAA", 1.5)).toBeNull();
    expect(carAngleAt(f, "ZZZ", 1.5)).toBeNull();
  });

  it("wraps forward across the lap line", () => {
    const f = mk({ angle: [6.0, 0.2, 0.4] });
    const a = carAngleAt(f, "AAA", 0.5)!;
    expect(a).toBeGreaterThan(6.0);
    expect(a).toBeLessThan(2 * Math.PI);
  });
});
