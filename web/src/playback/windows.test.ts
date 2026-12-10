import { describe, expect, it } from "vitest";
import { OVERLAP_S, WINDOW_S, evictWindows, retryDelayMs, windowIndex, windowRange, windowsToLoad } from "./windows";

describe("windows", () => {
  it("indexes absolute windows of 120 s", () => {
    expect(windowIndex(0)).toBe(0);
    expect(windowIndex(119.9)).toBe(0);
    expect(windowIndex(120)).toBe(1);
    expect(windowIndex(305)).toBe(2);
  });

  it("fetch range stays within the API cap (MAX_WINDOW_S = 125 in app.py)", () => {
    for (const k of [0, 1, 7]) {
      const [a, b] = windowRange(k);
      expect(b - a).toBe(WINDOW_S + OVERLAP_S);
      expect(b - a).toBeLessThanOrEqual(125);
    }
  });

  it("fetch range overlaps the previous window by 1 s", () => {
    expect(windowRange(2)).toEqual([239, 360]);
    expect(windowRange(0)).toEqual([-1, 120]);
  });

  it("loads current and next window within a t0 that is not a multiple of 120", () => {
    // frames begin at 500 s, end at 900 s
    expect(windowsToLoad(510, 500, 900)).toEqual([4, 5]);
    expect(windowsToLoad(700, 500, 900)).toEqual([5, 6]);
    expect(windowsToLoad(890, 500, 900)).toEqual([7]);
  });

  it("evicts windows outside win-1..win+1", () => {
    const m = new Map([[1, "a"], [2, "b"], [3, "c"], [4, "d"], [6, "e"]]);
    expect([...evictWindows(m, 3).keys()]).toEqual([2, 3, 4]);
    const s = new Set([0, 3, 9]);
    expect([...evictWindows(s, 3)]).toEqual([3]);
  });

  it("retry backoff is 1, 2, 4 then 4 s", () => {
    expect([0, 1, 2, 3, 9].map(retryDelayMs)).toEqual([1000, 2000, 4000, 4000, 4000]);
  });
});
