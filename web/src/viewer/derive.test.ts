import { describe, expect, it } from "vitest";
import type { Timeline, TowerRow } from "../api";
import {
  feedAt, focusOpacity, lapAt, neighbours, nextLapStart, placesGained, prevLapStart,
  statusAt, toggleFocus, weatherAt, weatherRuns,
} from "./derive";

const row = (driver: string, position: number, extra: Partial<TowerRow> = {}): TowerRow => ({
  position, driver, gap_to_leader_s: null, interval_s: null, compound: null, tyre_age: null,
  stops: 0, status: "RUN", grid: null, ...extra,
});

describe("statusAt", () => {
  const track = [{ t0: 0, t1: 10, code: "1" }, { t0: 10, t1: 20, code: "4" }];
  it("finds the status at t", () => {
    expect(statusAt(track, 15)).toEqual({ code: "4", label: "SAFETY CAR", color: "#ef6c00", green: false });
    expect(statusAt(track, 5)?.green).toBe(true);
  });
  it("clamps before the first and after the last entry", () => {
    expect(statusAt(track, -50)?.code).toBe("1");
    expect(statusAt(track, 99)?.code).toBe("4");
  });
  it("returns null without data and labels unknown codes", () => {
    expect(statusAt([], 5)).toBeNull();
    expect(statusAt([{ t0: 0, t1: 1, code: "9" }], 0)).toMatchObject({ label: "STATUS 9", color: "#555" });
  });
});

describe("feedAt", () => {
  const msgs = [1, 2, 3, 4, 5, 6, 7].map((t) => ({ t, text: `m${t}` }));
  it("returns the latest n at or before t, newest first", () => {
    expect(feedAt(msgs, 6).map((m) => m.text)).toEqual(["m6", "m5", "m4", "m3", "m2"]);
    expect(feedAt(msgs, 0)).toEqual([]);
  });
});

describe("laps", () => {
  const laps = [{ lap: 1, t: 0 }, { lap: 2, t: 90 }, { lap: 3, t: 180 }];
  it("navigates lap starts", () => {
    expect(lapAt(laps, 100)).toBe(2);
    expect(lapAt(laps, -5)).toBeNull();
    expect(nextLapStart(laps, 100)).toBe(180);
    expect(nextLapStart(laps, 200)).toBeNull();
    expect(prevLapStart(laps, 100)).toBe(90);
    expect(prevLapStart(laps, 91)).toBe(0);
    expect(prevLapStart([], 5)).toBeNull();
    expect(nextLapStart([], 5)).toBeNull();
  });
});

describe("weather", () => {
  const w = (t: number, rain: boolean): Timeline["weather"][number] => ({ t, air_c: 20 + t, track_c: 30, rain });
  it("merges equal rain states into runs", () => {
    const runs = weatherRuns([w(0, false), w(1, false), w(2, true), w(3, true), w(4, false)], 10);
    expect(runs.map((r) => [r.t0, r.t1, r.rain])).toEqual([[0, 2, false], [2, 4, true], [4, 10, false]]);
    expect(weatherRuns([], 10)).toEqual([]);
  });
  it("finds the latest reading", () => {
    expect(weatherAt([w(0, false), w(5, true)], 6)?.air_c).toBe(25);
    expect(weatherAt([w(5, true)], 1)?.t).toBe(5);
    expect(weatherAt([], 1)).toBeNull();
  });
});

describe("tower helpers", () => {
  it("places gained", () => {
    expect(placesGained(row("A", 3, { grid: 5 }))).toBe(2);
    expect(placesGained(row("A", 3))).toBeNull();
  });
  it("shows no places gained for a retired driver", () => {
    expect(placesGained(row("A", 18, { grid: 5, status: "OUT" }))).toBeNull();
  });
  it("neighbours by tower order", () => {
    const rows = [row("A", 1), row("B", 2), row("C", 3), row("D", 4, { status: "OUT" })];
    expect(neighbours(rows, "B")).toMatchObject({ ahead: { driver: "A" }, behind: { driver: "C" }, self: { driver: "B" } });
    expect(neighbours(rows, "A").ahead).toBeNull();
    expect(neighbours(rows, "C").behind).toBeNull(); // a retired car is not a neighbour
    expect(neighbours(rows, "D")).toMatchObject({ ahead: null, behind: null, self: { driver: "D" } });
    expect(neighbours(rows, "Z")).toEqual({ ahead: null, behind: null, self: null });
  });
});

describe("focus", () => {
  it("opacity", () => {
    expect(focusOpacity("X", null, new Set())).toBe(1);
    expect(focusOpacity("X", "X", new Set())).toBe(1);
    expect(focusOpacity("Y", "X", new Set(["Y"]))).toBe(0.6);
    expect(focusOpacity("Z", "X", new Set(["Y"]))).toBe(0.25);
  });
  it("toggles", () => {
    expect(toggleFocus(null, "A")).toBe("A");
    expect(toggleFocus("A", "A")).toBeNull();
    expect(toggleFocus("A", "B")).toBe("B");
  });
});
