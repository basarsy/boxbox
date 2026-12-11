import { describe, expect, it } from "vitest";
import { keyAction } from "./keys";

const k = (key: string, shiftKey = false, targetTag = "BODY") => keyAction({ key, shiftKey, targetTag });

describe("keyAction", () => {
  it("maps playback keys", () => {
    expect(k(" ")).toEqual({ kind: "toggle" });
    expect(k("ArrowLeft")).toEqual({ kind: "seek", dt: -10 });
    expect(k("ArrowRight")).toEqual({ kind: "seek", dt: 10 });
    expect(k("ArrowRight", true)).toEqual({ kind: "lap", dir: 1 });
    expect(k("ArrowLeft", true)).toEqual({ kind: "lap", dir: -1 });
    expect(k("1")).toEqual({ kind: "speed", speed: 1 });
    expect(k("3")).toEqual({ kind: "speed", speed: 4 });
    expect(k("5")).toEqual({ kind: "speed", speed: 16 });
    expect(k("Escape")).toEqual({ kind: "clearFocus" });
    expect(k("x")).toBeNull();
  });
  it("ignores keys typed into form controls", () => {
    for (const tag of ["SELECT", "INPUT", "TEXTAREA"]) expect(k(" ", false, tag)).toBeNull();
  });
});
