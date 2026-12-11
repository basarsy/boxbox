import { describe, expect, it } from "vitest";
import { keyAction } from "./keys";

const k = (key: string, shiftKey = false, targetTag = "BODY", mods: { ctrlKey?: boolean; metaKey?: boolean; altKey?: boolean } = {}) =>
  keyAction({ key, shiftKey, targetTag, ...mods });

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

  it("leaves browser shortcuts with Ctrl, Cmd or Alt alone", () => {
    expect(k("ArrowLeft", false, "BODY", { altKey: true })).toBeNull();
    expect(k("ArrowRight", false, "BODY", { metaKey: true })).toBeNull();
    expect(k("1", false, "BODY", { ctrlKey: true })).toBeNull();
  });
  it("lets a focused button handle Space itself, so play does not toggle twice", () => {
    expect(k(" ", false, "BUTTON")).toBeNull();
    expect(k("ArrowRight", false, "BUTTON")).toEqual({ kind: "seek", dt: 10 });
  });
});
