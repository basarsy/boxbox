import type { Speed } from "../playback/usePlayback";

export type KeyAction =
  | { kind: "toggle" }
  | { kind: "seek"; dt: number }
  | { kind: "lap"; dir: -1 | 1 }
  | { kind: "speed"; speed: Speed }
  | { kind: "clearFocus" };

const SPEED_KEYS: Record<string, Speed> = { "1": 1, "2": 2, "3": 4, "4": 8, "5": 16 };
const FORM_TAGS = new Set(["SELECT", "INPUT", "TEXTAREA"]);

export interface KeyInput {
  key: string;
  shiftKey: boolean;
  targetTag: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
}

export function keyAction(e: KeyInput): KeyAction | null {
  const tag = e.targetTag.toUpperCase();
  if (FORM_TAGS.has(tag) || e.ctrlKey || e.metaKey || e.altKey) return null;
  // a focused button activates itself on Space; handling it here too would toggle twice
  if (e.key === " " && tag === "BUTTON") return null;
  switch (e.key) {
    case " ": return { kind: "toggle" };
    case "ArrowLeft": return e.shiftKey ? { kind: "lap", dir: -1 } : { kind: "seek", dt: -10 };
    case "ArrowRight": return e.shiftKey ? { kind: "lap", dir: 1 } : { kind: "seek", dt: 10 };
    case "Escape": return { kind: "clearFocus" };
  }
  const speed = SPEED_KEYS[e.key];
  return speed ? { kind: "speed", speed } : null;
}
