import type { Speed } from "../playback/usePlayback";

export type KeyAction =
  | { kind: "toggle" }
  | { kind: "seek"; dt: number }
  | { kind: "lap"; dir: -1 | 1 }
  | { kind: "speed"; speed: Speed }
  | { kind: "clearFocus" };

const SPEED_KEYS: Record<string, Speed> = { "1": 1, "2": 2, "3": 4, "4": 8, "5": 16 };
const FORM_TAGS = new Set(["SELECT", "INPUT", "TEXTAREA"]);

export function keyAction(e: { key: string; shiftKey: boolean; targetTag: string }): KeyAction | null {
  if (FORM_TAGS.has(e.targetTag.toUpperCase())) return null;
  switch (e.key) {
    case " ": return { kind: "toggle" };
    case "ArrowLeft": return e.shiftKey ? { kind: "lap", dir: -1 } : { kind: "seek", dt: -10 };
    case "ArrowRight": return e.shiftKey ? { kind: "lap", dir: 1 } : { kind: "seek", dt: 10 };
    case "Escape": return { kind: "clearFocus" };
  }
  const speed = SPEED_KEYS[e.key];
  return speed ? { kind: "speed", speed } : null;
}
