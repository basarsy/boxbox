/** Absolute 120 s frame windows: window k covers [k*120, (k+1)*120]. */
export const WINDOW_S = 120;
/** Each fetch starts this early; WINDOW_S + OVERLAP_S must stay <= the API's MAX_WINDOW_S (125 s). */
export const OVERLAP_S = 1;

export const windowIndex = (t: number) => Math.floor(t / WINDOW_S);

/** Fetch range of window k, starting 1 s early so interpolation works across the boundary. */
export const windowRange = (k: number): [number, number] => [k * WINDOW_S - OVERLAP_S, (k + 1) * WINDOW_S];

/** Windows (current, then next) that overlap the frame range [t0, t1]. */
export function windowsToLoad(t: number, t0: number, t1: number): number[] {
  const k = windowIndex(t);
  return [k, k + 1].filter((w) => w * WINDOW_S <= t1 && (w + 1) * WINDOW_S >= t0);
}

export const near = (k: number, win: number) => Math.abs(k - win) <= 1;

/** Keep only windows win-1..win+1. */
export function evictWindows<V>(c: Map<number, V>, win: number): Map<number, V>;
export function evictWindows(c: Set<number>, win: number): Set<number>;
export function evictWindows(c: Map<number, unknown> | Set<number>, win: number) {
  if (c instanceof Map) return new Map([...c].filter(([k]) => near(k, win)));
  return new Set([...c].filter((k) => near(k, win)));
}

/** Delay before retry number `attempt` (0-based): 1 s, 2 s, 4 s, then every 4 s. */
export const retryDelayMs = (attempt: number) => Math.min(1000 * 2 ** attempt, 4000);
