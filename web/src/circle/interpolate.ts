import { TWO_PI } from "./geometry";

/**
 * Interpolate between two circle angles along the shorter arc (mod 2 pi).
 *
 * Cars move forward, and in practice a step is a few hundredths of a radian, so the shorter arc
 * is the forward one and the line crossing still works. A sample that steps back slightly would
 * read as "almost a full lap forward" if the arc were forced forward, so the car would spin once
 * round the circle for that one interval; the shorter arc moves it back instead.
 */
export function interpolateAngle(a0: number, a1: number, f: number): number {
  const d = ((((a1 - a0 + Math.PI) % TWO_PI) + TWO_PI) % TWO_PI) - Math.PI;
  return (((a0 + d * f) % TWO_PI) + TWO_PI) % TWO_PI;
}
