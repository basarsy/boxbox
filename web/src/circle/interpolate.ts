import { TWO_PI } from "./geometry";

/** Interpolate between two circle angles, always moving forward (mod 2 pi). */
export function interpolateAngle(a0: number, a1: number, f: number): number {
  const fwd = (((a1 - a0) % TWO_PI) + TWO_PI) % TWO_PI;
  return (((a0 + fwd * f) % TWO_PI) + TWO_PI) % TWO_PI;
}
