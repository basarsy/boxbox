export const TWO_PI = Math.PI * 2;

/** Angle 0 is at the top (12 o'clock) and increases clockwise. */
export function angleToXY(angle: number, cx: number, cy: number, r: number): { x: number; y: number } {
  return { x: cx + r * Math.sin(angle), y: cy - r * Math.cos(angle) };
}

/** Convert a circle angle to the canvas arc() convention (0 = 3 o'clock, clockwise). */
export function toCanvasAngle(angle: number): number {
  return angle - Math.PI / 2;
}
