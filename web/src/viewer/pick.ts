export interface PickPoint { driver: string; x: number; y: number }

/** The driver whose point is nearest to (px, py) within `radius`, or null. */
export function pickCar(points: PickPoint[], px: number, py: number, radius: number): string | null {
  let best: string | null = null;
  let bestD = radius * radius;
  for (const p of points) {
    const d = (p.x - px) ** 2 + (p.y - py) ** 2;
    if (d <= bestD) { bestD = d; best = p.driver; }
  }
  return best;
}
