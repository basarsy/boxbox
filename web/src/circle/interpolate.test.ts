import { expect, test } from "vitest";
import { interpolateAngle } from "./interpolate";

test("interpolation crosses the line forward", () => {
  const a0 = 2 * Math.PI - 0.02, a1 = 0.02;
  expect(interpolateAngle(a0, a1, 0.5)).toBeCloseTo(0, 6);
});
test("interpolation moves forward for a forward step", () => {
  expect(interpolateAngle(1.0, 1.2, 0.5)).toBeCloseTo(1.1);
});

test("a small backward step moves back instead of spinning a full lap", () => {
  // real data has rare samples where a car's angle steps back a little (2024 R4 STR at t=2342.9)
  expect(interpolateAngle(1.0, 0.9, 0.5)).toBeCloseTo(0.95, 6);
  // the same across the start line: 0.05 -> 2pi-0.05 is a 0.1 step back, so the midpoint stays on the line
  const mid = interpolateAngle(0.05, 2 * Math.PI - 0.05, 0.5);
  expect(Math.min(mid, 2 * Math.PI - mid)).toBeLessThan(1e-6);
});
