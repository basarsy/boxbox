import { expect, test } from "vitest";
import { interpolateAngle } from "./interpolate";

test("interpolation crosses the line forward", () => {
  const a0 = 2 * Math.PI - 0.02, a1 = 0.02;
  expect(interpolateAngle(a0, a1, 0.5)).toBeCloseTo(0, 6);
});
test("interpolation never goes backwards", () => {
  expect(interpolateAngle(1.0, 1.2, 0.5)).toBeCloseTo(1.1);
});
