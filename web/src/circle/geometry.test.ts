import { expect, test } from "vitest";
import { angleToXY } from "./geometry";

test("angle 0 is top, pi/2 is right (clockwise)", () => {
  expect(angleToXY(0, 0, 0, 10)).toMatchObject({ x: 0, y: -10 });
  const p = angleToXY(Math.PI / 2, 0, 0, 10);
  expect(p.x).toBeCloseTo(10);
  expect(p.y).toBeCloseTo(0);
});
