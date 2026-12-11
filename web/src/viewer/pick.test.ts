import { describe, expect, it } from "vitest";
import { pickCar } from "./pick";

describe("pickCar", () => {
  const pts = [{ driver: "A", x: 10, y: 10 }, { driver: "B", x: 16, y: 10 }];
  it("returns the nearest car within the radius", () => {
    expect(pickCar(pts, 11, 10, 8)).toBe("A");
    expect(pickCar(pts, 15, 10, 8)).toBe("B");
  });
  it("returns null on a miss", () => {
    expect(pickCar(pts, 100, 100, 8)).toBeNull();
    expect(pickCar([], 0, 0, 8)).toBeNull();
  });
});
