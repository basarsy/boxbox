import type { CircleInfo } from "./api";
import { RaceCircle, type CarDot } from "./components/RaceCircle";

// Placeholder data; replaced by live data in the next task.
const circle: CircleInfo = {
  total_s: 90,
  corners: [
    { number: 1, letter: "", angle: 0.5 },
    { number: 2, letter: "", angle: 1.1 },
    { number: 3, letter: "a", angle: 2.0 },
    { number: 4, letter: "", angle: 3.4 },
    { number: 5, letter: "", angle: 4.6 },
  ],
  sectors: [
    { index: 0, start_angle: 0, end_angle: 1.0, kind: "straight" },
    { index: 1, start_angle: 1.0, end_angle: 2.2, kind: "slow" },
    { index: 2, start_angle: 2.2, end_angle: 3.5, kind: "fast" },
    { index: 3, start_angle: 3.5, end_angle: 4.8, kind: "medium" },
    { index: 4, start_angle: 4.8, end_angle: 2 * Math.PI, kind: "traction" },
  ],
  pit: { entry_angle: 5.8, exit_angle: 0.6 },
  drs: [{ start_angle: 0.1, end_angle: 0.9 }],
};

const cars: CarDot[] = [
  { driver: "VER", angle: 0.3, color: "#3671c6", compound: "SOFT", lapsDown: 0, inPit: false },
  { driver: "NOR", angle: 2.5, color: "#ff8000", compound: "HARD", lapsDown: 0, inPit: false },
  { driver: "ALB", angle: 4.0, color: "#64c4ff", compound: "MEDIUM", lapsDown: 1, inPit: false },
  { driver: "HAM", angle: 6.0, color: "#e8002d", compound: "INTERMEDIATE", lapsDown: 0, inPit: true },
];

export default function App() {
  return <RaceCircle circle={circle} cars={cars} size={640} />;
}
