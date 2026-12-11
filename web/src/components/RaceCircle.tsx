import { useEffect, useRef } from "react";
import type { CircleInfo } from "../api";
import { TWO_PI, angleToXY, toCanvasAngle } from "../circle/geometry";
import { SECTOR_COLORS, compoundColor } from "../circle/palette";
import { focusOpacity } from "../viewer/derive";
import { pickCar } from "../viewer/pick";

export interface CarDot {
  driver: string;
  angle: number;
  color: string;
  compound: string | null;
  lapsDown: number;
  inPit: boolean;
}

export interface Focus {
  driver: string | null;
  near: Set<string>;
  gaps: Record<string, string>; // label suffix for the focused driver's neighbours, e.g. "+1.4"
}

const NO_FOCUS: Focus = { driver: null, near: new Set(), gaps: {} };

interface Props {
  circle: CircleInfo;
  cars: CarDot[];
  size: number;
  labelled?: Set<string>;
  focus?: Focus;
  onPick?: (driver: string) => void;
}

const RING = 0.82; // ring radius as a fraction of half the canvas
const PIT = 0.72; // pit-lane arc radius fraction

function arc(ctx: CanvasRenderingContext2D, c: number, r: number, a0: number, a1: number) {
  ctx.beginPath();
  ctx.arc(c, c, r, toCanvasAngle(a0), toCanvasAngle(a1), false);
  ctx.stroke();
}

function carPos(car: CarDot, c: number, rRing: number, rPit: number) {
  return angleToXY(car.angle, c, c, car.inPit ? rPit : rRing);
}

function drawCircle(
  ctx: CanvasRenderingContext2D, circle: CircleInfo, cars: CarDot[], size: number,
  labelled: Set<string> | undefined, focus: Focus,
) {
  const c = size / 2;
  const rRing = c * RING;
  const rPit = c * PIT;
  ctx.clearRect(0, 0, size, size);
  ctx.lineCap = "butt";

  // sectors
  ctx.lineWidth = Math.max(4, size * 0.02);
  for (const s of circle.sectors) {
    ctx.strokeStyle = SECTOR_COLORS[s.kind] ?? "#888";
    arc(ctx, c, rRing, s.start_angle, s.end_angle);
  }

  // DRS arcs, just outside the ring
  ctx.strokeStyle = "#00d2be";
  ctx.lineWidth = Math.max(2, size * 0.007);
  for (const d of circle.drs) arc(ctx, c, rRing + size * 0.02, d.start_angle, d.end_angle);

  // pit lane: entry clockwise to exit, crossing angle 0
  const { entry_angle: pe, exit_angle: px } = circle.pit;
  if (pe != null && px != null) {
    const end = px >= pe ? px : px + TWO_PI;
    ctx.strokeStyle = "#888";
    ctx.lineWidth = Math.max(2, size * 0.008);
    ctx.setLineDash([6, 4]);
    arc(ctx, c, rPit, pe, end);
    ctx.setLineDash([]);
  }

  // start/finish line at the top
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 3;
  const a = angleToXY(0, c, c, rRing - size * 0.03);
  const b = angleToXY(0, c, c, rRing + size * 0.03);
  ctx.beginPath();
  ctx.moveTo(a.x, a.y);
  ctx.lineTo(b.x, b.y);
  ctx.stroke();

  // corner ticks and labels
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#999";
  ctx.fillStyle = "#bbb";
  ctx.font = `${Math.max(9, size * 0.022)}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const k of circle.corners) {
    const p0 = angleToXY(k.angle, c, c, rRing + size * 0.015);
    const p1 = angleToXY(k.angle, c, c, rRing + size * 0.04);
    const pt = angleToXY(k.angle, c, c, rRing + size * 0.065);
    ctx.beginPath();
    ctx.moveTo(p0.x, p0.y);
    ctx.lineTo(p1.x, p1.y);
    ctx.stroke();
    ctx.fillText(`T${k.number}${k.letter ?? ""}`, pt.x, pt.y);
  }

  // cars: faded ones first, the focused car last so it sits on top
  const dotR = Math.max(5, size * 0.014);
  const order = [...cars].sort((a, b) => Number(a.driver === focus.driver) - Number(b.driver === focus.driver));
  for (const car of order) {
    const focused = car.driver === focus.driver;
    const r = focused ? dotR * 1.5 : dotR;
    const p = carPos(car, c, rRing, rPit);
    ctx.globalAlpha = focusOpacity(car.driver, focus.driver, focus.near);
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, TWO_PI);
    ctx.fillStyle = car.color;
    ctx.fill();
    ctx.lineWidth = focused ? 3 : 2;
    ctx.strokeStyle = compoundColor(car.compound);
    ctx.stroke();
    const gap = focus.gaps[car.driver];
    if (!focused && gap == null && labelled && !labelled.has(car.driver)) continue;
    ctx.fillStyle = "#fff";
    ctx.font = `${focused ? "bold " : ""}${Math.max(9, size * 0.02)}px system-ui, sans-serif`;
    let label = car.lapsDown >= 1 ? `${car.driver} -${car.lapsDown}L` : car.driver;
    if (gap != null) label += ` ${gap}`;
    const lp = angleToXY(car.angle, c, c, (car.inPit ? rPit : rRing) - size * 0.045 - (focused ? dotR * 0.5 : 0));
    ctx.fillText(label, lp.x, lp.y);
  }
  ctx.globalAlpha = 1;
}

export function RaceCircle({ circle, cars, size, labelled, focus = NO_FOCUS, onPick }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawCircle(ctx, circle, cars, size, labelled, focus);
  }, [circle, cars, size, labelled, focus]);
  const onClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onPick) return;
    const b = e.currentTarget.getBoundingClientRect();
    const c = size / 2;
    const pts = cars.map((car) => ({ driver: car.driver, ...carPos(car, c, c * RING, c * PIT) }));
    const hit = pickCar(pts, e.clientX - b.left, e.clientY - b.top, Math.max(10, size * 0.025));
    if (hit) onPick(hit);
  };
  return <canvas ref={ref} style={{ width: size, height: size, cursor: onPick ? "pointer" : undefined }} onClick={onClick} />;
}
