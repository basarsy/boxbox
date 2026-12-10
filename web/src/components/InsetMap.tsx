import { useEffect, useRef } from "react";
import type { Layout } from "../api";

export interface MapDot { driver: string; x: number; y: number; color: string }
interface Props { layout: Layout; dots: MapDot[]; size: number }

export function InsetMap({ layout, dots, size }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    const xs = layout.centre_x;
    const ys = layout.centre_y;
    if (xs.length === 0) return;
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const pad = size * 0.08;
    const scale = (size - 2 * pad) / Math.max(maxX - minX, maxY - minY, 1e-9);
    const ox = (size - (maxX - minX) * scale) / 2;
    const oy = (size - (maxY - minY) * scale) / 2;
    // metres, y up -> canvas, y down
    const px = (x: number) => ox + (x - minX) * scale;
    const py = (y: number) => size - (oy + (y - minY) * scale);
    ctx.strokeStyle = "#666";
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.beginPath();
    xs.forEach((x, i) => (i ? ctx.lineTo(px(x), py(ys[i])) : ctx.moveTo(px(x), py(ys[i]))));
    ctx.closePath();
    ctx.stroke();
    for (const d of dots) {
      ctx.beginPath();
      ctx.arc(px(d.x), py(d.y), 4, 0, Math.PI * 2);
      ctx.fillStyle = d.color;
      ctx.fill();
    }
  }, [layout, dots, size]);
  return <canvas ref={ref} style={{ width: size, height: size }} />;
}
