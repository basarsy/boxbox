import { useEffect, useMemo, useRef } from "react";
import type { Layout } from "../api";

export interface MapDot { driver: string; x: number; y: number; color: string }
interface Props { layout: Layout; dots: MapDot[]; size: number }

/** Fit the centreline into the square canvas and pre-render the outline once. */
function useTrack(layout: Layout, size: number) {
  return useMemo(() => {
    const xs = layout.centre_x;
    const ys = layout.centre_y;
    if (xs.length === 0) return null;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < xs.length; i++) {
      minX = Math.min(minX, xs[i]); maxX = Math.max(maxX, xs[i]);
      minY = Math.min(minY, ys[i]); maxY = Math.max(maxY, ys[i]);
    }
    const pad = size * 0.08;
    const scale = (size - 2 * pad) / Math.max(maxX - minX, maxY - minY, 1e-9);
    const ox = (size - (maxX - minX) * scale) / 2;
    const oy = (size - (maxY - minY) * scale) / 2;
    // metres, y up -> canvas, y down
    const px = (x: number) => ox + (x - minX) * scale;
    const py = (y: number) => size - (oy + (y - minY) * scale);
    const dpr = window.devicePixelRatio || 1;
    const off = document.createElement("canvas");
    off.width = size * dpr;
    off.height = size * dpr;
    const ctx = off.getContext("2d");
    if (ctx) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.strokeStyle = "#666";
      ctx.lineWidth = 3;
      ctx.lineJoin = "round";
      ctx.beginPath();
      xs.forEach((x, i) => (i ? ctx.lineTo(px(x), py(ys[i])) : ctx.moveTo(px(x), py(ys[i]))));
      ctx.closePath();
      ctx.stroke();
    }
    return { px, py, off };
  }, [layout, size]);
}

export function InsetMap({ layout, dots, size }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const track = useTrack(layout, size);
  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !track) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.drawImage(track.off, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    for (const d of dots) {
      ctx.beginPath();
      ctx.arc(track.px(d.x), track.py(d.y), 4, 0, Math.PI * 2);
      ctx.fillStyle = d.color;
      ctx.fill();
    }
  }, [track, dots, size]);
  return <canvas ref={ref} style={{ width: size, height: size }} />;
}
