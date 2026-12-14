"use client";

import { useEffect, useRef } from "react";
import type { PedagogicalAction, SimKind } from "@/lib/ai/adaptionClient";
import type { OcrResult } from "@/lib/ai/visionClient";
import { affineAt, transformPoint, type Mat3, type Point } from "@/lib/vision/homography";
import type { Box } from "@/lib/vision/inkDiff";

export interface PaperAnnotation {
  id: number;
  box: Box;
  ocr: OcrResult;
  action: PedagogicalAction;
  createdAt: number;
  restored?: boolean;
}

interface ArOverlayLayerProps {
  flatToOvRef: React.RefObject<Mat3 | null>;
  flatSize: { w: number; h: number };
  overlaySize: { w: number; h: number };
  annotations: PaperAnnotation[];
  analyzingBox: Box | null;
}

interface CardRect {
  x: number;
  y: number;
  w: number;
  h: number;
  anchorFrom: Point;
  anchorTo: Point;
}

function projectPoly(ctx: CanvasRenderingContext2D, H: Mat3, pts: Point[]) {
  ctx.beginPath();
  pts.forEach((p, i) => {
    const q = transformPoint(H, p);
    if (i === 0) ctx.moveTo(q.x, q.y);
    else ctx.lineTo(q.x, q.y);
  });
  ctx.closePath();
}

function rectCornersFlat(x: number, y: number, w: number, h: number): Point[] {
  return [
    { x, y },
    { x: x + w, y },
    { x: x + w, y: y + h },
    { x, y: y + h },
  ];
}

function lineFlat(ctx: CanvasRenderingContext2D, H: Mat3, a: Point, b: Point) {
  const pa = transformPoint(H, a);
  const pb = transformPoint(H, b);
  ctx.beginPath();
  ctx.moveTo(pa.x, pa.y);
  ctx.lineTo(pb.x, pb.y);
  ctx.stroke();
}

function wrapLines(text: string, maxChars: number, maxLines: number): string[] {
  const words = text.trim().split(/\s+/);
  const lines: string[] = [];
  let cur = "";
  for (const word of words) {
    const next = cur ? `${cur} ${word}` : word;
    if (next.length > maxChars && cur) {
      lines.push(cur);
      cur = word;
      if (lines.length === maxLines - 1) break;
    } else {
      cur = next;
    }
  }
  if (cur && lines.length < maxLines) lines.push(cur);
  if (lines.length === maxLines && words.join(" ").length > lines.join(" ").length) {
    lines[maxLines - 1] = lines[maxLines - 1].replace(/\s*\S*$/, "…");
  }
  return lines;
}

/** Places a margin card beside the ink box without overlapping it or leaving the sheet. */
function placeMarginCard(box: Box, fw: number, fh: number, isSim: boolean, occupied: CardRect[]): CardRect {
  const pad = 10;
  const w = Math.min(fw * (isSim ? 0.38 : 0.36), fw - pad * 2);
  const h = isSim ? Math.min(fh * 0.24, 138) : Math.min(fh * 0.16, 94);

  const placeRight = box.x + box.w + pad + w <= fw - pad || box.x < fw * 0.45;
  const x = placeRight ? Math.min(fw - w - pad, Math.max(pad, box.x + box.w + 14)) : Math.max(pad, box.x - w - 14);
  let y = Math.min(fh - h - pad, Math.max(pad, box.y - 6));

  // Push downward if an earlier card already sits in the same vertical slot.
  for (let tries = 0; tries < 5; tries++) {
    const clash = occupied.find(
      (o) => x < o.x + o.w + 6 && x + w + 6 > o.x && y < o.y + o.h + 6 && y + h + 6 > o.y,
    );
    if (!clash) break;
    y = clash.y + clash.h + 8;
    if (y + h > fh - pad) {
      y = Math.max(pad, clash.y - h - 8);
      break;
    }
  }

  const anchorFrom = placeRight
    ? { x: box.x + box.w + 3, y: box.y + box.h * 0.5 }
    : { x: box.x - 3, y: box.y + box.h * 0.5 };
  const anchorTo = placeRight ? { x, y: y + h * 0.35 } : { x: x + w, y: y + h * 0.35 };

  return { x, y, w, h, anchorFrom, anchorTo };
}

function drawSimulation(
  ctx: CanvasRenderingContext2D,
  H: Mat3,
  kind: SimKind,
  params: Record<string, number>,
  x: number,
  y: number,
  w: number,
  h: number,
  tSec: number,
  dpr: number,
) {
  const midY = y + h * 0.52;
  const midX = x + w * 0.5;

  // Baseline axes
  ctx.lineWidth = 0.75 * dpr;
  ctx.strokeStyle = "rgba(0,0,0,0.22)";
  lineFlat(ctx, H, { x, y: midY }, { x: x + w, y: midY });
  lineFlat(ctx, H, { x: midX, y }, { x: midX, y: y + h });

  ctx.lineWidth = 1.5 * dpr;
  ctx.strokeStyle = "#0a0a0a";

  if (kind === "sine_wave") {
    const amp = Math.min(0.42, Math.max(0.15, (params.amplitude ?? 0.75) * 0.48)) * h;
    const freq = Math.min(4, Math.max(0.8, params.frequency ?? 2));
    const steps = 40;
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const px = x + u * w;
      const py = midY - Math.sin(u * Math.PI * 2 * freq - tSec * 2.4) * amp;
      const q = transformPoint(H, { x: px, y: py });
      if (i === 0) ctx.moveTo(q.x, q.y);
      else ctx.lineTo(q.x, q.y);
    }
    ctx.stroke();

    const dotU = (tSec * 0.25) % 1;
    const dot = transformPoint(H, {
      x: x + dotU * w,
      y: midY - Math.sin(dotU * Math.PI * 2 * freq - tSec * 2.4) * amp,
    });
    ctx.beginPath();
    ctx.arc(dot.x, dot.y, 2.8 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = "#0a0a0a";
    ctx.fill();
    return;
  }

  if (kind === "parabola") {
    const steps = 36;
    const evalY = (u: number) => y + h * 0.86 - u * u * h * 0.72;
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const u = (i / steps) * 2 - 1;
      const q = transformPoint(H, { x: midX + u * w * 0.45, y: evalY(u) });
      if (i === 0) ctx.moveTo(q.x, q.y);
      else ctx.lineTo(q.x, q.y);
    }
    ctx.stroke();

    // Sweeping tangent line illustrating derivative slope 2u
    const u0 = Math.sin(tSec * 1.1) * 0.72;
    const slope = 2 * u0;
    const du = 0.36;
    const p1 = { x: midX + (u0 - du) * w * 0.45, y: evalY(u0) + slope * du * h * 0.72 };
    const p2 = { x: midX + (u0 + du) * w * 0.45, y: evalY(u0) - slope * du * h * 0.72 };
    ctx.lineWidth = 1.1 * dpr;
    ctx.setLineDash([3 * dpr, 2.5 * dpr]);
    lineFlat(ctx, H, p1, p2);
    ctx.setLineDash([]);

    const pt = transformPoint(H, { x: midX + u0 * w * 0.45, y: evalY(u0) });
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 3 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = "#0a0a0a";
    ctx.fill();
    return;
  }

  if (kind === "spring") {
    const k = Math.max(0.8, Math.min(4, params.stiffness ?? 2.2));
    const disp = Math.sin(tSec * k * 1.5) * w * 0.24;
    const anchorX = x + 4;
    const massX = midX + disp;
    const coils = 9;
    ctx.beginPath();
    for (let i = 0; i <= coils; i++) {
      const u = i / coils;
      const px = anchorX + u * (massX - anchorX - 10);
      const py = i === 0 || i === coils ? midY : midY + (i % 2 === 0 ? -1 : 1) * h * 0.16;
      const q = transformPoint(H, { x: px, y: py });
      if (i === 0) ctx.moveTo(q.x, q.y);
      else ctx.lineTo(q.x, q.y);
    }
    ctx.stroke();

    projectPoly(ctx, H, rectCornersFlat(massX - 10, midY - 10, 20, 20));
    ctx.fillStyle = "#0a0a0a";
    ctx.fill();
    return;
  }

  if (kind === "orbit") {
    const rx = w * 0.4;
    const ry = h * 0.36;
    const steps = 40;
    ctx.setLineDash([2.5 * dpr, 2.5 * dpr]);
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * Math.PI * 2;
      const q = transformPoint(H, { x: midX + Math.cos(a) * rx, y: midY + Math.sin(a) * ry });
      if (i === 0) ctx.moveTo(q.x, q.y);
      else ctx.lineTo(q.x, q.y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    const focus = transformPoint(H, { x: midX - rx * 0.25, y: midY });
    ctx.beginPath();
    ctx.arc(focus.x, focus.y, 4 * dpr, 0, Math.PI * 2);
    ctx.fillStyle = "#0a0a0a";
    ctx.fill();

    const ang = tSec * (params.speed ?? 1.3);
    const satFlat = { x: midX + Math.cos(ang) * rx, y: midY + Math.sin(ang) * ry };
    const sat = transformPoint(H, satFlat);
    ctx.beginPath();
    ctx.arc(sat.x, sat.y, 2.8 * dpr, 0, Math.PI * 2);
    ctx.fill();
    ctx.lineWidth = 0.9 * dpr;
    lineFlat(ctx, H, { x: midX - rx * 0.25, y: midY }, satFlat);
    return;
  }

  // vector_field
  const cols = 5;
  const rows = 3;
  ctx.lineWidth = 1.1 * dpr;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const cx = x + ((c + 0.5) / cols) * w;
      const cy = y + ((r + 0.5) / rows) * h;
      const dx = (cx - midX) / w;
      const dy = (cy - midY) / h;
      const ang = Math.atan2(dx, -dy) + Math.sin(tSec * 1.4) * 0.35;
      const len = Math.min(w / cols, h / rows) * 0.34;
      lineFlat(ctx, H, { x: cx - Math.cos(ang) * len, y: cy - Math.sin(ang) * len }, { x: cx + Math.cos(ang) * len, y: cy + Math.sin(ang) * len });
    }
  }
}

function drawCard(
  ctx: CanvasRenderingContext2D,
  H: Mat3,
  ann: PaperAnnotation,
  card: CardRect,
  tSec: number,
  dpr: number,
) {
  const { action } = ann;
  const isNote = action.intent === "memory_note";
  const isSim = action.intent === "live_simulation" && !!action.simulation;

  // Leader line from ink box to margin card
  ctx.save();
  ctx.setLineDash([3 * dpr, 3 * dpr]);
  ctx.lineWidth = 1 * dpr;
  ctx.strokeStyle = "rgba(0,0,0,0.55)";
  lineFlat(ctx, H, card.anchorFrom, card.anchorTo);
  ctx.setLineDash([]);

  // Card surface (past restored notes use a subtler dashed frame; fresh ink uses solid high-contrast)
  projectPoly(ctx, H, rectCornersFlat(card.x, card.y, card.w, card.h));
  ctx.fillStyle = isNote
    ? ann.restored
      ? "rgba(10,10,10,0.78)"
      : "rgba(10,10,10,0.94)"
    : ann.restored
      ? "rgba(255,255,255,0.82)"
      : "rgba(255,255,255,0.96)";
  ctx.fill();
  ctx.lineWidth = (ann.restored ? 0.9 : 1.3) * dpr;
  if (ann.restored) ctx.setLineDash([4 * dpr, 3 * dpr]);
  ctx.strokeStyle = isNote ? "rgba(255,255,255,0.85)" : "#0a0a0a";
  ctx.stroke();
  ctx.setLineDash([]);

  const fg = isNote ? "#ffffff" : "#0a0a0a";
  const muted = isNote ? "rgba(255,255,255,0.68)" : "rgba(10,10,10,0.65)";
  const baseTag = action.intent === "socratic_hint" ? "HINT" : isSim ? "SIM" : "NOTE";
  const tag = ann.restored ? `PAST·${baseTag}` : `NEW·${baseTag}`;

  // Header text anchored in flat coordinates via local Jacobian affine
  const padX = 8;
  const headerY = card.y + 14;
  ctx.setTransform(...affineAt(H, card.x + padX, headerY));
  ctx.fillStyle = fg;
  ctx.font = "700 8px ui-monospace, monospace";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(`[${tag}] ${action.title}`, card.x + padX, headerY);
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  // Header divider
  ctx.lineWidth = 0.7 * dpr;
  ctx.strokeStyle = isNote ? "rgba(255,255,255,0.22)" : "rgba(0,0,0,0.16)";
  lineFlat(ctx, H, { x: card.x + padX, y: card.y + 19 }, { x: card.x + card.w - padX, y: card.y + 19 });

  if (isSim && action.simulation) {
    drawSimulation(
      ctx,
      H,
      action.simulation.kind,
      action.simulation.params,
      card.x + padX,
      card.y + 24,
      card.w - padX * 2,
      card.h - 42,
      tSec,
      dpr,
    );
    const capY = card.y + card.h - 6;
    ctx.setTransform(...affineAt(H, card.x + padX, capY));
    ctx.fillStyle = muted;
    ctx.font = "500 7.5px ui-monospace, monospace";
    ctx.fillText(action.simulation.caption.slice(0, 32), card.x + padX, capY);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  } else {
    const maxChars = Math.max(18, Math.floor((card.w - padX * 2) / 5.2));
    const lines = wrapLines(action.body, maxChars, 4);
    lines.forEach((line, idx) => {
      const ly = card.y + 32 + idx * 12;
      ctx.setTransform(...affineAt(H, card.x + padX, ly));
      ctx.fillStyle = muted;
      ctx.font = "500 8.5px ui-sans-serif, system-ui, sans-serif";
      ctx.fillText(line, card.x + padX, ly);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    });
  }

  ctx.restore();
}

export default function ArOverlayLayer({
  flatToOvRef,
  flatSize,
  overlaySize,
  annotations,
  analyzingBox,
}: ArOverlayLayerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const annsRef = useRef(annotations);
  const analyzingRef = useRef(analyzingBox);
  const flatRef = useRef(flatSize);

  annsRef.current = annotations;
  analyzingRef.current = analyzingBox;
  flatRef.current = flatSize;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = overlaySize.w;
    canvas.height = overlaySize.h;
  }, [overlaySize.w, overlaySize.h]);

  useEffect(() => {
    let raf = 0;
    const render = (now: number) => {
      raf = requestAnimationFrame(render);
      const canvas = canvasRef.current;
      if (!canvas || !canvas.width || !canvas.height) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const H = flatToOvRef.current;
      if (!H) return;

      const dpr = window.devicePixelRatio || 1;
      const tSec = now / 1000;
      const { w: fw, h: fh } = flatRef.current;

      const busy = analyzingRef.current;
      if (busy) {
        const pulse = 0.55 + 0.45 * Math.sin(tSec * 6);
        projectPoly(ctx, H, rectCornersFlat(busy.x - 4, busy.y - 4, busy.w + 8, busy.h + 8));
        ctx.strokeStyle = `rgba(255,255,255,${pulse.toFixed(2)})`;
        ctx.lineWidth = 1.6 * dpr;
        ctx.setLineDash([4 * dpr, 3 * dpr]);
        ctx.stroke();
        ctx.setLineDash([]);

        const lx = busy.x;
        const ly = Math.max(14, busy.y - 7);
        ctx.setTransform(...affineAt(H, lx, ly));
        ctx.font = "600 8.5px ui-monospace, monospace";
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "rgba(0,0,0,0.7)";
        ctx.lineWidth = 2.5;
        ctx.strokeText("analyzing…", lx, ly);
        ctx.fillText("analyzing…", lx, ly);
        ctx.setTransform(1, 0, 0, 1, 0, 0);
      }

      const occupied: CardRect[] = [];
      for (const ann of annsRef.current) {
        const isSim = ann.action.intent === "live_simulation" && !!ann.action.simulation;
        const card = placeMarginCard(ann.box, fw, fh, isSim, occupied);
        occupied.push(card);
        drawCard(ctx, H, ann, card, tSec, dpr);
      }
    };

    raf = requestAnimationFrame(render);
    return () => cancelAnimationFrame(raf);
  }, [flatToOvRef]);

  return <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />;
}
