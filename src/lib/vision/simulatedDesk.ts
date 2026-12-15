import { computeHomography, rectCorners, transformPoint, type Mat3, type Point, type Quad } from "./homography";

export const SIM_W = 960;
export const SIM_H = 540;
export const SIM_SHEET_W = 396;
export const SIM_SHEET_H = 560;

/** Normalized desk-camera coordinates of the simulated tilted notebook sheet. */
export const SIM_QUAD: Quad = [
  { x: 0.28, y: 0.07 },
  { x: 0.7, y: 0.11 },
  { x: 0.77, y: 0.92 },
  { x: 0.22, y: 0.88 },
];

export interface DemoStrokePreset {
  id: string;
  label: string;
  text: string;
  /** Flat-sheet normalized anchor (0..1) */
  x: number;
  y: number;
  hint: string;
}

export const DEMO_PRESETS: DemoStrokePreset[] = [
  {
    id: "deriv-hint",
    label: "d/dx sin(x²) = ?",
    text: "d/dx [sin(x²)] = ?",
    x: 0.14,
    y: 0.26,
    hint: "Triggers Socratic hint + voice",
  },
  {
    id: "wave-sim",
    label: "y = A sin(ωx) ~",
    text: "y = A sin(ωx) ~",
    x: 0.14,
    y: 0.44,
    hint: "Triggers live sine wave simulation",
  },
  {
    id: "spring-sim",
    label: "F = -kx ~",
    text: "F = -kx ~",
    x: 0.14,
    y: 0.62,
    hint: "Triggers live spring oscillator",
  },
  {
    id: "switch-p2",
    label: "Write #P2",
    text: "#P2",
    x: 0.68,
    y: 0.12,
    hint: "Switches physical sheet to #P2",
  },
];

export interface ActiveDemoStroke {
  preset: DemoStrokePreset;
  addedAt: number;
}

/**
 * Renders a realistic perspective-tilted ruled notebook onto a 960x540 desk
 * canvas so judges without a webcam can exercise the exact homography,
 * ink-diff, OCR, AR projection, and lifelong-memory pipeline.
 */
export class SimulatedDesk {
  readonly canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private sheetCanvas: HTMLCanvasElement;
  private sheetCtx: CanvasRenderingContext2D;
  private deskToSheet: Mat3;
  private quadPx: Quad;
  private cachedOut: ImageData;
  private strokes: ActiveDemoStroke[] = [];
  private freehand: Point[][] = [];
  private drawing = false;
  private sheetTag = "#P1";
  private dirty = true;

  constructor() {
    this.canvas = document.createElement("canvas");
    this.canvas.width = SIM_W;
    this.canvas.height = SIM_H;
    this.ctx = this.canvas.getContext("2d", { willReadFrequently: true })!;
    this.cachedOut = this.ctx.createImageData(SIM_W, SIM_H);

    this.sheetCanvas = document.createElement("canvas");
    this.sheetCanvas.width = SIM_SHEET_W;
    this.sheetCanvas.height = SIM_SHEET_H;
    this.sheetCtx = this.sheetCanvas.getContext("2d", { willReadFrequently: true })!;

    this.quadPx = SIM_QUAD.map((p) => ({ x: p.x * SIM_W, y: p.y * SIM_H })) as Quad;
    this.deskToSheet = computeHomography(this.quadPx, rectCorners(SIM_SHEET_W, SIM_SHEET_H))!;
    this.render(performance.now());
  }

  setSheetTag(tag: string) {
    if (this.sheetTag !== tag) {
      this.sheetTag = tag;
      this.dirty = true;
    }
  }

  addStroke(preset: DemoStrokePreset, now: number) {
    // Avoid stacking duplicates at the same spot
    this.strokes = this.strokes.filter((s) => s.preset.id !== preset.id);
    this.strokes.push({ preset, addedAt: now });
    this.dirty = true;
  }

  clearStrokes() {
    this.strokes = [];
    this.freehand = [];
    this.drawing = false;
    this.dirty = true;
  }

  /** Maps normalized stage coords (0..1) into flat sheet coords; returns null if outside sheet. */
  stageToSheet(norm: Point): Point | null {
    const p = transformPoint(this.deskToSheet, { x: norm.x * SIM_W, y: norm.y * SIM_H });
    if (p.x < 4 || p.y < 4 || p.x > SIM_SHEET_W - 4 || p.y > SIM_SHEET_H - 4) return null;
    return p;
  }

  beginFreehand(norm: Point): boolean {
    const p = this.stageToSheet(norm);
    if (!p) return false;
    this.drawing = true;
    this.freehand.push([p]);
    this.dirty = true;
    return true;
  }

  extendFreehand(norm: Point) {
    if (!this.drawing || !this.freehand.length) return;
    const p = this.stageToSheet(norm);
    if (!p) return;
    const cur = this.freehand[this.freehand.length - 1];
    const last = cur[cur.length - 1];
    if (Math.hypot(p.x - last.x, p.y - last.y) < 1.5) return;
    cur.push(p);
    this.dirty = true;
  }

  endFreehand() {
    this.drawing = false;
  }

  /** Re-renders only when dirty or while a stroke is mid-write animation. */
  render(now: number): HTMLCanvasElement {
    const animating = this.strokes.some((s) => now - s.addedAt < 650);
    if (!this.dirty && !animating) return this.canvas;
    this.dirty = animating;

    this.drawFlatSheet(now);
    this.projectOntoDesk();
    return this.canvas;
  }

  private drawFlatSheet(now: number) {
    const ctx = this.sheetCtx;
    const w = SIM_SHEET_W;
    const h = SIM_SHEET_H;

    // Subtle warm paper gradient simulating desk lamp falloff
    const grad = ctx.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, "#faf9f5");
    grad.addColorStop(1, "#eceae2");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // College-ruled lines
    ctx.strokeStyle = "rgba(95, 130, 175, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let y = 56; y < h - 18; y += 26) {
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(w, y + 0.5);
    }
    ctx.stroke();

    // Margin rule
    ctx.strokeStyle = "rgba(190, 90, 90, 0.26)";
    ctx.beginPath();
    ctx.moveTo(46.5, 0);
    ctx.lineTo(46.5, h);
    ctx.stroke();

    // Binder holes
    ctx.fillStyle = "#262626";
    for (const cy of [88, h / 2, h - 88]) {
      ctx.beginPath();
      ctx.arc(20, cy, 6.5, 0, Math.PI * 2);
      ctx.fill();
    }

    // Subtle printed header tag
    ctx.fillStyle = "rgba(40, 44, 52, 0.45)";
    ctx.font = "600 13px ui-monospace, monospace";
    ctx.fillText(`FOLIO · ${this.sheetTag}`, 56, 36);

    // Handwritten ink strokes with progressive left-to-right clip reveal
    ctx.save();
    ctx.fillStyle = "#161920";
    ctx.font = "italic 600 22px Georgia, 'Times New Roman', serif";
    ctx.textBaseline = "alphabetic";
    for (const s of this.strokes) {
      const progress = Math.min(1, Math.max(0.08, (now - s.addedAt) / 550));
      const x = s.preset.x * w;
      const y = s.preset.y * h;
      const textW = ctx.measureText(s.preset.text).width + 12;

      ctx.save();
      ctx.beginPath();
      ctx.rect(x - 6, y - 30, textW * progress, 44);
      ctx.clip();
      // Slight tilt for authentic handwritten look
      ctx.translate(x, y);
      ctx.rotate(-0.018);
      ctx.fillText(s.preset.text, 0, 0);
      ctx.restore();
    }

    // User freehand ink strokes drawn directly onto the tilted sheet
    if (this.freehand.length > 0) {
      ctx.strokeStyle = "#161920";
      ctx.lineWidth = 2.6;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      for (const path of this.freehand) {
        if (path.length === 1) {
          ctx.beginPath();
          ctx.arc(path[0].x, path[0].y, 1.4, 0, Math.PI * 2);
          ctx.fillStyle = "#161920";
          ctx.fill();
          continue;
        }
        ctx.beginPath();
        ctx.moveTo(path[0].x, path[0].y);
        for (let i = 1; i < path.length; i++) ctx.lineTo(path[i].x, path[i].y);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  private projectOntoDesk() {
    const ctx = this.ctx;
    // Matte dark desk background
    const desk = ctx.createRadialGradient(SIM_W * 0.45, SIM_H * 0.35, 60, SIM_W * 0.5, SIM_H * 0.5, SIM_W * 0.7);
    desk.addColorStop(0, "#232325");
    desk.addColorStop(1, "#111113");
    ctx.fillStyle = desk;
    ctx.fillRect(0, 0, SIM_W, SIM_H);

    // Drop shadow beneath the physical sheet
    ctx.save();
    ctx.beginPath();
    this.quadPx.forEach((p, i) => (i ? ctx.lineTo(p.x + 8, p.y + 12) : ctx.moveTo(p.x + 8, p.y + 12)));
    ctx.closePath();
    ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
    ctx.filter = "blur(10px)";
    ctx.fill();
    ctx.restore();

    const bg = ctx.getImageData(0, 0, SIM_W, SIM_H);
    const sheet = this.sheetCtx.getImageData(0, 0, SIM_SHEET_W, SIM_SHEET_H);
    const sd = sheet.data;
    const od = this.cachedOut.data;
    od.set(bg.data);

    // Compute tight screen bounding box of the tilted sheet so we only project sheet pixels.
    let minX = SIM_W, minY = SIM_H, maxX = 0, maxY = 0;
    for (const p of this.quadPx) {
      if (p.x < minX) minX = Math.floor(p.x);
      if (p.y < minY) minY = Math.floor(p.y);
      if (p.x > maxX) maxX = Math.ceil(p.x);
      if (p.y > maxY) maxY = Math.ceil(p.y);
    }
    minX = Math.max(0, minX);
    minY = Math.max(0, minY);
    maxX = Math.min(SIM_W - 1, maxX);
    maxY = Math.min(SIM_H - 1, maxY);

    const [h0, h1, h2, h3, h4, h5, h6, h7, h8] = this.deskToSheet;
    for (let y = minY; y <= maxY; y++) {
      const fy = y + 0.5;
      let X = h0 * (minX + 0.5) + h1 * fy + h2;
      let Y = h3 * (minX + 0.5) + h4 * fy + h5;
      let W = h6 * (minX + 0.5) + h7 * fy + h8;
      for (let x = minX; x <= maxX; x++, X += h0, Y += h3, W += h6) {
        const sx = X / W;
        const sy = Y / W;
        if (sx < 0 || sy < 0 || sx >= SIM_SHEET_W - 1 || sy >= SIM_SHEET_H - 1) continue;
        const x0 = sx | 0;
        const y0 = sy | 0;
        const tx = sx - x0;
        const ty = sy - y0;
        const i00 = (y0 * SIM_SHEET_W + x0) * 4;
        const i10 = i00 + 4;
        const i01 = i00 + SIM_SHEET_W * 4;
        const i11 = i01 + 4;
        const w00 = (1 - tx) * (1 - ty);
        const w10 = tx * (1 - ty);
        const w01 = (1 - tx) * ty;
        const w11 = tx * ty;
        const o = (y * SIM_W + x) * 4;
        od[o] = sd[i00] * w00 + sd[i10] * w10 + sd[i01] * w01 + sd[i11] * w11;
        od[o + 1] = sd[i00 + 1] * w00 + sd[i10 + 1] * w10 + sd[i01 + 1] * w01 + sd[i11 + 1] * w11;
        od[o + 2] = sd[i00 + 2] * w00 + sd[i10 + 2] * w10 + sd[i01 + 2] * w01 + sd[i11 + 2] * w11;
        od[o + 3] = 255;
      }
    }

    ctx.putImageData(this.cachedOut, 0, 0);
  }
}

export function simQuadCenter(): Point {
  const H = computeHomography(rectCorners(SIM_SHEET_W, SIM_SHEET_H), SIM_QUAD)!;
  return transformPoint(H, { x: SIM_SHEET_W / 2, y: SIM_SHEET_H / 2 });
}
