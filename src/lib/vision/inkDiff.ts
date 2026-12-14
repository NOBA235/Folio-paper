import type { Pixels } from "./homography";

export type Box = { x: number; y: number; w: number; h: number; pixels: number };

export interface InkDiff {
  boxes: Box[];
  bbox: Box | null;
  /** fraction of the sheet flagged as new ink (pre-clustering) */
  changed: number;
  /** fraction that got darker at all, ink or not — hands, sleeves, phones */
  darkened: number;
}

export interface InkDiffOptions {
  /** min drop in normalized brightness to count as ink */
  threshold?: number;
  /** pixel must end up at least this dark relative to local paper white */
  maxInk?: number;
  /** min gap to the brightest pixel within 3px (rejects smooth shadows) */
  contrast?: number;
  /** background estimation block, px */
  block?: number;
  /** clustering cell, px */
  cell?: number;
  minCellPixels?: number;
  /** empty cells bridged when merging strokes into one cluster */
  gap?: number;
  minClusterPixels?: number;
}

const DEFAULTS: Required<InkDiffOptions> = {
  threshold: 0.16,
  maxInk: 0.74,
  contrast: 0.14,
  block: 24,
  cell: 6,
  minCellPixels: 3,
  gap: 2,
  minClusterPixels: 14,
};

/**
 * Luma divided by an estimate of local paper white. Paper white is the
 * per-block max, dilated over neighbouring blocks (so a dense patch of ink
 * doesn't become its own "white"), then bilinearly interpolated. Cancels
 * auto-exposure swings and soft shadows; ink stays ~0.2–0.6, paper ~1.
 */
export function normalizeLighting(px: Pixels, block = DEFAULTS.block, out?: Float32Array): Float32Array {
  const { data, width: w, height: h } = px;
  const n = w * h;
  const res = out && out.length === n ? out : new Float32Array(n);

  const bw = Math.ceil(w / block);
  const bh = Math.ceil(h / block);
  const peak = new Float32Array(bw * bh);
  for (let y = 0; y < h; y++) {
    const by = ((y / block) | 0) * bw;
    for (let x = 0, i = y * w * 4; x < w; x++, i += 4) {
      const l = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      res[y * w + x] = l;
      const b = by + ((x / block) | 0);
      if (l > peak[b]) peak[b] = l;
    }
  }

  const bg = new Float32Array(bw * bh);
  for (let by = 0; by < bh; by++)
    for (let bx = 0; bx < bw; bx++) {
      let m = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = by + dy;
        if (yy < 0 || yy >= bh) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = bx + dx;
          if (xx >= 0 && xx < bw && peak[yy * bw + xx] > m) m = peak[yy * bw + xx];
        }
      }
      bg[by * bw + bx] = Math.max(m, 24); // floor so off-paper black doesn't explode
    }

  for (let y = 0; y < h; y++) {
    // block centers at (b + 0.5) * block
    const gy = Math.min(Math.max((y + 0.5) / block - 0.5, 0), bh - 1);
    const y0 = Math.min(gy | 0, Math.max(bh - 2, 0));
    const ty = bh > 1 ? gy - y0 : 0;
    const y1 = Math.min(y0 + 1, bh - 1);
    for (let x = 0; x < w; x++) {
      const gx = Math.min(Math.max((x + 0.5) / block - 0.5, 0), bw - 1);
      const x0 = Math.min(gx | 0, Math.max(bw - 2, 0));
      const tx = bw > 1 ? gx - x0 : 0;
      const x1 = Math.min(x0 + 1, bw - 1);
      const top = bg[y0 * bw + x0] * (1 - tx) + bg[y0 * bw + x1] * tx;
      const bot = bg[y1 * bw + x0] * (1 - tx) + bg[y1 * bw + x1] * tx;
      const i = y * w + x;
      res[i] = Math.min(res[i] / (top * (1 - ty) + bot * ty), 1.25);
    }
  }
  return res;
}

/** Separable square min (erode) or max (dilate) filter of radius r. */
export function morph(
  src: Float32Array,
  w: number,
  h: number,
  r: number,
  op: "min" | "max",
  out?: Float32Array,
): Float32Array {
  const n = w * h;
  const tmp = new Float32Array(n);
  const res = out && out.length === n ? out : new Float32Array(n);
  const isMin = op === "min";
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let m = src[row + x];
      for (let k = Math.max(0, x - r), e = Math.min(w - 1, x + r); k <= e; k++) {
        const v = src[row + k];
        if (isMin ? v < m : v > m) m = v;
      }
      tmp[row + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - r);
    const y1 = Math.min(h - 1, y + r);
    for (let x = 0; x < w; x++) {
      let m = tmp[y * w + x];
      for (let k = y0; k <= y1; k++) {
        const v = tmp[k * w + x];
        if (isMin ? v < m : v > m) m = v;
      }
      res[y * w + x] = m;
    }
  }
  return res;
}

/**
 * Diffing against the *darkest* baseline neighbour means a 1px shift of
 * existing ink (camera/paper jitter) never reads as new ink — only pixels
 * darker than anything nearby used to be.
 */
export const erode3 = (src: Float32Array, w: number, h: number, out?: Float32Array) =>
  morph(src, w, h, 1, "min", out);

/** baseMin = erode3(normalized baseline), curr = normalized current frame. */
export function diffNormalized(
  baseMin: Float32Array,
  curr: Float32Array,
  w: number,
  h: number,
  options: InkDiffOptions = {},
): InkDiff {
  const o = { ...DEFAULTS, ...options };
  const n = w * h;
  const mask = new Uint8Array(n);
  const cw = Math.ceil(w / o.cell);
  const ch = Math.ceil(h / o.cell);
  const counts = new Uint16Array(cw * ch);
  // Strokes are thin, shadows are smooth: ink must also sit well below the
  // brightest pixel within 3px. Interiors of big filled blobs fail this but
  // their edges pass, which is all the bbox needs.
  const peak = morph(curr, w, h, 3, "max");
  let flagged = 0;
  let darker = 0;

  for (let y = 0; y < h; y++) {
    const cy = ((y / o.cell) | 0) * cw;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const c = curr[i];
      if (baseMin[i] - c <= o.threshold) continue;
      darker++;
      if (c < o.maxInk && peak[i] - c > o.contrast) {
        mask[i] = 1;
        flagged++;
        counts[cy + ((x / o.cell) | 0)]++;
      }
    }
  }

  const boxes = clusterCells(mask, counts, w, h, cw, ch, o);
  return { boxes, bbox: union(boxes), changed: flagged / n, darkened: darker / n };
}

export function diffInk(base: Pixels, curr: Pixels, options: InkDiffOptions = {}): InkDiff {
  if (base.width !== curr.width || base.height !== curr.height) throw new Error("diffInk: size mismatch");
  const block = options.block ?? DEFAULTS.block;
  const { width: w, height: h } = base;
  const baseMin = erode3(normalizeLighting(base, block), w, h);
  return diffNormalized(baseMin, normalizeLighting(curr, block), w, h, options);
}

function clusterCells(
  mask: Uint8Array,
  counts: Uint16Array,
  w: number,
  h: number,
  cw: number,
  ch: number,
  o: Required<InkDiffOptions>,
): Box[] {
  const seen = new Uint8Array(cw * ch);
  const stack: number[] = [];
  const boxes: Box[] = [];

  for (let start = 0; start < counts.length; start++) {
    if (seen[start] || counts[start] < o.minCellPixels) continue;
    let minCx = cw, minCy = ch, maxCx = -1, maxCy = -1;
    seen[start] = 1;
    stack.push(start);
    while (stack.length) {
      const c = stack.pop()!;
      const cx = c % cw;
      const cy = (c / cw) | 0;
      if (cx < minCx) minCx = cx;
      if (cx > maxCx) maxCx = cx;
      if (cy < minCy) minCy = cy;
      if (cy > maxCy) maxCy = cy;
      for (let dy = -o.gap; dy <= o.gap; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= ch) continue;
        for (let dx = -o.gap; dx <= o.gap; dx++) {
          const nx = cx + dx;
          if (nx < 0 || nx >= cw) continue;
          const nc = ny * cw + nx;
          if (!seen[nc] && counts[nc] >= o.minCellPixels) {
            seen[nc] = 1;
            stack.push(nc);
          }
        }
      }
    }

    // tighten from cell bounds to actual ink pixels
    const x0 = minCx * o.cell, x1 = Math.min((maxCx + 1) * o.cell, w);
    const y0 = minCy * o.cell, y1 = Math.min((maxCy + 1) * o.cell, h);
    let bx0 = x1, by0 = y1, bx1 = -1, by1 = -1, pixels = 0;
    for (let y = y0; y < y1; y++)
      for (let x = x0, i = y * w + x0; x < x1; x++, i++) {
        if (!mask[i]) continue;
        pixels++;
        if (x < bx0) bx0 = x;
        if (x > bx1) bx1 = x;
        if (y < by0) by0 = y;
        if (y > by1) by1 = y;
      }
    if (pixels >= o.minClusterPixels) boxes.push({ x: bx0, y: by0, w: bx1 - bx0 + 1, h: by1 - by0 + 1, pixels });
  }
  return boxes.sort((a, b) => b.pixels - a.pixels);
}

function union(boxes: Box[]): Box | null {
  if (!boxes.length) return null;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, pixels = 0;
  for (const b of boxes) {
    x0 = Math.min(x0, b.x);
    y0 = Math.min(y0, b.y);
    x1 = Math.max(x1, b.x + b.w);
    y1 = Math.max(y1, b.y + b.h);
    pixels += b.pixels;
  }
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0, pixels };
}

export type InkStatus = "calibrating" | "idle" | "moving" | "occluded" | "pending";

export interface InkFrame {
  status: InkStatus;
  diff: InkDiff | null;
  /** set exactly once per settled batch of ink; baseline is advanced past it */
  settled: InkDiff | null;
  stableMs: number;
}

export interface StabilizerOptions extends InkDiffOptions {
  settleMs?: number;
  /** per-pixel normalized delta counted as frame-to-frame motion */
  motionDelta?: number;
  /** fraction of moving pixels that resets the settle timer */
  motionFrac?: number;
  /** above this darkened-fraction we assume a hand/arm is over the sheet */
  occludedAbove?: number;
}

/**
 * Holds a committed baseline of the flat sheet and reports new ink only once
 * the scene has stopped changing for settleMs. Lighting drift is absorbed by
 * re-committing the baseline whenever the sheet is quiet and ink-free.
 */
export class InkStabilizer {
  private o: Required<StabilizerOptions>;
  private w = 0;
  private h = 0;
  private base: Float32Array | null = null;
  private baseMin = new Float32Array(0);
  private prev = new Float32Array(0);
  private curr = new Float32Array(0);
  private stableSince = 0;
  private lastInk = 0;

  constructor(options: StabilizerOptions = {}) {
    this.o = {
      ...DEFAULTS,
      settleMs: 1500,
      motionDelta: 0.12,
      motionFrac: 0.0015,
      occludedAbove: 0.12,
      ...options,
    };
  }

  reset() {
    this.base = null;
  }

  push(frame: Pixels, now: number): InkFrame {
    const { width: w, height: h } = frame;
    if (w !== this.w || h !== this.h) {
      this.w = w;
      this.h = h;
      this.base = null;
      this.prev = new Float32Array(w * h);
      this.curr = new Float32Array(w * h);
      this.baseMin = new Float32Array(w * h);
    }

    normalizeLighting(frame, this.o.block, this.curr);

    if (!this.base) {
      this.commit(now);
      this.prev.set(this.curr);
      return { status: "calibrating", diff: null, settled: null, stableMs: 0 };
    }

    let moving = 0;
    const n = w * h;
    for (let i = 0; i < n; i++) if (Math.abs(this.curr[i] - this.prev[i]) > this.o.motionDelta) moving++;
    [this.prev, this.curr] = [this.curr, this.prev];
    const cur = this.prev;

    const diff = diffNormalized(this.baseMin, cur, w, h, this.o);
    const inkPx = diff.bbox?.pixels ?? 0;
    const inkGrew = Math.abs(inkPx - this.lastInk) > Math.max(8, this.lastInk * 0.1);
    this.lastInk = inkPx;

    const moved = moving / n > this.o.motionFrac || inkGrew;
    if (moved) this.stableSince = now;

    if (diff.darkened > this.o.occludedAbove) {
      this.stableSince = now;
      return { status: "occluded", diff, settled: null, stableMs: 0 };
    }

    const stableMs = now - this.stableSince;
    if (moved) return { status: "moving", diff, settled: null, stableMs };

    if (stableMs >= this.o.settleMs) {
      this.commit(now, cur);
      this.lastInk = 0;
      return { status: "idle", diff: null, settled: diff.bbox ? diff : null, stableMs };
    }
    return { status: diff.bbox ? "pending" : "idle", diff, settled: null, stableMs };
  }

  private commit(now: number, src = this.curr) {
    this.base = this.base && this.base.length === src.length ? this.base : new Float32Array(src.length);
    this.base.set(src);
    erode3(this.base, this.w, this.h, this.baseMin);
    this.stableSince = now;
  }
}
