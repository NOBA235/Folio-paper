export type Point = { x: number; y: number };
/** Corner order is always TL, TR, BR, BL. */
export type Quad = [Point, Point, Point, Point];
/** Row-major 3x3, h[8] normalized to 1 where possible. */
export type Mat3 = number[];

export interface Pixels {
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

export function rectCorners(w: number, h: number): Quad {
  return [
    { x: 0, y: 0 },
    { x: w, y: 0 },
    { x: w, y: h },
    { x: 0, y: h },
  ];
}

// Solves A·x = b in place with partial pivoting. Returns null if singular.
function solve(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let best = Math.abs(A[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(A[r][col]);
      if (v > best) {
        best = v;
        pivot = r;
      }
    }
    if (best < 1e-12) return null;
    if (pivot !== col) {
      [A[col], A[pivot]] = [A[pivot], A[col]];
      [b[col], b[pivot]] = [b[pivot], b[col]];
    }
    const rowC = A[col];
    for (let r = col + 1; r < n; r++) {
      const row = A[r];
      const f = row[col] / rowC[col];
      if (f === 0) continue;
      for (let k = col; k < n; k++) row[k] -= f * rowC[k];
      b[r] -= f * b[col];
    }
  }
  const x = new Array<number>(n);
  for (let r = n - 1; r >= 0; r--) {
    let s = b[r];
    for (let k = r + 1; k < n; k++) s -= A[r][k] * x[k];
    x[r] = s / A[r][r];
  }
  return x;
}

/**
 * H such that dst ~ H·src. With h33 fixed to 1, each correspondence
 * (x,y)->(u,v) gives two linear rows:
 *   h0x + h1y + h2 - h6xu - h7yu = u
 *   h3x + h4y + h5 - h6xv - h7yv = v
 */
export function computeHomography(src: Quad, dst: Quad): Mat3 | null {
  // Shift + scale both point sets to unit-ish range so the 8x8 isn't
  // dominated by the x·u terms (~1e6 at camera resolutions).
  const ns = normalizer(src);
  const nd = normalizer(dst);
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const x = (src[i].x - ns.cx) * ns.s;
    const y = (src[i].y - ns.cy) * ns.s;
    const u = (dst[i].x - nd.cx) * nd.s;
    const v = (dst[i].y - nd.cy) * nd.s;
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]);
    b.push(v);
  }
  const h = solve(A, b);
  if (!h || h.some((v) => !Number.isFinite(v))) return null;
  const Hn = [...h, 1];

  // H = Td⁻¹ · Hn · Ts
  const Ts = [ns.s, 0, -ns.s * ns.cx, 0, ns.s, -ns.s * ns.cy, 0, 0, 1];
  const TdInv = [1 / nd.s, 0, nd.cx, 0, 1 / nd.s, nd.cy, 0, 0, 1];
  return normalize(mul3(TdInv, mul3(Hn, Ts)));
}

function normalizer(q: Quad) {
  const cx = (q[0].x + q[1].x + q[2].x + q[3].x) / 4;
  const cy = (q[0].y + q[1].y + q[2].y + q[3].y) / 4;
  let d = 0;
  for (const p of q) d += Math.hypot(p.x - cx, p.y - cy);
  d /= 4;
  return { cx, cy, s: d > 1e-12 ? Math.SQRT2 / d : 1 };
}

export function mul3(a: Mat3, b: Mat3): Mat3 {
  const r = new Array<number>(9);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return r;
}

function normalize(m: Mat3): Mat3 {
  const s = Math.abs(m[8]) > 1e-12 ? m[8] : 1;
  return m.map((v) => v / s);
}

export function invert3x3(m: Mat3): Mat3 | null {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  // adjugate (transposed cofactors) / det
  return normalize([
    A / det,
    -(b * i - c * h) / det,
    (b * f - c * e) / det,
    B / det,
    (a * i - c * g) / det,
    -(a * f - c * d) / det,
    C / det,
    -(a * h - b * g) / det,
    (a * e - b * d) / det,
  ]);
}

export function transformPoint(H: Mat3, p: Point): Point {
  const w = H[6] * p.x + H[7] * p.y + H[8];
  return {
    x: (H[0] * p.x + H[1] * p.y + H[2]) / w,
    y: (H[3] * p.x + H[4] * p.y + H[5]) / w,
  };
}

/**
 * First-order (Jacobian) affine approximation of H around (x,y), in
 * ctx.setTransform order [a, b, c, d, e, f]. Good enough for drawing small
 * text/glyphs onto the paper plane without per-pixel warping.
 */
export function affineAt(H: Mat3, x: number, y: number): [number, number, number, number, number, number] {
  const w = H[6] * x + H[7] * y + H[8];
  const u = (H[0] * x + H[1] * y + H[2]) / w;
  const v = (H[3] * x + H[4] * y + H[5]) / w;
  const a = (H[0] - u * H[6]) / w;
  const b = (H[3] - v * H[6]) / w;
  const c = (H[1] - u * H[7]) / w;
  const d = (H[4] - v * H[7]) / w;
  return [a, b, c, d, u - a * x - c * y, v - b * x - d * y];
}

/**
 * Inverse-mapped warp: for every flat pixel, find its source location via
 * flatToSrc and bilinear-sample. Pixel centers sit at +0.5.
 */
export function warpImageToFlat(src: Pixels, flatToSrc: Mat3, out: Pixels): Pixels {
  const { data: sd, width: sw, height: sh } = src;
  const { data: od, width: ow, height: oh } = out;
  const [h0, h1, h2, h3, h4, h5, h6, h7, h8] = flatToSrc;
  const maxX = sw - 1;
  const maxY = sh - 1;

  let o = 0;
  for (let y = 0; y < oh; y++) {
    const fy = y + 0.5;
    // numerators/denominator are affine in x, so step them incrementally
    let X = h0 * 0.5 + h1 * fy + h2;
    let Y = h3 * 0.5 + h4 * fy + h5;
    let W = h6 * 0.5 + h7 * fy + h8;
    for (let x = 0; x < ow; x++, X += h0, Y += h3, W += h6, o += 4) {
      const sx = X / W - 0.5;
      const sy = Y / W - 0.5;
      if (W <= 0 || sx < -1 || sy < -1 || sx > sw || sy > sh) {
        od[o] = od[o + 1] = od[o + 2] = 0;
        od[o + 3] = 255;
        continue;
      }
      let x0 = Math.floor(sx);
      let y0 = Math.floor(sy);
      let tx = sx - x0;
      let ty = sy - y0;
      if (x0 < 0) {
        x0 = 0;
        tx = 0;
      } else if (x0 >= maxX) {
        x0 = maxX - 1;
        tx = 1;
      }
      if (y0 < 0) {
        y0 = 0;
        ty = 0;
      } else if (y0 >= maxY) {
        y0 = maxY - 1;
        ty = 1;
      }

      const i00 = (y0 * sw + x0) * 4;
      const i10 = i00 + 4;
      const i01 = i00 + sw * 4;
      const i11 = i01 + 4;
      const w00 = (1 - tx) * (1 - ty);
      const w10 = tx * (1 - ty);
      const w01 = (1 - tx) * ty;
      const w11 = tx * ty;
      od[o] = sd[i00] * w00 + sd[i10] * w10 + sd[i01] * w01 + sd[i11] * w11;
      od[o + 1] = sd[i00 + 1] * w00 + sd[i10 + 1] * w10 + sd[i01 + 1] * w01 + sd[i11 + 1] * w11;
      od[o + 2] = sd[i00 + 2] * w00 + sd[i10 + 2] * w10 + sd[i01 + 2] * w01 + sd[i11 + 2] * w11;
      od[o + 3] = 255;
    }
  }
  return out;
}

export function warpImageToFlatCanvas(
  src: ImageData,
  flatToSrc: Mat3,
  ctx: CanvasRenderingContext2D,
  out?: ImageData,
): ImageData {
  const { width, height } = ctx.canvas;
  const target = out && out.width === width && out.height === height ? out : ctx.createImageData(width, height);
  warpImageToFlat(src, flatToSrc, target);
  ctx.putImageData(target, 0, 0);
  return target;
}
