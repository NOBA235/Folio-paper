import { describe, expect, it } from "vitest";
import {
  affineAt,
  computeHomography,
  invert3x3,
  mul3,
  rectCorners,
  transformPoint,
  warpImageToFlat,
  type Mat3,
  type Pixels,
  type Quad,
} from "./homography";

const camQuad: Quad = [
  { x: 212.4, y: 88.1 },
  { x: 1034.7, y: 131.9 },
  { x: 1171.2, y: 690.3 },
  { x: 95.8, y: 622.6 },
];

function expectClose(a: { x: number; y: number }, b: { x: number; y: number }, eps = 1e-6) {
  expect(Math.abs(a.x - b.x)).toBeLessThan(eps);
  expect(Math.abs(a.y - b.y)).toBeLessThan(eps);
}

describe("computeHomography", () => {
  it("is identity for identical quads", () => {
    const q = rectCorners(640, 480);
    const H = computeHomography(q, q)!;
    const I = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    H.forEach((v, i) => expect(v).toBeCloseTo(I[i], 10));
  });

  it("maps all four correspondences exactly", () => {
    const flat = rectCorners(840, 1188);
    const H = computeHomography(camQuad, flat)!;
    camQuad.forEach((p, i) => expectClose(transformPoint(H, p), flat[i], 1e-7));
  });

  it("recovers a known projective matrix", () => {
    const G: Mat3 = [1.3, 0.21, 40, -0.12, 0.95, 18, 0.0004, -0.0002, 1];
    const src = rectCorners(500, 700);
    const dst = src.map((p) => transformPoint(G, p)) as Quad;
    const H = computeHomography(src, dst)!;
    H.forEach((v, i) => expect(v).toBeCloseTo(G[i], 9));

    // and agrees on interior points, not just the corners
    for (const p of [{ x: 250, y: 350 }, { x: 13, y: 640 }, { x: 499, y: 1 }]) {
      expectClose(transformPoint(H, p), transformPoint(G, p), 1e-7);
    }
  });

  it("returns null for degenerate (collinear) corners", () => {
    const line: Quad = [
      { x: 0, y: 0 },
      { x: 10, y: 10 },
      { x: 20, y: 20 },
      { x: 30, y: 30 },
    ];
    expect(computeHomography(line, rectCorners(100, 100))).toBeNull();
  });
});

describe("invert3x3", () => {
  it("H · H⁻¹ ≈ I and round-trips points", () => {
    const H = computeHomography(camQuad, rectCorners(840, 1188))!;
    const Hi = invert3x3(H)!;
    const P = mul3(H, Hi);
    const s = P[8];
    [1, 0, 0, 0, 1, 0, 0, 0, 1].forEach((v, i) => expect(P[i] / s).toBeCloseTo(v, 9));

    const p = { x: 611.2, y: 402.9 };
    expectClose(transformPoint(Hi, transformPoint(H, p)), p, 1e-7);
  });

  it("matches solving the reverse direction directly", () => {
    const flat = rectCorners(840, 1188);
    const Hi = invert3x3(computeHomography(camQuad, flat)!)!;
    const Hr = computeHomography(flat, camQuad)!;
    Hi.forEach((v, i) => expect(v).toBeCloseTo(Hr[i], 8));
  });

  it("returns null for singular matrices", () => {
    expect(invert3x3([1, 2, 3, 2, 4, 6, 0, 0, 1])).toBeNull();
  });
});

describe("affineAt", () => {
  it("matches transformPoint at the anchor and to first order nearby", () => {
    const Hi = computeHomography(rectCorners(840, 1188), camQuad)!;
    const [a, b, c, d, e, f] = affineAt(Hi, 600, 100);
    const at = (x: number, y: number) => ({ x: a * x + c * y + e, y: b * x + d * y + f });
    expectClose(at(600, 100), transformPoint(Hi, { x: 600, y: 100 }), 1e-9);
    expectClose(at(601, 100.5), transformPoint(Hi, { x: 601, y: 100.5 }), 1e-3);
  });
});

describe("warpImageToFlat", () => {
  function gradient(w: number, h: number): Pixels {
    const data = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        data[i] = x * 2;
        data[i + 1] = y * 2;
        data[i + 2] = 128;
        data[i + 3] = 255;
      }
    return { data, width: w, height: h };
  }
  const blank = (w: number, h: number): Pixels => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h });

  it("reproduces the source when the quad is the full frame", () => {
    const src = gradient(64, 48);
    const H = computeHomography(rectCorners(64, 48), rectCorners(64, 48))!;
    const out = warpImageToFlat(src, H, blank(64, 48));
    for (let i = 0; i < src.data.length; i++) expect(Math.abs(out.data[i] - src.data[i])).toBeLessThanOrEqual(1);
  });

  it("crops a sub-rectangle with scaling", () => {
    const src = gradient(100, 100);
    const sub: Quad = [
      { x: 20, y: 30 },
      { x: 60, y: 30 },
      { x: 60, y: 70 },
      { x: 20, y: 70 },
    ];
    // flat 20x20 -> each flat px covers 2 src px
    const H = computeHomography(rectCorners(20, 20), sub)!;
    const out = warpImageToFlat(src, H, blank(20, 20));
    // flat (5,5) center = (5.5,5.5) -> src (31,41) -> sample at pixel coord 30.5,40.5
    const i = (5 * 20 + 5) * 4;
    expect(out.data[i]).toBeCloseTo(61, 0);
    expect(out.data[i + 1]).toBeCloseTo(81, 0);
  });
});
