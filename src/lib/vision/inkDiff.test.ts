import { describe, expect, it } from "vitest";
import type { Pixels } from "./homography";
import { diffInk, InkStabilizer } from "./inkDiff";

const W = 200;
const H = 280;

// deterministic LCG so tests don't flake on noise
function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}

function paper(seed = 1, gain = 1): Pixels {
  const r = rng(seed);
  const data = new Uint8ClampedArray(W * H * 4);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      // soft lamp falloff + sensor noise
      const v = (232 - x * 0.12 - y * 0.06 + (r() - 0.5) * 8) * gain;
      const i = (y * W + x) * 4;
      data[i] = v;
      data[i + 1] = v;
      data[i + 2] = v * 0.97;
      data[i + 3] = 255;
    }
  return { data, width: W, height: H };
}

function stroke(px: Pixels, x0: number, y0: number, x1: number, y1: number, ink = 55, thick = 2) {
  const steps = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)) * 2;
  for (let s = 0; s <= steps; s++) {
    const cx = Math.round(x0 + ((x1 - x0) * s) / steps);
    const cy = Math.round(y0 + ((y1 - y0) * s) / steps);
    for (let dy = 0; dy < thick; dy++)
      for (let dx = 0; dx < thick; dx++) {
        const i = ((cy + dy) * W + cx + dx) * 4;
        px.data[i] = px.data[i + 1] = px.data[i + 2] = ink;
      }
  }
  return px;
}

describe("diffInk", () => {
  it("finds a new stroke despite a global exposure drop", () => {
    const base = paper(1);
    const curr = stroke(paper(2, 0.82), 60, 100, 110, 130);
    const d = diffInk(base, curr);
    expect(d.bbox).not.toBeNull();
    const b = d.bbox!;
    expect(b.x).toBeGreaterThanOrEqual(58);
    expect(b.y).toBeGreaterThanOrEqual(98);
    expect(b.x + b.w).toBeLessThanOrEqual(114);
    expect(b.y + b.h).toBeLessThanOrEqual(134);
    expect(b.w).toBeGreaterThan(45);
  });

  it("ignores lighting-only changes and a soft shadow", () => {
    const base = paper(3);
    const curr = paper(4, 0.75);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) {
        const k = 1 - 0.35 * Math.max(0, 1 - Math.hypot(x - 150, y - 60) / 90);
        const i = (y * W + x) * 4;
        curr.data[i] *= k;
        curr.data[i + 1] *= k;
        curr.data[i + 2] *= k;
      }
    expect(diffInk(base, curr).bbox).toBeNull();
  });

  it("ignores a 1px shift of existing ink", () => {
    const base = stroke(paper(5), 30, 40, 160, 60);
    const curr = stroke(paper(6), 31, 41, 161, 61);
    expect(diffInk(base, curr).bbox).toBeNull();
  });

  it("splits far-apart marks into separate boxes", () => {
    const base = paper(7);
    const curr = stroke(stroke(paper(8), 20, 20, 50, 30), 140, 220, 180, 250);
    const d = diffInk(base, curr);
    expect(d.boxes).toHaveLength(2);
  });
});

describe("InkStabilizer", () => {
  it("emits settled ink once after it stops changing, then rebases", () => {
    const st = new InkStabilizer({ settleMs: 1500 });
    expect(st.push(paper(10), 0).status).toBe("calibrating");
    expect(st.push(paper(11), 100).status).toBe("idle");

    const inked = () => stroke(paper(12), 70, 70, 120, 90);
    expect(st.push(inked(), 200).status).toBe("moving");

    let settled = 0;
    let at = -1;
    for (let t = 300; t <= 2400; t += 100) {
      const f = st.push(inked(), t);
      if (f.settled) {
        settled++;
        at = t;
      }
    }
    expect(settled).toBe(1);
    expect(at).toBe(1700);
    expect(st.push(inked(), 2500).diff?.bbox ?? null).toBeNull();
  });

  it("flags a hand-sized occlusion and doesn't settle under it", () => {
    const st = new InkStabilizer({ settleMs: 500 });
    st.push(paper(20), 0);
    const hand = () => {
      const p = paper(21);
      for (let y = 120; y < H; y++)
        for (let x = 40; x < 170; x++) {
          const i = (y * W + x) * 4;
          p.data[i] = 120;
          p.data[i + 1] = 90;
          p.data[i + 2] = 80;
        }
      return p;
    };
    for (let t = 100; t <= 1500; t += 100) {
      const f = st.push(hand(), t);
      expect(f.status).toBe("occluded");
      expect(f.settled).toBeNull();
    }
  });
});
