import { describe, expect, it } from "vitest";
import type { Pixels } from "./homography";
import { detectCropGesture, resolveGestureTag } from "./gestureDetect";

function blank(w: number, h: number): Pixels {
  const data = new Uint8ClampedArray(w * h * 4);
  data.fill(245);
  return { data, width: w, height: h };
}

function dot(px: Pixels, cx: number, cy: number, r = 1) {
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      const x = Math.round(cx + dx);
      const y = Math.round(cy + dy);
      if (x < 0 || y < 0 || x >= px.width || y >= px.height) continue;
      const i = (y * px.width + x) * 4;
      px.data[i] = px.data[i + 1] = px.data[i + 2] = 30;
    }
  }
}

describe("detectCropGesture", () => {
  it("detects a '?' shape with a disconnected bottom dot", () => {
    const px = blank(20, 36);
    // Top hook
    for (let x = 6; x <= 14; x++) dot(px, x, 5);
    for (let y = 5; y <= 14; y++) dot(px, 14, y);
    for (let y = 14; y <= 21; y++) dot(px, 10, y);
    // Quiet gap rows 23..28, then bottom dot at y=31
    dot(px, 10, 31, 2);
    expect(detectCropGesture(px)).toBe("?");
  });

  it("detects a '~' wave stroke", () => {
    const px = blank(60, 22);
    for (let x = 4; x < 56; x++) {
      const u = (x - 4) / 52;
      const y = 11 - Math.sin(u * Math.PI * 2.2) * 6;
      dot(px, x, y, 1);
    }
    expect(detectCropGesture(px)).toBe("~");
  });

  it("returns null for a plain horizontal dash", () => {
    const px = blank(50, 20);
    for (let x = 4; x < 46; x++) dot(px, x, 10, 1);
    expect(detectCropGesture(px)).toBeNull();
  });
});

describe("resolveGestureTag", () => {
  it("prefers explicit trailing OCR symbols over pixel hint", () => {
    expect(resolveGestureTag("y = sin(x) ~", "?")).toBe("~");
    expect(resolveGestureTag("d/dx (x^2) = ?", null)).toBe("?");
    expect(resolveGestureTag("F = ma", "~")).toBe("~");
  });
});
