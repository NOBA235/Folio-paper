import type { Pixels } from "./homography";

export type GestureTag = "?" | "~";

/**
 * Fast pixel heuristic on a cropped ink patch (flat-sheet coordinates) to
 * pre-tag '?' (hint) or '~' (animate) before the VLM round-trip finishes.
 */
export function detectCropGesture(px: Pixels): GestureTag | null {
  const { data, width: w, height: h } = px;
  if (w < 8 || h < 8) return null;

  const rowInk = new Uint16Array(h);
  const colY = new Float32Array(w);
  const colN = new Uint16Array(w);
  let total = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0, i = y * w * 4; x < w; x++, i += 4) {
      const luma = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      if (luma < 155) {
        rowInk[y]++;
        colY[x] += y;
        colN[x]++;
        total++;
      }
    }
  }
  if (total < 12) return null;

  const aspect = w / h;

  // '?' is taller than wide, with a quiet horizontal gap separating the hook from the bottom dot.
  if (aspect > 0.22 && aspect < 0.95 && h >= 18) {
    const splitStart = Math.floor(h * 0.52);
    const splitEnd = Math.floor(h * 0.88);
    let topMass = 0;
    let dotMass = 0;
    let gapRows = 0;
    let bestGap = 0;
    let gapEnd = -1;

    for (let y = 0; y < splitStart; y++) topMass += rowInk[y];
    for (let y = splitStart; y < splitEnd; y++) {
      if (rowInk[y] === 0) {
        gapRows++;
        if (gapRows > bestGap) {
          bestGap = gapRows;
          gapEnd = y;
        }
      } else {
        gapRows = 0;
      }
    }
    if (bestGap >= 2 && gapEnd > 0) {
      for (let y = gapEnd + 1; y < h; y++) dotMass += rowInk[y];
      if (topMass >= total * 0.5 && dotMass >= 3 && dotMass <= total * 0.3) return "?";
    }
  }

  // '~' is wider than tall with a single wave: centroid y rises then falls (or vice versa) >= 2 turns.
  if (aspect >= 1.6 && w >= 20) {
    const profile: number[] = [];
    for (let x = 0; x < w; x++) {
      if (colN[x] > 0) profile.push(colY[x] / colN[x]);
    }
    if (profile.length >= 12) {
      // 3-tap box smooth to suppress 1px stroke jitter
      const smooth = profile.map((_, i) => {
        const a = profile[Math.max(0, i - 1)];
        const b = profile[i];
        const c = profile[Math.min(profile.length - 1, i + 1)];
        return (a + b + c) / 3;
      });
      let turns = 0;
      let dir = 0;
      const minSwing = Math.max(1.5, h * 0.12);
      let anchor = smooth[0];
      for (let i = 1; i < smooth.length; i++) {
        const delta = smooth[i] - anchor;
        if (Math.abs(delta) < minSwing) continue;
        const nextDir = Math.sign(delta);
        if (dir !== 0 && nextDir !== dir) turns++;
        dir = nextDir;
        anchor = smooth[i];
      }
      if (turns >= 2) return "~";
    }
  }

  return null;
}

/** Extracts an explicit '?' or '~' trigger from OCR transcription, falling back to pixel hint. */
export function resolveGestureTag(transcription: string, pixelHint: GestureTag | null): GestureTag | null {
  const trimmed = transcription.trim();
  if (!trimmed) return pixelHint;
  if (trimmed.endsWith("~") || /\s~\s*$/.test(trimmed) || /^~/.test(trimmed)) return "~";
  if (trimmed.endsWith("?") || /\?\s*$/.test(trimmed)) return "?";
  return pixelHint;
}
