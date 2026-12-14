"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  affineAt,
  computeHomography,
  invert3x3,
  mul3,
  transformPoint,
  warpImageToFlatCanvas,
  type Mat3,
  type Point,
  type Quad,
} from "@/lib/vision/homography";
import { InkStabilizer, type Box, type InkStatus } from "@/lib/vision/inkDiff";

const STORAGE_KEY = "folio.calibration.v1";
const FLAT_LONG = 560;
const WORK_MAX = 960;
const INK_INTERVAL = 100;
const MAX_SETTLED = 8;

const SHEETS = { a4: 297 / 210, letter: 11 / 8.5 } as const;
type Sheet = keyof typeof SHEETS;

const CORNERS = ["Top left", "Top right", "Bottom right", "Bottom left"] as const;
const CORNER_TAGS = ["TL", "TR", "BR", "BL"] as const;

const DEFAULT_QUAD: Quad = [
  { x: 0.3, y: 0.12 },
  { x: 0.7, y: 0.12 },
  { x: 0.74, y: 0.9 },
  { x: 0.26, y: 0.9 },
];

type Cam =
  | { state: "starting" }
  | { state: "live" }
  | { state: "denied" }
  | { state: "error"; msg: string };

type Stats = { fps: number; frameMs: number; warpMs: number; ink: InkStatus; stableMs: number; settled: number };

type Settled = { box: Box; n: number };

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

function flatSize(sheet: Sheet, landscape: boolean) {
  const short = Math.round(FLAT_LONG / SHEETS[sheet]);
  return landscape ? { w: FLAT_LONG, h: short } : { w: short, h: FLAT_LONG };
}

// Same sign of every edge cross product ⇒ convex, non-self-intersecting.
function isConvex(q: Quad) {
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = q[i], b = q[(i + 1) % 4], c = q[(i + 2) % 4];
    const z = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (Math.abs(z) < 1e-9) return false;
    if (sign === 0) sign = Math.sign(z);
    else if (Math.sign(z) !== sign) return false;
  }
  return true;
}

function loadCalibration(): { quad: Quad; sheet: Sheet; landscape: boolean } | null {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? "null");
    if (!raw || !Array.isArray(raw.quad) || raw.quad.length !== 4) return null;
    const quad = raw.quad.map((p: Point) => ({ x: clamp01(+p.x), y: clamp01(+p.y) })) as Quad;
    if (quad.some((p) => Number.isNaN(p.x) || Number.isNaN(p.y))) return null;
    return { quad, sheet: raw.sheet in SHEETS ? raw.sheet : "a4", landscape: !!raw.landscape };
  } catch {
    return null;
  }
}

function poly(ctx: CanvasRenderingContext2D, pts: Point[]) {
  ctx.beginPath();
  pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
  ctx.closePath();
}

// White hairline over a soft dark underlay: reads on any camera background.
function duoStroke(ctx: CanvasRenderingContext2D, dpr: number, weight = 1, alpha = 1) {
  ctx.globalAlpha = alpha;
  ctx.lineWidth = 3 * weight * dpr;
  ctx.strokeStyle = "rgba(0,0,0,0.5)";
  ctx.stroke();
  ctx.lineWidth = 1.1 * weight * dpr;
  ctx.strokeStyle = "#fff";
  ctx.stroke();
  ctx.globalAlpha = 1;
}

function rectPts(H: Mat3, x: number, y: number, w: number, h: number) {
  return [
    transformPoint(H, { x, y }),
    transformPoint(H, { x: x + w, y }),
    transformPoint(H, { x: x + w, y: y + h }),
    transformPoint(H, { x, y: y + h }),
  ];
}

function drawCameraOverlay(
  ctx: CanvasRenderingContext2D,
  quadPx: Quad,
  flatToOv: Mat3 | null,
  fw: number,
  fh: number,
  dpr: number,
  settled: Settled[],
) {
  const { width, height } = ctx.canvas;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, width, height);

  poly(ctx, quadPx);
  if (!flatToOv) {
    ctx.setLineDash([6 * dpr, 6 * dpr]);
    duoStroke(ctx, dpr);
    ctx.setLineDash([]);
    return;
  }
  duoStroke(ctx, dpr);

  // Lines stay lines under a homography, so projecting endpoints is exact.
  ctx.beginPath();
  for (let i = 1; i < 8; i++) {
    const a = transformPoint(flatToOv, { x: (fw * i) / 8, y: 0 });
    const b = transformPoint(flatToOv, { x: (fw * i) / 8, y: fh });
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
  }
  const rows = Math.round(8 * (fh / fw));
  for (let i = 1; i < rows; i++) {
    const a = transformPoint(flatToOv, { x: 0, y: (fh * i) / rows });
    const b = transformPoint(flatToOv, { x: fw, y: (fh * i) / rows });
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
  }
  duoStroke(ctx, dpr, 0.6, 0.35);

  // AR test card pinned to the right margin of the sheet
  const bx = fw * 0.64, by = fh * 0.05, bw = fw * 0.3, bh = fh * 0.13;
  poly(ctx, rectPts(flatToOv, bx, by, bw, bh));
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.fill();
  ctx.lineWidth = dpr;
  ctx.strokeStyle = "#000";
  ctx.stroke();

  ctx.beginPath();
  for (let i = 1; i <= 3; i++) {
    const y = by + bh * (0.38 + i * 0.15);
    const a = transformPoint(flatToOv, { x: bx + bw * 0.08, y });
    const b = transformPoint(flatToOv, { x: bx + bw * 0.92, y });
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
  }
  ctx.lineWidth = 0.75 * dpr;
  ctx.strokeStyle = "rgba(0,0,0,0.35)";
  ctx.stroke();

  const tx = bx + bw * 0.08, ty = by + bh * 0.3;
  ctx.setTransform(...affineAt(flatToOv, tx, ty));
  ctx.fillStyle = "#000";
  ctx.font = `600 ${Math.max(8, fh * 0.022)}px ui-monospace, monospace`;
  ctx.textBaseline = "alphabetic";
  ctx.fillText("AR / PLANE LOCK", tx, ty);
  ctx.setTransform(1, 0, 0, 1, 0, 0);

  for (const s of settled) {
    poly(ctx, rectPts(flatToOv, s.box.x - 3, s.box.y - 3, s.box.w + 6, s.box.h + 6));
    duoStroke(ctx, dpr, 1.2);
    const lx = s.box.x - 3, ly = s.box.y - 6;
    ctx.setTransform(...affineAt(flatToOv, lx, ly));
    ctx.font = `600 ${Math.max(8, fh * 0.02)}px ui-monospace, monospace`;
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(0,0,0,0.6)";
    ctx.strokeText(`ink ${s.n}`, lx, ly);
    ctx.fillStyle = "#fff";
    ctx.fillText(`ink ${s.n}`, lx, ly);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }
}

function drawFlatOverlay(
  ctx: CanvasRenderingContext2D,
  pending: Box[],
  settled: Settled[],
  hover: Point | null,
) {
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#000";
  ctx.setLineDash([3, 3]);
  for (const b of pending) ctx.strokeRect(b.x - 2.5, b.y - 2.5, b.w + 5, b.h + 5);
  ctx.setLineDash([]);

  ctx.font = "600 9px ui-monospace, monospace";
  ctx.textBaseline = "bottom";
  for (const s of settled) {
    const { x, y, w, h } = s.box;
    ctx.strokeRect(x - 3.5, y - 3.5, w + 7, h + 7);
    const label = `${s.n}`;
    const lw = ctx.measureText(label).width + 6;
    ctx.fillStyle = "#000";
    ctx.fillRect(x - 4, y - 16, lw, 12);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, x - 1, y - 5);
  }

  if (hover) {
    const { width, height } = ctx.canvas;
    ctx.beginPath();
    ctx.moveTo(hover.x + 0.5, 0);
    ctx.lineTo(hover.x + 0.5, height);
    ctx.moveTo(0, hover.y + 0.5);
    ctx.lineTo(width, hover.y + 0.5);
    ctx.strokeStyle = "rgba(0,0,0,0.45)";
    ctx.stroke();
  }
}

export default function PaperWorkspace() {
  const [quad, setQuad] = useState<Quad>(DEFAULT_QUAD);
  const [sheet, setSheet] = useState<Sheet>("a4");
  const [landscape, setLandscape] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [cam, setCam] = useState<Cam>({ state: "starting" });
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState("");
  const [videoAspect, setVideoAspect] = useState(16 / 9);
  const [dragging, setDragging] = useState<number | null>(null);
  const [placing, setPlacing] = useState<number | null>(null);
  const [announce, setAnnounce] = useState("");
  const [stats, setStats] = useState<Stats>({ fps: 0, frameMs: 0, warpMs: 0, ink: "calibrating", stableMs: 0, settled: 0 });
  const [H, setH] = useState<Mat3 | null>(null);

  const stageRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const flatRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const camGen = useRef(0);
  const quadRef = useRef(quad);
  const flatDimsRef = useRef(flatSize(sheet, landscape));
  const hoverRef = useRef<Point | null>(null);
  const settledRef = useRef<Settled[]>([]);
  const inkSeq = useRef(0);
  const inkRef = useRef<InkStabilizer | null>(null);
  inkRef.current ??= new InkStabilizer({ settleMs: 1500 });

  quadRef.current = quad;
  flatDimsRef.current = flatSize(sheet, landscape);
  const flat = flatDimsRef.current;
  const convex = isConvex(quad);

  useEffect(() => {
    const saved = loadCalibration();
    if (saved) {
      setQuad(saved.quad);
      setSheet(saved.sheet);
      setLandscape(saved.landscape);
    }
    setLoaded(true);
  }, []);

  useEffect(() => {
    if (!loaded || dragging !== null) return;
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ quad, sheet, landscape }));
  }, [quad, sheet, landscape, loaded, dragging]);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
  }, []);

  const startCamera = useCallback(
    async (id?: string) => {
      const gen = ++camGen.current;
      stopCamera();
      setCam({ state: "starting" });
      if (!navigator.mediaDevices?.getUserMedia) {
        setCam({ state: "error", msg: "Camera access needs HTTPS or localhost." });
        return;
      }
      try {
        const size = { width: { ideal: 1920 }, height: { ideal: 1080 } };
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: id ? { deviceId: { exact: id }, ...size } : { facingMode: { ideal: "environment" }, ...size },
        });
        // a newer start (or unmount) won the race — drop this stream
        if (gen !== camGen.current) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        const v = videoRef.current!;
        v.srcObject = stream;
        await v.play();
        setCam({ state: "live" });
        setDeviceId(stream.getVideoTracks()[0]?.getSettings().deviceId ?? "");
        const all = await navigator.mediaDevices.enumerateDevices();
        setDevices(all.filter((d) => d.kind === "videoinput"));
      } catch (e) {
        if (gen !== camGen.current) return;
        const name = (e as DOMException).name;
        if (name === "NotAllowedError" || name === "SecurityError") setCam({ state: "denied" });
        else setCam({ state: "error", msg: name === "NotFoundError" ? "No camera found." : (e as Error).message });
      }
    },
    [stopCamera],
  );

  useEffect(() => {
    startCamera();
    return () => {
      camGen.current++;
      stopCamera();
    };
  }, [startCamera, stopCamera]);

  useEffect(() => {
    const stage = stageRef.current;
    const ov = overlayRef.current;
    if (!stage || !ov) return;
    const ro = new ResizeObserver(([entry]) => {
      const dpr = window.devicePixelRatio || 1;
      ov.width = Math.round(entry.contentRect.width * dpr);
      ov.height = Math.round(entry.contentRect.height * dpr);
    });
    ro.observe(stage);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (placing === null) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setPlacing(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [placing]);

  useEffect(() => {
    if (!announce) return;
    const t = setTimeout(() => setAnnounce(""), 1200);
    return () => clearTimeout(t);
  }, [announce]);

  useEffect(() => {
    const work = document.createElement("canvas");
    const wctx = work.getContext("2d", { willReadFrequently: true })!;
    let raf = 0;
    let geomKey = "";
    let camToFlat: Mat3 | null = null;
    let flatToCam: Mat3 | null = null;
    let flatImg: ImageData | undefined;
    let lastInk = 0;
    let lastStats = 0;
    let lastT = 0;
    let fps = 0, frameMs = 0, warpMs = 0;
    let inkStatus: InkStatus = "calibrating";
    let stableMs = 0;
    let pending: Box[] = [];

    const loop = (t: number) => {
      raf = requestAnimationFrame(loop);
      const v = videoRef.current;
      const ov = overlayRef.current;
      const fc = flatRef.current;
      if (!v || !ov || !fc || v.readyState < 2 || !v.videoWidth) return;
      const t0 = performance.now();

      const scale = Math.min(1, WORK_MAX / v.videoWidth);
      const ww = Math.round(v.videoWidth * scale);
      const wh = Math.round(v.videoHeight * scale);
      if (work.width !== ww || work.height !== wh) {
        work.width = ww;
        work.height = wh;
      }
      const { w: fw, h: fh } = flatDimsRef.current;
      if (fc.width !== fw || fc.height !== fh) {
        fc.width = fw;
        fc.height = fh;
        flatImg = undefined;
      }

      const q = quadRef.current;
      const key = `${ww}x${wh}|${fw}x${fh}|${q.map((p) => `${p.x},${p.y}`).join(";")}`;
      if (key !== geomKey) {
        geomKey = key;
        const qPx = q.map((p) => ({ x: p.x * ww, y: p.y * wh })) as Quad;
        const flatQuad: Quad = [
          { x: 0, y: 0 },
          { x: fw, y: 0 },
          { x: fw, y: fh },
          { x: 0, y: fh },
        ];
        camToFlat = isConvex(q) ? computeHomography(qPx, flatQuad) : null;
        flatToCam = camToFlat && invert3x3(camToFlat);
        setH(camToFlat);
        inkRef.current!.reset();
        settledRef.current = [];
        pending = [];
      }

      const dpr = window.devicePixelRatio || 1;
      const octx = ov.getContext("2d")!;
      const quadOv = q.map((p) => ({ x: p.x * ov.width, y: p.y * ov.height })) as Quad;

      if (!flatToCam || !camToFlat) {
        drawCameraOverlay(octx, quadOv, null, fw, fh, dpr, []);
        return;
      }

      wctx.drawImage(v, 0, 0, ww, wh);
      const frame = wctx.getImageData(0, 0, ww, wh);
      const fctx = fc.getContext("2d")!;
      const tw = performance.now();
      flatImg = warpImageToFlatCanvas(frame, flatToCam, fctx, flatImg);
      warpMs += (performance.now() - tw - warpMs) * 0.1;

      if (t - lastInk >= INK_INTERVAL) {
        lastInk = t;
        const r = inkRef.current!.push(flatImg, t);
        inkStatus = r.status;
        stableMs = r.stableMs;
        pending = r.status === "pending" || r.status === "moving" ? (r.diff?.boxes ?? []) : [];
        if (r.settled?.bbox) {
          settledRef.current = [...settledRef.current, { box: r.settled.bbox, n: ++inkSeq.current }].slice(-MAX_SETTLED);
        }
      }

      const hov = hoverRef.current;
      const hoverFlat = hov ? transformPoint(camToFlat, { x: hov.x * ww, y: hov.y * wh }) : null;
      drawFlatOverlay(fctx, pending, settledRef.current, hoverFlat);

      // flat px → work px → overlay px
      const toOv = mul3([ov.width / ww, 0, 0, 0, ov.height / wh, 0, 0, 0, 1], flatToCam);
      drawCameraOverlay(octx, quadOv, toOv, fw, fh, dpr, settledRef.current);

      const dt = lastT ? t - lastT : 16;
      lastT = t;
      fps += (1000 / dt - fps) * 0.1;
      frameMs += (performance.now() - t0 - frameMs) * 0.1;
      if (t - lastStats > 250) {
        lastStats = t;
        setStats({ fps, frameMs, warpMs, ink: inkStatus, stableMs, settled: inkSeq.current });
      }
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  const toNorm = (e: { clientX: number; clientY: number }): Point => {
    const r = stageRef.current!.getBoundingClientRect();
    return { x: clamp01((e.clientX - r.left) / r.width), y: clamp01((e.clientY - r.top) / r.height) };
  };

  const setCorner = (i: number, p: Point) =>
    setQuad((q) => q.map((c, j) => (j === i ? p : c)) as Quad);

  const onHandleKey = (i: number, e: React.KeyboardEvent) => {
    const step = e.shiftKey ? 0.01 : 0.002;
    const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (!d) return;
    e.preventDefault();
    const c = quad[i];
    setCorner(i, { x: clamp01(c.x + d[0]), y: clamp01(c.y + d[1]) });
    setAnnounce(`${CORNERS[i]} corner moved`);
  };

  const onStageClick = (e: React.MouseEvent) => {
    if (placing === null) return;
    setCorner(placing, toNorm(e));
    const next = placing + 1;
    setPlacing(next < 4 ? next : null);
    setAnnounce(next < 4 ? `Placed. Now tap the ${CORNERS[next].toLowerCase()} corner.` : "All four corners placed.");
  };

  const resetInk = () => {
    inkRef.current!.reset();
    settledRef.current = [];
    inkSeq.current = 0;
  };

  const btn =
    "h-7 rounded-md border border-line bg-panel px-2.5 text-xs font-medium transition-colors hover:bg-fg/5 disabled:opacity-40 aria-pressed:bg-fg aria-pressed:text-bg";
  const field = "h-7 rounded-md border border-line bg-panel px-2 text-xs";

  return (
    <main className="flex min-h-dvh flex-col">
      <header className="flex h-12 shrink-0 items-center justify-between gap-4 border-b border-line px-4">
        <div className="flex items-baseline gap-3">
          <span className="text-sm font-semibold tracking-tight">Folio</span>
          <span className="hidden font-mono text-[11px] text-muted sm:inline">spatial core</span>
        </div>
        <div className="flex flex-wrap items-center justify-end gap-2">
          {devices.length > 1 && (
            <select
              aria-label="Camera"
              className={`${field} max-w-44`}
              value={deviceId}
              onChange={(e) => startCamera(e.target.value)}
            >
              {devices.map((d, i) => (
                <option key={d.deviceId} value={d.deviceId}>
                  {d.label || `Camera ${i + 1}`}
                </option>
              ))}
            </select>
          )}
          <select
            aria-label="Paper size"
            className={field}
            value={sheet}
            onChange={(e) => setSheet(e.target.value as Sheet)}
          >
            <option value="a4">A4</option>
            <option value="letter">Letter</option>
          </select>
          <button type="button" className={btn} aria-pressed={landscape} onClick={() => setLandscape((l) => !l)}>
            Landscape
          </button>
          <span className="mx-1 h-4 w-px bg-line" />
          <button
            type="button"
            className={btn}
            aria-pressed={placing !== null}
            onClick={() => setPlacing((p) => (p === null ? 0 : null))}
          >
            {placing === null ? "Tap corners" : `Tap ${CORNER_TAGS[placing]}`}
          </button>
          <button type="button" className={btn} onClick={() => setQuad(DEFAULT_QUAD)}>
            Reset
          </button>
          <button type="button" className={btn} onClick={resetInk} disabled={!H}>
            Rebase ink
          </button>
        </div>
      </header>

      <div className="grid flex-1 lg:grid-cols-[minmax(0,1fr)_380px]">
        <section className="flex min-w-0 flex-col gap-3 border-line p-4 lg:border-r">
          <div
            ref={stageRef}
            className={`relative w-full overflow-hidden rounded-lg border border-line bg-black ${placing !== null ? "cursor-crosshair" : ""}`}
            style={{ aspectRatio: videoAspect }}
            onClick={onStageClick}
            onPointerMove={(e) => (hoverRef.current = toNorm(e))}
            onPointerLeave={() => (hoverRef.current = null)}
          >
            <video
              ref={videoRef}
              className="absolute inset-0 h-full w-full object-fill"
              playsInline
              muted
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                if (v.videoWidth && v.videoHeight) setVideoAspect(v.videoWidth / v.videoHeight);
              }}
            />
            <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full" />

            {quad.map((p, i) => (
              <button
                key={i}
                type="button"
                aria-label={`${CORNERS[i]} corner handle. Use arrow keys to move, Shift for larger steps.`}
                className={`group absolute -translate-x-1/2 -translate-y-1/2 touch-none select-none rounded-full p-2 outline-none ${
                  dragging === i ? "cursor-grabbing" : "cursor-grab"
                }`}
                style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%`, WebkitUserSelect: "none" }}
                onClick={(e) => e.stopPropagation()}
                onPointerDown={(e) => {
                  if (e.button !== 0) return;
                  e.currentTarget.setPointerCapture(e.pointerId);
                  setDragging(i);
                }}
                onPointerMove={(e) => {
                  if (e.currentTarget.hasPointerCapture(e.pointerId)) setCorner(i, toNorm(e));
                }}
                onLostPointerCapture={() => setDragging(null)}
                onKeyDown={(e) => onHandleKey(i, e)}
              >
                <span
                  className={`block size-5 rounded-full border-[1.5px] border-white bg-black/30 shadow-[0_0_0_1px_rgba(0,0,0,0.5)] backdrop-blur-sm transition-transform group-focus-visible:ring-2 group-focus-visible:ring-white group-focus-visible:ring-offset-2 group-focus-visible:ring-offset-black ${
                    dragging === i ? "scale-125" : ""
                  } ${placing === i ? "animate-pulse" : ""}`}
                />
                <span className="pointer-events-none absolute left-1/2 top-full -translate-x-1/2 font-mono text-[10px] font-medium text-white [text-shadow:0_0_3px_#000]">
                  {CORNER_TAGS[i]}
                </span>
              </button>
            ))}

            {cam.state !== "live" && (
              <div className="absolute inset-0 grid place-items-center bg-black/80 p-6 text-center text-sm text-white">
                <div className="flex max-w-xs flex-col items-center gap-3">
                  {cam.state === "starting" && <p className="text-white/70">Waiting for camera…</p>}
                  {cam.state === "denied" && (
                    <p>Camera access is blocked. Allow it from the address bar, then retry.</p>
                  )}
                  {cam.state === "error" && <p>{cam.msg}</p>}
                  {cam.state !== "starting" && (
                    <button
                      type="button"
                      className="h-7 rounded-md border border-white/30 px-3 text-xs hover:bg-white/10"
                      onClick={() => startCamera(deviceId || undefined)}
                    >
                      Retry
                    </button>
                  )}
                </div>
              </div>
            )}
          </div>

          <p className="text-xs text-muted">
            {placing !== null ? (
              <>
                Tap the <span className="text-fg">{CORNERS[placing].toLowerCase()}</span> corner of the sheet. Esc
                cancels.
              </>
            ) : !convex ? (
              <span className="text-fg">Corners are crossed or collinear — drag them back into a clockwise quad.</span>
            ) : (
              <>Drag the four handles onto the sheet&apos;s corners, or use Tap corners. Calibration is saved locally.</>
            )}
          </p>
        </section>

        <aside className="flex flex-col gap-5 p-4">
          <figure className="flex flex-col gap-2">
            <div
              className="relative mx-auto w-full overflow-hidden rounded-md border border-line bg-white"
              style={{ aspectRatio: `${flat.w} / ${flat.h}`, maxWidth: landscape ? undefined : 340 }}
            >
              <canvas ref={flatRef} className="absolute inset-0 h-full w-full" />
            </div>
            <figcaption className="flex justify-between font-mono text-[11px] text-muted">
              <span>flat sheet</span>
              <span>
                {flat.w}×{flat.h}
              </span>
            </figcaption>
          </figure>

          <dl className="grid grid-cols-3 border-y border-line font-mono text-[11px]">
            {[
              ["fps", stats.fps.toFixed(0)],
              ["frame", `${stats.frameMs.toFixed(1)}ms`],
              ["warp", `${stats.warpMs.toFixed(1)}ms`],
              ["ink", stats.ink],
              ["settle", stats.ink === "pending" ? `${(stats.stableMs / 1000).toFixed(1)}s` : "—"],
              ["marks", `${stats.settled}`],
            ].map(([k, v], i) => (
              <div key={k} className={`flex flex-col gap-0.5 py-2.5 ${i % 3 ? "pl-3" : ""} ${i < 3 ? "border-b border-line" : ""}`}>
                <dt className="text-muted">{k}</dt>
                <dd className="tabular-nums">{v}</dd>
              </div>
            ))}
          </dl>

          <div className="flex flex-col gap-2">
            <h2 className="font-mono text-[11px] text-muted">H · camera → sheet</h2>
            {H ? (
              <div className="grid grid-cols-3 gap-x-3 gap-y-1 font-mono text-[11px] tabular-nums">
                {H.map((v, i) => (
                  <span key={i} className="truncate text-right">
                    {Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(2) : v.toFixed(4)}
                  </span>
                ))}
              </div>
            ) : (
              <p className="font-mono text-[11px] text-muted">no valid solution</p>
            )}
          </div>
        </aside>
      </div>

      <div aria-live="polite" className="sr-only">
        {announce}
      </div>
    </main>
  );
}
