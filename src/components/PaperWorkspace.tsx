"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { AnalyzeInkResponse } from "@/app/api/analyze-ink/route";
import ArOverlayLayer, { type PaperAnnotation } from "@/components/ArOverlayLayer";
import BenchmarkModal, { type SessionMetric } from "@/components/BenchmarkModal";
import MemorySidebar from "@/components/MemorySidebar";
import type { ConceptEdgeRecord, PageRecord, PageSnapshot } from "@/lib/db/supabase";
import { detectCropGesture } from "@/lib/vision/gestureDetect";
import {
  DEMO_PRESETS,
  SIM_H,
  SIM_QUAD,
  SIM_W,
  SimulatedDesk,
  type DemoStrokePreset,
} from "@/lib/vision/simulatedDesk";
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
const SHEET_STORAGE_KEY = "folio.sheet.v1";
const FLAT_LONG = 560;
const WORK_MAX = 960;
const INK_INTERVAL = 100;
const MAX_SETTLED = 6;
const CROP_PAD = 14;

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

function speakNudge(text: string) {
  if (typeof window === "undefined" || !("speechSynthesis" in window) || !text.trim()) return;
  try {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.04;
    u.pitch = 1.0;
    u.volume = 0.85;
    window.speechSynthesis.speak(u);
  } catch {
    // Ignore autoplay / synthesis restrictions
  }
}

function cropFromImageData(src: ImageData, box: Box) {
  const x0 = Math.max(0, Math.floor(box.x - CROP_PAD));
  const y0 = Math.max(0, Math.floor(box.y - CROP_PAD));
  const x1 = Math.min(src.width, Math.ceil(box.x + box.w + CROP_PAD));
  const y1 = Math.min(src.height, Math.ceil(box.y + box.h + CROP_PAD));
  const w = Math.max(1, x1 - x0);
  const h = Math.max(1, y1 - y0);

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d")!;
  const out = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    const srcOff = ((y0 + y) * src.width + x0) * 4;
    const dstOff = y * w * 4;
    out.data.set(src.data.subarray(srcOff, srcOff + w * 4), dstOff);
  }
  ctx.putImageData(out, 0, 0);
  return { dataUrl: canvas.toDataURL("image/png"), pixels: out };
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
  showTestCard: boolean,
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
  duoStroke(ctx, dpr, 0.6, 0.28);

  if (showTestCard) {
    const bx = fw * 0.64, by = fh * 0.05, bw = fw * 0.3, bh = fh * 0.12;
    poly(ctx, rectPts(flatToOv, bx, by, bw, bh));
    ctx.fillStyle = "rgba(255,255,255,0.88)";
    ctx.fill();
    ctx.lineWidth = dpr;
    ctx.strokeStyle = "#000";
    ctx.stroke();

    const tx = bx + bw * 0.08, ty = by + bh * 0.36;
    ctx.setTransform(...affineAt(flatToOv, tx, ty));
    ctx.fillStyle = "#000";
    ctx.font = `600 ${Math.max(8, fh * 0.02)}px ui-monospace, monospace`;
    ctx.textBaseline = "alphabetic";
    ctx.fillText("AR / PLANE LOCK", tx, ty);
    ctx.fillStyle = "rgba(0,0,0,0.6)";
    ctx.font = `500 ${Math.max(7, fh * 0.017)}px ui-sans-serif, sans-serif`;
    ctx.fillText("Write + pause 1.5s", tx, ty + fh * 0.032);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }

  for (const s of settled) {
    poly(ctx, rectPts(flatToOv, s.box.x - 3, s.box.y - 3, s.box.w + 6, s.box.h + 6));
    duoStroke(ctx, dpr, 1.1, 0.85);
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
  const [voice, setVoice] = useState(true);
  const speechUnlockedRef = useRef(false);
  const [loaded, setLoaded] = useState(false);
  const [cam, setCam] = useState<Cam>({ state: "starting" });
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState("");
  const [videoAspect, setVideoAspect] = useState(16 / 9);
  const [overlaySize, setOverlaySize] = useState({ w: 0, h: 0 });
  const [dragging, setDragging] = useState<number | null>(null);
  const [placing, setPlacing] = useState<number | null>(null);
  const [announce, setAnnounce] = useState("");
  const [stats, setStats] = useState<Stats>({ fps: 0, frameMs: 0, warpMs: 0, ink: "calibrating", stableMs: 0, settled: 0 });
  const [H, setH] = useState<Mat3 | null>(null);
  const [annotations, setAnnotations] = useState<PaperAnnotation[]>([]);
  const [analyzingBox, setAnalyzingBox] = useState<Box | null>(null);
  const [activeTag, setActiveTag] = useState("#P1");
  const [memoryOpen, setMemoryOpen] = useState(false);
  const [pages, setPages] = useState<PageRecord[]>([]);
  const [edges, setEdges] = useState<ConceptEdgeRecord[]>([]);
  const [memoryBackend, setMemoryBackend] = useState<"supabase" | "memory">("memory");
  const [switchingSheet, setSwitchingSheet] = useState(false);
  const [demoMode, setDemoMode] = useState(false);
  const [benchmarkOpen, setBenchmarkOpen] = useState(false);
  const [sessionMetrics, setSessionMetrics] = useState<SessionMetric[]>([]);

  const stageRef = useRef<HTMLDivElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const simCanvasRef = useRef<HTMLCanvasElement>(null);
  const simDeskRef = useRef<SimulatedDesk | null>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const flatRef = useRef<HTMLCanvasElement>(null);
  const flatToOvRef = useRef<Mat3 | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const camGen = useRef(0);
  const quadRef = useRef(quad);
  const flatDimsRef = useRef(flatSize(sheet, landscape));
  const voiceRef = useRef(voice);
  const demoModeRef = useRef(demoMode);
  const activeTagRef = useRef(activeTag);
  const annotationsRef = useRef(annotations);
  const hoverRef = useRef<Point | null>(null);
  const settledRef = useRef<Settled[]>([]);
  const inkSeq = useRef(0);
  const inFlightRef = useRef(false);
  const demoHintRef = useRef<string | null>(null);
  const drawingDemoRef = useRef(false);
  const inkRef = useRef<InkStabilizer | null>(null);
  inkRef.current ??= new InkStabilizer({ settleMs: 1500 });

  quadRef.current = quad;
  flatDimsRef.current = flatSize(sheet, landscape);
  voiceRef.current = voice;
  demoModeRef.current = demoMode;
  activeTagRef.current = activeTag;
  annotationsRef.current = annotations;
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
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, [startCamera, stopCamera]);

  useEffect(() => {
    const stage = stageRef.current;
    const ov = overlayRef.current;
    if (!stage || !ov) return;
    const ro = new ResizeObserver(([entry]) => {
      const dpr = window.devicePixelRatio || 1;
      const w = Math.round(entry.contentRect.width * dpr);
      const h = Math.round(entry.contentRect.height * dpr);
      ov.width = w;
      ov.height = h;
      setOverlaySize({ w, h });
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
    const unlock = () => {
      if (speechUnlockedRef.current) return;
      speechUnlockedRef.current = true;
      if (typeof window !== "undefined" && "speechSynthesis" in window) {
        try {
          const u = new SpeechSynthesisUtterance("");
          u.volume = 0;
          window.speechSynthesis.speak(u);
        } catch {
          // Ignore
        }
      }
    };
    window.addEventListener("pointerdown", unlock, { once: true, passive: true });
    return () => window.removeEventListener("pointerdown", unlock);
  }, []);

  useEffect(() => {
    if (!announce) return;
    const t = setTimeout(() => setAnnounce(""), 1200);
    return () => clearTimeout(t);
  }, [announce]);

  const refreshPages = useCallback(async () => {
    try {
      const res = await fetch("/api/pages");
      if (!res.ok) return;
      const data = (await res.json()) as { pages: PageRecord[]; backend: "supabase" | "memory" };
      setPages(data.pages ?? []);
      setMemoryBackend(data.backend ?? "memory");
    } catch {
      // Non-fatal
    }
  }, []);

  const applyPageSnapshot = useCallback(
    (snap: PageSnapshot) => {
      setActiveTag(snap.page.tag);
      localStorage.setItem(SHEET_STORAGE_KEY, snap.page.tag);
      setEdges(snap.edges ?? []);
      setMemoryBackend(snap.backend);

      const restored: PaperAnnotation[] = snap.events.slice(-MAX_SETTLED).map((ev, idx) => ({
        id: idx + 1,
        box: ev.box,
        ocr: {
          transcription: ev.transcription,
          detectedSymbol: null,
          subject: ev.subject,
          confidence: 1,
          mocked: false,
          latencyMs: 0,
        },
        action: ev.action,
        createdAt: Date.parse(ev.createdAt) || Date.now(),
        restored: true,
      }));
      inkSeq.current = restored.length;
      settledRef.current = restored.map((a) => ({ box: a.box, n: a.id }));
      setAnnotations(restored);
      // Rebase so the camera treats the physical sheet now under the lens as baseline
      // and highlights only newly added ink on top of restored notes.
      inkRef.current!.reset();
      void refreshPages();
    },
    [refreshPages],
  );

  const switchSheet = useCallback(
    async (tag: string, title?: string) => {
      setSwitchingSheet(true);
      try {
        const res = await fetch("/api/pages", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tag, title }),
        });
        if (!res.ok) return;
        const snap = (await res.json()) as PageSnapshot;
        applyPageSnapshot(snap);
        setAnnounce(`Switched to sheet ${snap.page.tag}`);
      } finally {
        setSwitchingSheet(false);
      }
    },
    [applyPageSnapshot],
  );

  useEffect(() => {
    const initialTag = localStorage.getItem(SHEET_STORAGE_KEY) || "#P1";
    void switchSheet(initialTag);
  }, [switchSheet]);

  const analyzeSettledInk = useCallback(async (flatImage: ImageData, box: Box, id: number) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    setAnalyzingBox(box);
    try {
      const { dataUrl, pixels } = cropFromImageData(flatImage, box);
      const gestureHint = detectCropGesture(pixels);
      const demoTextHint = demoModeRef.current ? demoHintRef.current : null;
      demoHintRef.current = null;
      const recentContext = annotationsRef.current.slice(-4).map((a) => a.ocr.transcription);

      const res = await fetch("/api/analyze-ink", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          imageBase64: dataUrl,
          mimeType: "image/png",
          box,
          sheetSize: { w: flatImage.width, h: flatImage.height },
          gestureHint,
          demoTextHint,
          recentContext,
          pageTag: activeTagRef.current,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as AnalyzeInkResponse;

      if (data.switchedPage) {
        applyPageSnapshot(data.switchedPage);
        if (voiceRef.current && data.action.spoken) speakNudge(data.action.spoken);
        return;
      }

      const next: PaperAnnotation = {
        id,
        box,
        ocr: data.ocr,
        action: data.action,
        createdAt: Date.now(),
        restored: false,
      };
      setAnnotations((prev) => [...prev, next].slice(-MAX_SETTLED));
      setSessionMetrics((prev) => [
        ...prev,
        { latencyMs: data.totalMs, source: data.action.source, intent: data.action.intent },
      ]);
      if (data.newEdges?.length) {
        setEdges((prev) => {
          const seen = new Set(prev.map((e) => e.id));
          return [...data.newEdges.filter((e) => !seen.has(e.id)), ...prev];
        });
      }
      void refreshPages();
      if (voiceRef.current && data.action.spoken) speakNudge(data.action.spoken);
    } catch (err) {
      console.warn("[PaperWorkspace] analyze-ink failed:", (err as Error).message);
    } finally {
      inFlightRef.current = false;
      setAnalyzingBox(null);
    }
  }, [applyPageSnapshot, refreshPages]);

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
      const ov = overlayRef.current;
      const fc = flatRef.current;
      if (!ov || !fc) return;

      let source: CanvasImageSource;
      let srcW: number;
      let srcH: number;

      if (demoModeRef.current) {
        simDeskRef.current ??= new SimulatedDesk();
        simDeskRef.current.setSheetTag(activeTagRef.current);
        const deskCanvas = simDeskRef.current.render(t);
        const sc = simCanvasRef.current;
        if (sc) {
          if (sc.width !== SIM_W || sc.height !== SIM_H) {
            sc.width = SIM_W;
            sc.height = SIM_H;
          }
          sc.getContext("2d")!.drawImage(deskCanvas, 0, 0);
        }
        source = deskCanvas;
        srcW = SIM_W;
        srcH = SIM_H;
      } else {
        const v = videoRef.current;
        if (!v || v.readyState < 2 || !v.videoWidth) return;
        source = v;
        srcW = v.videoWidth;
        srcH = v.videoHeight;
      }
      const t0 = performance.now();

      const scale = Math.min(1, WORK_MAX / srcW);
      const ww = Math.round(srcW * scale);
      const wh = Math.round(srcH * scale);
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
        setAnnotations([]);
        pending = [];
      }

      const dpr = window.devicePixelRatio || 1;
      const octx = ov.getContext("2d")!;
      const quadOv = q.map((p) => ({ x: p.x * ov.width, y: p.y * ov.height })) as Quad;

      if (!flatToCam || !camToFlat) {
        flatToOvRef.current = null;
        drawCameraOverlay(octx, quadOv, null, fw, fh, dpr, [], true);
        return;
      }

      wctx.drawImage(source, 0, 0, ww, wh);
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
          const id = ++inkSeq.current;
          settledRef.current = [...settledRef.current, { box: r.settled.bbox, n: id }].slice(-MAX_SETTLED);
          // Snapshot clean flat pixels before drawFlatOverlay paints boxes onto fc.
          const snap = new ImageData(new Uint8ClampedArray(flatImg.data), flatImg.width, flatImg.height);
          void analyzeSettledInk(snap, r.settled.bbox, id);
        }
      }

      const hov = hoverRef.current;
      const hoverFlat = hov ? transformPoint(camToFlat, { x: hov.x * ww, y: hov.y * wh }) : null;
      drawFlatOverlay(fctx, pending, settledRef.current, hoverFlat);

      const toOv = mul3([ov.width / ww, 0, 0, 0, ov.height / wh, 0, 0, 0, 1], flatToCam);
      flatToOvRef.current = toOv;
      drawCameraOverlay(octx, quadOv, toOv, fw, fh, dpr, settledRef.current, annotationsRef.current.length === 0);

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
  }, [analyzeSettledInk]);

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
    setAnnotations([]);
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  };

  const toggleDemoMode = (next?: boolean) => {
    const enable = next ?? !demoMode;
    setDemoMode(enable);
    if (enable) {
      camGen.current++;
      stopCamera();
      setSheet("a4");
      setLandscape(false);
      setVideoAspect(SIM_W / SIM_H);
      setQuad(SIM_QUAD);
      setAnnounce("Simulated Desk Mode enabled");
    } else {
      void startCamera(deviceId || undefined);
      setAnnounce("Live camera mode enabled");
    }
  };

  const triggerDemoStroke = (preset: DemoStrokePreset) => {
    simDeskRef.current ??= new SimulatedDesk();
    demoHintRef.current = preset.text;
    simDeskRef.current.addStroke(preset, performance.now());
  };

  const clearDemoDesk = () => {
    demoHintRef.current = null;
    simDeskRef.current?.clearStrokes();
    resetInk();
  };

  const dismissAnnotation = (id: number) => {
    setAnnotations((prev) => prev.filter((a) => a.id !== id));
    settledRef.current = settledRef.current.filter((s) => s.n !== id);
  };

  const btn =
    "h-8 sm:h-7 shrink-0 rounded-md border border-line bg-panel px-2.5 text-xs font-medium transition-colors hover:bg-fg/5 disabled:opacity-40 aria-pressed:bg-fg aria-pressed:text-bg";
  const field = "h-8 sm:h-7 shrink-0 rounded-md border border-line bg-panel px-2 text-xs";

  return (
    <main className="flex min-h-dvh flex-col overflow-x-hidden">
      <header className="flex min-h-12 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-2 sm:px-4">
        <div className="flex items-center gap-2.5">
          <span className="text-sm font-semibold tracking-tight">Folio</span>
          <button
            type="button"
            className="flex h-7 items-center gap-1.5 rounded border border-line bg-panel px-2 font-mono text-[11px] hover:bg-fg/5 sm:h-6"
            onClick={() => setMemoryOpen((o) => !o)}
          >
            <span className="font-semibold">{activeTag}</span>
            <span className="text-muted">·</span>
            <span className="text-muted">Memory{edges.length > 0 ? ` (${edges.length})` : ""}</span>
          </button>
        </div>
        <div className="no-scrollbar flex w-full items-center gap-1.5 overflow-x-auto pb-0.5 sm:w-auto sm:flex-wrap sm:justify-end sm:overflow-visible sm:pb-0">
          {devices.length > 1 && (
            <select
              aria-label="Camera"
              className={`${field} max-w-36 sm:max-w-44`}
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
          <button
            type="button"
            className={btn}
            aria-pressed={voice}
            onClick={() => {
              setVoice((v) => {
                if (v && typeof window !== "undefined" && "speechSynthesis" in window) {
                  window.speechSynthesis.cancel();
                }
                return !v;
              });
            }}
          >
            Voice
          </button>
          <button
            type="button"
            className={btn}
            aria-pressed={demoMode}
            onClick={() => toggleDemoMode()}
          >
            Demo Desk
          </button>
          <button
            type="button"
            className={btn}
            onClick={() => setBenchmarkOpen(true)}
          >
            Metrics
          </button>
          <span className="mx-0.5 hidden h-4 w-px bg-line sm:inline-block" />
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
        <section className="flex min-w-0 flex-col gap-3 border-b border-line p-3 sm:p-4 lg:border-b-0 lg:border-r">
          <div
            ref={stageRef}
            className={`relative w-full overflow-hidden rounded-lg border border-line bg-black ${
              placing !== null || demoMode ? "cursor-crosshair" : ""
            } ${demoMode ? "touch-none select-none" : ""}`}
            style={{ aspectRatio: videoAspect }}
            onClick={onStageClick}
            onPointerDown={(e) => {
              if (!demoMode || placing !== null || e.button !== 0) return;
              if ((e.target as HTMLElement).closest("button")) return;
              simDeskRef.current ??= new SimulatedDesk();
              if (simDeskRef.current.beginFreehand(toNorm(e))) {
                demoHintRef.current = null;
                drawingDemoRef.current = true;
                e.currentTarget.setPointerCapture(e.pointerId);
              }
            }}
            onPointerMove={(e) => {
              const p = toNorm(e);
              hoverRef.current = p;
              if (drawingDemoRef.current) simDeskRef.current?.extendFreehand(p);
            }}
            onPointerUp={() => {
              if (!drawingDemoRef.current) return;
              drawingDemoRef.current = false;
              simDeskRef.current?.endFreehand();
            }}
            onPointerCancel={() => {
              drawingDemoRef.current = false;
              simDeskRef.current?.endFreehand();
            }}
            onPointerLeave={() => (hoverRef.current = null)}
          >
            <video
              ref={videoRef}
              className={`absolute inset-0 h-full w-full object-fill ${demoMode ? "hidden" : ""}`}
              playsInline
              muted
              onLoadedMetadata={(e) => {
                const v = e.currentTarget;
                if (!demoMode && v.videoWidth && v.videoHeight) setVideoAspect(v.videoWidth / v.videoHeight);
              }}
            />
            {demoMode && <canvas ref={simCanvasRef} className="absolute inset-0 h-full w-full object-fill" />}
            <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full" />
            <ArOverlayLayer
              flatToOvRef={flatToOvRef}
              flatSize={flat}
              overlaySize={overlaySize}
              annotations={annotations}
              analyzingBox={analyzingBox}
            />

            {quad.map((p, i) => (
              <button
                key={i}
                type="button"
                aria-label={`${CORNERS[i]} corner handle. Use arrow keys to move, Shift for larger steps.`}
                className={`group absolute -translate-x-1/2 -translate-y-1/2 touch-none select-none rounded-full p-3 outline-none sm:p-2 ${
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

            {!demoMode && cam.state !== "live" && (
              <div className="absolute inset-0 grid place-items-center bg-black/80 p-6 text-center text-sm text-white">
                <div className="flex max-w-xs flex-col items-center gap-3">
                  {cam.state === "starting" && <p className="text-white/70">Waiting for camera…</p>}
                  {cam.state === "denied" && (
                    <p>Camera access is blocked. Allow it from the address bar, or test without a camera.</p>
                  )}
                  {cam.state === "error" && <p>{cam.msg}</p>}
                  <div className="flex items-center gap-2">
                    {cam.state !== "starting" && (
                      <button
                        type="button"
                        className="h-7 rounded-md border border-white/30 px-3 text-xs hover:bg-white/10"
                        onClick={() => startCamera(deviceId || undefined)}
                      >
                        Retry
                      </button>
                    )}
                    <button
                      type="button"
                      className="h-7 rounded-md bg-white px-3 text-xs font-medium text-black hover:bg-white/90"
                      onClick={() => toggleDemoMode(true)}
                    >
                      Simulated Desk Mode
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>

          {demoMode && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-line bg-panel px-3 py-2">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-muted">
                  Simulated ink:
                </span>
                {DEMO_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    title={preset.hint}
                    onClick={() => triggerDemoStroke(preset)}
                    className="h-8 rounded border border-line bg-bg px-2.5 font-mono text-[11px] active:bg-fg active:text-bg hover:border-fg sm:h-7"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={clearDemoDesk}
                className="h-8 rounded border border-line px-2.5 font-mono text-[11px] text-muted hover:text-fg sm:h-7"
              >
                Clear sheet
              </button>
            </div>
          )}

          <p className="text-xs text-muted">
            {placing !== null ? (
              <>
                Tap the <span className="text-fg">{CORNERS[placing].toLowerCase()}</span> corner of the sheet. Esc
                cancels.
              </>
            ) : !convex ? (
              <span className="text-fg">Corners are crossed or collinear — drag them back into a clockwise quad.</span>
            ) : demoMode ? (
              <>
                Draw directly on the tilted notebook with your mouse/stylus or click a preset above. Pause 1.5s to
                trigger OCR + AR projection.
              </>
            ) : (
              <>
                Write on <span className="font-mono text-fg">{activeTag}</span> and pause 1.5s. End with{" "}
                <span className="font-mono text-fg">?</span> for a hint, <span className="font-mono text-fg">~</span>{" "}
                to simulate, or write <span className="font-mono text-fg">#P2</span> to switch sheets.
              </>
            )}
          </p>
        </section>

        <aside className="flex flex-col gap-5 p-3 sm:p-4">
          <figure className="flex flex-col gap-2">
            <div
              className="relative mx-auto w-full overflow-hidden rounded-md border border-line bg-white"
              style={{ aspectRatio: `${flat.w} / ${flat.h}`, maxWidth: landscape ? undefined : 320 }}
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
              ["warp", `${stats.warpMs.toFixed(1)}ms`],
              ["ink", analyzingBox ? "reading" : stats.ink],
              ["settle", stats.ink === "pending" ? `${(stats.stableMs / 1000).toFixed(1)}s` : "—"],
              ["marks", `${stats.settled}`],
              ["active", `${annotations.length}`],
            ].map(([k, v], i) => (
              <div key={k} className={`flex flex-col gap-0.5 py-2 ${i % 3 ? "pl-3" : ""} ${i < 3 ? "border-b border-line" : ""}`}>
                <dt className="text-muted">{k}</dt>
                <dd className="tabular-nums">{v}</dd>
              </div>
            ))}
          </dl>

          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between font-mono text-[11px] text-muted">
              <span>projected actions</span>
              {annotations.length > 0 && (
                <button type="button" className="hover:text-fg" onClick={resetInk}>
                  clear
                </button>
              )}
            </div>

            {annotations.length === 0 ? (
              <p className="rounded-md border border-dashed border-line px-3 py-4 text-xs text-muted">
                Settled ink crops will be read via Gemini Flash and projected onto the paper margin.
              </p>
            ) : (
              <ul className="flex flex-col gap-2">
                {[...annotations].reverse().map((ann) => (
                  <li key={ann.id} className="rounded-md border border-line bg-panel p-2.5 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[10px] uppercase tracking-wider text-muted">
                        {ann.restored ? "PAST" : "NEW"} · #{ann.id} · {ann.action.intent.replace("_", " ")}
                      </span>
                      <div className="flex items-center gap-2 font-mono text-[10px] text-muted">
                        <span>{ann.action.latencyMs}ms</span>
                        <button
                          type="button"
                          className="hover:text-fg"
                          aria-label="Speak note"
                          onClick={() => speakNudge(ann.action.spoken)}
                        >
                          speak
                        </button>
                        <button
                          type="button"
                          className="hover:text-fg"
                          aria-label="Dismiss annotation"
                          onClick={() => dismissAnnotation(ann.id)}
                        >
                          ×
                        </button>
                      </div>
                    </div>
                    <p className="mt-1 font-medium text-fg">{ann.action.title}</p>
                    <p className="mt-0.5 text-muted">{ann.action.body}</p>
                    <p className="mt-1.5 truncate font-mono text-[10px] text-muted">
                      “{ann.ocr.transcription}” · {ann.action.source.replace("_", " ")}
                    </p>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <details className="border-t border-line pt-3">
            <summary className="cursor-pointer font-mono text-[11px] text-muted hover:text-fg">
              H · camera → sheet
            </summary>
            {H ? (
              <div className="mt-2 grid grid-cols-3 gap-x-3 gap-y-1 font-mono text-[11px] tabular-nums">
                {H.map((v, i) => (
                  <span key={i} className="truncate text-right">
                    {Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(2) : v.toFixed(4)}
                  </span>
                ))}
              </div>
            ) : (
              <p className="mt-2 font-mono text-[11px] text-muted">no valid solution</p>
            )}
          </details>
        </aside>
      </div>

      <MemorySidebar
        open={memoryOpen}
        onClose={() => setMemoryOpen(false)}
        activeTag={activeTag}
        pages={pages}
        edges={edges}
        backend={memoryBackend}
        switching={switchingSheet}
        onSwitchSheet={switchSheet}
      />

      <BenchmarkModal
        open={benchmarkOpen}
        onClose={() => setBenchmarkOpen(false)}
        sessionMetrics={sessionMetrics}
      />

      <div aria-live="polite" className="sr-only">
        {announce}
      </div>
    </main>
  );
}
