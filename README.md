# Folio

**Any ordinary sheet of physical paper, turned into a spatially tracked, lifelong learning companion.**

Millions of students learn best with pen and paper — better memory retention, zero screen distraction, and zero \$1,000 tablet barrier. Folio uses nothing more than a browser and a webcam (or zero-camera Simulated Desk Mode) to lock onto a tilted sheet of paper, detect fresh ink in real time, project Socratic hints and live animated simulations onto the paper margin, and index every sheet into a lifelong vector memory graph.

---

## Architecture

```mermaid
flowchart LR
  Cam["Webcam / Simulated Desk"] -->|"4-corner Quad"| H["Pure-TS 8×8 Homography<br/>(homography.ts)"]
  H -->|"Bilinear Flat Warp"| Diff["Lighting-Invariant Ink Diff<br/>& 1.5s Stabilizer (inkDiff.ts)"]
  Diff -->|"Settled Ink Crop + ?/~ Heuristic"| API["/api/analyze-ink"]
  API -->|"Handwriting OCR"| Gem["Gemini 2.5 Flash"]
  Gem -->|"PedagogicalAction JSON"| SLM["Adaption Labs 3B SLM<br/>(or JSON fallback)"]
  SLM -->|"Inverse H + Jacobian Affine"| AR["60fps AR Overlay & Voice<br/>(ArOverlayLayer.tsx)"]
  SLM -->|"768-dim Embeddings"| DB["Supabase PostgreSQL + pgvector<br/>(/api/pages, MemorySidebar.tsx)"]
```

---

## Key Technical Highlights (Zero OpenCV)

- **Pure-TypeScript Planar Homography (`src/lib/vision/homography.ts`)**: Normalized 4-point 8×8 Gaussian elimination with partial pivoting, analytical 3×3 matrix inversion, inverse-mapped bilinear canvas warping, and first-order Jacobian affine transforms (`affineAt`) so projected typography sits flush on tilted paper without per-pixel text warping.
- **Lighting-Invariant Ink Diffing (`src/lib/vision/inkDiff.ts`)**: Local block paper-white normalization cancels auto-exposure swings; 3×3 baseline min-erosion absorbs 1px camera jitter; local contrast gating rejects smooth shadows; cell-based clustering isolates fresh strokes; and `InkStabilizer` detects hand occlusion and fires once ink settles for 1.5s.
- **Ink-to-Action & Gesture Triggers (`gestureDetect.ts`, `/api/analyze-ink`, `ArOverlayLayer.tsx`)**: Pre-tags `?` (Socratic hint) and `~` (live animated simulation: `sine_wave`, `parabola`, `spring`, `orbit`, `vector_field`) before the VLM round-trip, projects results directly onto the paper margin via inverse homography, and speaks concise nudges via browser `speechSynthesis`.
- **Lifelong Paper Memory (`supabase/schema.sql`, `/api/pages`, `MemorySidebar.tsx`)**: Draw a sheet tag (`#P1`, `#P2`) or switch sheets in the drawer to restore past notes onto the physical page, highlight only newly added ink, search semantically via `pgvector`, and explore cross-sheet links in an interactive SVG Concept Graph.
- **Zero-Camera Simulated Desk Mode & SLM Benchmarks (`simulatedDesk.ts`, `BenchmarkModal.tsx`)**: Perspective-tilted ruled notebook rendered through the exact same homography + ink-diff + AR pipeline, with both freehand mouse/stylus drawing and 1-click presets, plus an evaluation modal comparing Base 3B vs Adaption-tuned 3B latency and accuracy.

---

## 60-Second Judge Demo (No Second Camera Needed)

1. Run `npm install && npm run dev` and open [http://localhost:3000](http://localhost:3000).
2. Click **Demo Desk** in the top bar (or **Simulated Desk Mode** if no webcam is attached).
3. Click **`d/dx sin(x²) = ?`** (or draw directly on the tilted notebook with your mouse) — wait 1.5s for the ink to settle, watch the **Socratic Hint** card warp onto the tilted margin, and listen to the spoken nudge.
4. Click **`y = A sin(ωx) ~`** — watch a **live 60fps sine wave** animate directly in perspective on the paper plane. Drag any corner handle (`TL/TR/BR/BL`) to see the homography and AR simulation track live.
5. Click **`Write #P2`** — Folio recognizes the drawn sheet tag, switches to `#P2`, and opens **Memory** in the header to inspect the **Concept Graph** linking sheets via vector similarity.
6. Click **Metrics** in the header to view Base 3B vs Adaption-tuned 3B evaluation benchmarks alongside live session latency.

---

## Setup & Environment

```bash
npm install
cp .env.example .env.local   # Optional: GEMINI_API_KEY, ADAPTION_API_URL, SUPABASE_URL
npm run dev
```

All features work out of the box with local fallbacks when API keys are unset. To enable persistent cloud vector memory, run [supabase/schema.sql](supabase/schema.sql) in Supabase SQL Editor and add `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` to `.env.local`.

## Scripts

```bash
npm run dev        # Next.js dev server
npm run build      # Production build
npm run typecheck  # TypeScript check
npm test           # Run 24 Vitest unit tests
```
