# Folio

Folio turns any ordinary sheet of physical paper into a spatially tracked, lifelong learning companion in the browser.

## Features

- **Pure-TypeScript Spatial Core (`src/lib/vision/homography.ts`, `inkDiff.ts`)**: Normalized 8×8 Gaussian elimination 3×3 homography solver, analytical inversion, inverse-mapped bilinear canvas warping, lighting-invariant ink diffing, hand-occlusion detection, and a 1.5s settle stabilizer (zero OpenCV).
- **Ink-to-Action Pipeline (`/api/analyze-ink`, `ArOverlayLayer.tsx`)**: Crops settled ink patches, reads handwriting with Gemini 2.5 Flash, classifies pedagogical intent (`socratic_hint`, `live_simulation`, `memory_note`) via Adaption Labs SLM (with structured JSON fallback), projects animated margin cards and live simulations onto the tilted sheet via inverse homography, and speaks subtle nudges via Web Speech (`speechSynthesis`).
- **Lifelong Paper Memory (`supabase/schema.sql`, `/api/pages`, `MemorySidebar.tsx`)**: Supabase PostgreSQL + `pgvector` schema for physical sheet tags (`#P1`, `#P2`), ink history, semantic search, and cross-sheet concept graphs (with an automatic local in-memory fallback when env vars are unset).
- **Simulated Desk Mode & Evaluation (`simulatedDesk.ts`, `BenchmarkModal.tsx`)**: Zero-camera mode rendering a perspective-tilted ruled notebook with 1-click handwritten stroke presets, plus an evaluation modal comparing Base 3B vs Adaption-tuned SLM latency and accuracy.

## Getting Started

```bash
npm install
cp .env.example .env.local   # Optional: add GEMINI_API_KEY, ADAPTION_API_URL, SUPABASE_URL
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Without a webcam, click **Demo Desk** (or **Simulated Desk Mode**) to test the full homography, ink-diff, AR projection, and paper-memory loop in 1 click.

## Supabase Setup (Optional)

Run [supabase/schema.sql](supabase/schema.sql) in your Supabase SQL Editor and set `SUPABASE_URL` and `SUPABASE_SERVICE_ROLE_KEY` in `.env.local`.

## Scripts

```bash
npm run dev        # Start Next.js dev server
npm run build      # Production build
npm run typecheck  # TypeScript check
npm test           # Run Vitest unit tests
```
