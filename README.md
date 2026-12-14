# Folio

Folio turns any ordinary sheet of physical paper into a spatially tracked workspace in the browser.

## Current Milestone: Spatial Core

- **Pure-TypeScript Planar Homography (`src/lib/vision/homography.ts`)**: 4-point 3×3 homography solver using normalized 8×8 Gaussian elimination with partial pivoting, analytical 3×3 inversion, local Jacobian affine approximation, and inverse-mapped bilinear canvas warping (no OpenCV).
- **Lighting-Invariant Ink Diffing (`src/lib/vision/inkDiff.ts`)**: Local paper-white normalization, 1px jitter-tolerant baseline erosion, local-contrast shadow rejection, cell-based stroke clustering, hand-occlusion detection, and a 1.5s settle stabilizer.
- **Interactive Paper Workspace (`src/components/PaperWorkspace.tsx`)**: Live `getUserMedia` camera feed, four draggable/keyboard-nudgeable corner handles persisted in `localStorage`, split flat-sheet preview, and inverse-warped AR plane overlay.

## Getting Started

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser (camera access requires `localhost` or HTTPS).

## Scripts

```bash
npm run dev        # Start Next.js dev server
npm run build      # Production build
npm run typecheck  # TypeScript check
npm test           # Run Vitest unit tests
```
