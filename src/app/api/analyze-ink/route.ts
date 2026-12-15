import { NextResponse } from "next/server";
import { readHandwriting, type OcrResult } from "@/lib/ai/visionClient";
import { reasonPedagogy, type PedagogicalAction } from "@/lib/ai/adaptionClient";
import {
  claimOrGetPage,
  extractPageTag,
  logInkEvent,
  type ConceptEdgeRecord,
  type PageSnapshot,
} from "@/lib/db/supabase";
import { resolveGestureTag, type GestureTag } from "@/lib/vision/gestureDetect";
import type { Box } from "@/lib/vision/inkDiff";

export interface AnalyzeInkRequest {
  imageBase64: string;
  mimeType?: string;
  box: Box;
  sheetSize: { w: number; h: number };
  gestureHint?: GestureTag | null;
  demoTextHint?: string | null;
  recentContext?: string[];
  pageTag?: string;
}

export interface AnalyzeInkResponse {
  ocr: OcrResult;
  action: PedagogicalAction;
  gesture: GestureTag | null;
  detectedPageTag: string | null;
  switchedPage: PageSnapshot | null;
  newEdges: ConceptEdgeRecord[];
  totalMs: number;
}

export async function POST(req: Request) {
  const t0 = performance.now();
  let body: AnalyzeInkRequest;
  try {
    body = (await req.json()) as AnalyzeInkRequest;
  } catch {
    return NextResponse.json({ error: "Invalid JSON body" }, { status: 400 });
  }

  if (!body?.imageBase64 || typeof body.imageBase64 !== "string") {
    return NextResponse.json({ error: "imageBase64 is required" }, { status: 400 });
  }

  const hint: GestureTag | null = body.gestureHint === "?" || body.gestureHint === "~" ? body.gestureHint : null;
  const demoHint = typeof body.demoTextHint === "string" ? body.demoTextHint.slice(0, 120) : null;
  const ocr = await readHandwriting(body.imageBase64, body.mimeType ?? "image/png", hint, demoHint);
  const gesture = resolveGestureTag(ocr.transcription, ocr.detectedSymbol ?? hint);
  const detectedPageTag = extractPageTag(ocr.transcription);

  // If the user drew a standalone page tag (e.g. "#P2"), switch/restore that physical sheet.
  const stripped = ocr.transcription.replace(/#[A-Za-z]\d{1,3}\b/g, "").trim();
  if (detectedPageTag && stripped.length <= 6) {
    const switchedPage = await claimOrGetPage(detectedPageTag);
    const action: PedagogicalAction = {
      intent: "memory_note",
      title: `Sheet ${detectedPageTag}`,
      body: switchedPage.events.length
        ? `Restored ${switchedPage.events.length} past note${switchedPage.events.length === 1 ? "" : "s"} on ${detectedPageTag}.`
        : `Claimed new physical sheet ${detectedPageTag}.`,
      spoken: switchedPage.events.length
        ? `Switched to sheet ${detectedPageTag.slice(1)}. Restored ${switchedPage.events.length} notes.`
        : `Claimed sheet ${detectedPageTag.slice(1)}.`,
      concepts: [detectedPageTag],
      source: "local_fallback",
      latencyMs: 0,
    };

    return NextResponse.json({
      ocr,
      action,
      gesture: null,
      detectedPageTag,
      switchedPage,
      newEdges: [],
      totalMs: Math.round(performance.now() - t0),
    } satisfies AnalyzeInkResponse);
  }

  const action = await reasonPedagogy({
    transcription: ocr.transcription,
    subject: ocr.subject,
    gesture,
    recentContext: Array.isArray(body.recentContext) ? body.recentContext.slice(-6) : undefined,
  });

  let newEdges: ConceptEdgeRecord[] = [];
  const activeTag = detectedPageTag ?? body.pageTag;
  if (activeTag) {
    const logged = await logInkEvent({
      pageTag: activeTag,
      box: {
        x: body.box?.x ?? 0,
        y: body.box?.y ?? 0,
        w: body.box?.w ?? 0,
        h: body.box?.h ?? 0,
        pixels: body.box?.pixels ?? 0,
      },
      transcription: ocr.transcription,
      subject: ocr.subject,
      action,
    });
    newEdges = logged.newEdges;
  }

  const payload: AnalyzeInkResponse = {
    ocr,
    action,
    gesture,
    detectedPageTag,
    switchedPage: null,
    newEdges,
    totalMs: Math.round(performance.now() - t0),
  };

  return NextResponse.json(payload);
}
