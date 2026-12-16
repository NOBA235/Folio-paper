import type { GestureTag } from "@/lib/vision/gestureDetect";

export interface OcrResult {
  transcription: string;
  detectedSymbol: GestureTag | null;
  subject: string;
  confidence: number;
  mocked: boolean;
  latencyMs: number;
}

const GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models";
const DEFAULT_MODELS = ["gemini-flash-lite-latest", "gemini-3-flash-preview"];

function geminiModels(): string[] {
  const custom = process.env.GEMINI_MODEL?.trim();
  return custom ? [custom, ...DEFAULT_MODELS.filter((m) => m !== custom)] : DEFAULT_MODELS;
}

const OCR_PROMPT = [
  "You are reading a tight crop of fresh handwritten ink from a physical sheet of paper.",
  "Transcribe the handwriting, math equation, or diagram label verbatim.",
  "Also check if the user drew a trailing '?' (asking for a hint) or '~' (asking to animate/simulate).",
  'Return strict JSON with keys: {"transcription": string, "detectedSymbol": "?" | "~" | null, "subject": string, "confidence": number}.',
  "Keep subject to 1-2 lowercase words (e.g. calculus, physics, circuits, geometry, notes).",
].join(" ");

export async function readHandwriting(
  imageBase64: string,
  mimeType = "image/png",
  gestureHint: GestureTag | null = null,
  demoTextHint?: string | null,
): Promise<OcrResult> {
  const t0 = performance.now();
  const apiKey = process.env.GEMINI_API_KEY;

  if (!apiKey) {
    return mockOcr(gestureHint, performance.now() - t0, demoTextHint);
  }

  const cleanBase64 = imageBase64.replace(/^data:image\/\w+;base64,/, "");

  for (const model of geminiModels()) {
    try {
      const res = await fetch(`${GEMINI_BASE}/${model}:generateContent?key=${encodeURIComponent(apiKey)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(12000),
        body: JSON.stringify({
          contents: [
            {
              parts: [
                { text: OCR_PROMPT },
                { inline_data: { mime_type: mimeType, data: cleanBase64 } },
              ],
            },
          ],
          generationConfig: {
            temperature: 0.1,
            responseMimeType: "application/json",
          },
        }),
      });

      if (!res.ok) {
        const errText = await res.text().catch(() => "");
        console.warn(`[visionClient] ${model} HTTP ${res.status}: ${errText.slice(0, 120)}`);
        continue;
      }

      const json = (await res.json()) as {
        candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
      };
      const raw = json.candidates?.[0]?.content?.parts?.[0]?.text ?? "";
      const parsed = safeJson(raw);
      const sym = parsed?.detectedSymbol === "?" || parsed?.detectedSymbol === "~" ? parsed.detectedSymbol : gestureHint;

      return {
        transcription: typeof parsed?.transcription === "string" ? parsed.transcription.trim() : raw.trim(),
        detectedSymbol: sym,
        subject: typeof parsed?.subject === "string" ? parsed.subject.toLowerCase() : "notes",
        confidence: typeof parsed?.confidence === "number" ? clamp01(parsed.confidence) : 0.85,
        mocked: false,
        latencyMs: Math.round(performance.now() - t0),
      };
    } catch (err) {
      console.warn(`[visionClient] ${model} failed:`, (err as Error).message);
    }
  }

  return mockOcr(gestureHint, performance.now() - t0, demoTextHint);
}

function mockOcr(gestureHint: GestureTag | null, elapsed: number, demoTextHint?: string | null): OcrResult {
  const hinted = demoTextHint?.trim();
  const transcription =
    hinted ||
    (gestureHint === "~"
      ? "y = A sin(ωx + φ) ~"
      : gestureHint === "?"
        ? "d/dx [sin(x^2)] = ?"
        : "F = -kx (Hooke's law)");
  const sym: GestureTag | null = transcription.endsWith("~")
    ? "~"
    : transcription.endsWith("?")
      ? "?"
      : gestureHint;
  const subject = /sin|wave|ω/i.test(transcription)
    ? "waves"
    : /d\/dx|deriv/i.test(transcription)
      ? "calculus"
      : /kx|spring/i.test(transcription)
        ? "physics"
        : "notes";
  return {
    transcription,
    detectedSymbol: sym,
    subject,
    confidence: 0.72,
    mocked: true,
    latencyMs: Math.round(elapsed),
  };
}

function safeJson(text: string): Record<string, unknown> | null {
  try {
    const cleaned = text.replace(/^```json\s*/i, "").replace(/```$/i, "").trim();
    return JSON.parse(cleaned) as Record<string, unknown>;
  } catch {
    return null;
  }
}

function clamp01(v: number) {
  return Math.min(1, Math.max(0, v));
}
