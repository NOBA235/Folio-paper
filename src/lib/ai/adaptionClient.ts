import type { GestureTag } from "@/lib/vision/gestureDetect";

export type ActionIntent = "socratic_hint" | "live_simulation" | "memory_note";
export type SimKind = "sine_wave" | "parabola" | "vector_field" | "spring" | "orbit";

export interface SimulationSpec {
  kind: SimKind;
  params: Record<string, number>;
  caption: string;
}

export interface PedagogicalAction {
  intent: ActionIntent;
  title: string;
  body: string;
  spoken: string;
  concepts: string[];
  simulation?: SimulationSpec;
  source: "adaption" | "gemini_fallback" | "local_fallback";
  latencyMs: number;
}

export interface ReasonInput {
  transcription: string;
  subject: string;
  gesture: GestureTag | null;
  recentContext?: string[];
}

const VALID_INTENTS: ReadonlySet<ActionIntent> = new Set([
  "socratic_hint",
  "live_simulation",
  "memory_note",
]);

const VALID_SIMS: ReadonlySet<SimKind> = new Set([
  "sine_wave",
  "parabola",
  "vector_field",
  "spring",
  "orbit",
]);

const SYSTEM_PROMPT = [
  "You are Folio's pedagogical reasoning engine running beside a student's physical notebook.",
  "Given newly written ink, classify intent into one of:",
  "- socratic_hint: user is stuck, wrote '?', or wrote an incomplete step. Give a crisp 1-sentence Socratic nudge without spoiling the final answer.",
  "- live_simulation: user drew '~' or wrote a dynamic equation/system (wave, parabola/derivative, spring, orbit, vector field). Include a simulation spec.",
  "- memory_note: factual definition, formula, or concept note worth indexing in lifelong memory.",
  "Respond with STRICT JSON only:",
  '{"intent":"socratic_hint"|"live_simulation"|"memory_note","title":string(<=32 chars),"body":string(<=120 chars),"spoken":string(<=90 chars),"concepts":string[](1-3 items),"simulation"?:{"kind":"sine_wave"|"parabola"|"vector_field"|"spring"|"orbit","params":Record<string,number>,"caption":string}}',
].join("\n");

export async function reasonPedagogy(input: ReasonInput): Promise<PedagogicalAction> {
  const t0 = performance.now();
  const userPrompt = buildUserPrompt(input);

  const adaptionUrl = process.env.ADAPTION_API_URL;
  if (adaptionUrl) {
    try {
      const raw = await callAdaptionEndpoint(adaptionUrl, userPrompt);
      const parsed = normalizeAction(raw, input, "adaption", performance.now() - t0);
      if (parsed) return parsed;
    } catch (err) {
      console.warn("[adaptionClient] Adaption endpoint failed, falling back:", (err as Error).message);
    }
  }

  const geminiKey = process.env.GEMINI_API_KEY;
  if (geminiKey) {
    try {
      const raw = await callGeminiFallback(geminiKey, userPrompt);
      const parsed = normalizeAction(raw, input, "gemini_fallback", performance.now() - t0);
      if (parsed) return parsed;
    } catch (err) {
      console.warn("[adaptionClient] Gemini fallback failed, using local heuristic:", (err as Error).message);
    }
  }

  return localFallback(input, performance.now() - t0);
}

function buildUserPrompt(input: ReasonInput): string {
  const lines = [
    `Ink: ${input.transcription || "(unrecognized mark)"}`,
    `Subject: ${input.subject}`,
    `Gesture trigger: ${input.gesture ?? "none"}`,
  ];
  if (input.recentContext?.length) {
    lines.push(`Recent page notes: ${input.recentContext.slice(-4).join(" | ")}`);
  }
  return lines.join("\n");
}

async function callAdaptionEndpoint(url: string, userPrompt: string): Promise<Record<string, unknown> | null> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (process.env.ADAPTION_API_KEY) {
    headers.Authorization = `Bearer ${process.env.ADAPTION_API_KEY}`;
  }
  const res = await fetch(url, {
    method: "POST",
    headers,
    body: JSON.stringify({
      model: process.env.ADAPTION_MODEL ?? "adaption-folio-3b",
      temperature: 0.2,
      response_format: { type: "json_object" },
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: userPrompt },
      ],
    }),
  });
  if (!res.ok) throw new Error(`Adaption HTTP ${res.status}`);
  const data = (await res.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
    intent?: string;
  };
  // Supports both OpenAI-compatible chat completions and direct JSON action endpoints.
  if (data.intent) return data as unknown as Record<string, unknown>;
  const content = data.choices?.[0]?.message?.content ?? "";
  return parseJsonObject(content);
}

async function callGeminiFallback(apiKey: string, userPrompt: string): Promise<Record<string, unknown> | null> {
  const custom = process.env.GEMINI_MODEL?.trim();
  const models = custom
    ? [custom, "gemini-flash-lite-latest", "gemini-3-flash-preview"]
    : ["gemini-flash-lite-latest", "gemini-3-flash-preview"];

  for (const model of models) {
    try {
      const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`;
      const res = await fetch(`${endpoint}?key=${encodeURIComponent(apiKey)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: AbortSignal.timeout(12000),
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: SYSTEM_PROMPT }] },
          contents: [{ parts: [{ text: userPrompt }] }],
          generationConfig: {
            temperature: 0.2,
            responseMimeType: "application/json",
          },
        }),
      });
      if (!res.ok) continue;
      const json = (await res.json()) as {
        candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
      };
      const text = json.candidates?.[0]?.content?.parts?.[0]?.text ?? "";
      const parsed = parseJsonObject(text);
      if (parsed) return parsed;
    } catch {
      // Try next fallback model
    }
  }
  return null;
}

export function normalizeAction(
  raw: Record<string, unknown> | null,
  input: ReasonInput,
  source: PedagogicalAction["source"],
  elapsed: number,
): PedagogicalAction | null {
  if (!raw) return null;
  let intent: ActionIntent = VALID_INTENTS.has(raw.intent as ActionIntent)
    ? (raw.intent as ActionIntent)
    : inferIntent(input);

  // Explicit gesture tags override ambiguous model classifications.
  if (input.gesture === "~") intent = "live_simulation";
  else if (input.gesture === "?" && intent === "memory_note") intent = "socratic_hint";

  const title = asShortString(raw.title, 44) || defaultTitle(intent);
  const body = asShortString(raw.body, 180) || input.transcription;
  const spoken = asShortString(raw.spoken, 120) || body;
  const concepts = Array.isArray(raw.concepts)
    ? raw.concepts.filter((c): c is string => typeof c === "string" && c.trim().length > 0).slice(0, 4)
    : [input.subject];

  let simulation: SimulationSpec | undefined;
  if (intent === "live_simulation") {
    const s = raw.simulation as Record<string, unknown> | undefined;
    const kind: SimKind = VALID_SIMS.has(s?.kind as SimKind) ? (s!.kind as SimKind) : inferSimKind(input.transcription);
    const params: Record<string, number> = {};
    if (s?.params && typeof s.params === "object") {
      for (const [k, v] of Object.entries(s.params as Record<string, unknown>)) {
        if (typeof v === "number" && Number.isFinite(v)) params[k] = v;
      }
    }
    simulation = {
      kind,
      params,
      caption: asShortString(s?.caption, 60) || input.transcription.replace(/[~?]+$/, "").trim(),
    };
  }

  return {
    intent,
    title,
    body,
    spoken,
    concepts: concepts.length ? concepts : [input.subject],
    simulation,
    source,
    latencyMs: Math.round(elapsed),
  };
}

function localFallback(input: ReasonInput, elapsed: number): PedagogicalAction {
  const intent = inferIntent(input);
  const clean = input.transcription.replace(/[~?]+$/, "").trim();

  if (intent === "live_simulation") {
    const kind = inferSimKind(clean);
    return {
      intent,
      title: `Live ${kind.replace("_", " ")}`,
      body: `Animating ${clean || input.subject} directly on the sheet margin.`,
      spoken: `Projecting a live ${kind.replace("_", " ")} beside your equation.`,
      concepts: [input.subject, kind.replace("_", " ")],
      simulation: {
        kind,
        params: defaultSimParams(kind),
        caption: clean || kind.replace("_", " "),
      },
      source: "local_fallback",
      latencyMs: Math.round(elapsed),
    };
  }

  if (intent === "socratic_hint") {
    const isDeriv = /d\/dx|deriv|'|sin\(|cos\(/i.test(clean);
    const body = isDeriv
      ? "Identify the outer and inner functions first—what is the derivative of the inner term?"
      : "Break this step into what is given and what changes when you vary one term.";
    return {
      intent,
      title: isDeriv ? "Chain rule nudge" : "Next step check",
      body,
      spoken: body,
      concepts: [input.subject, isDeriv ? "chain rule" : "problem solving"],
      source: "local_fallback",
      latencyMs: Math.round(elapsed),
    };
  }

  return {
    intent: "memory_note",
    title: clean.slice(0, 32) || "Indexed note",
    body: `Logged "${clean}" under ${input.subject} for cross-sheet recall.`,
    spoken: `Saved ${clean.slice(0, 48)} to page memory.`,
    concepts: [input.subject],
    source: "local_fallback",
    latencyMs: Math.round(elapsed),
  };
}

function inferIntent(input: ReasonInput): ActionIntent {
  if (input.gesture === "~") return "live_simulation";
  if (input.gesture === "?") return "socratic_hint";
  if (/\b(sin|cos|wave|spring|orbit|x\^2|parabola|vector)\b/i.test(input.transcription)) return "live_simulation";
  if (/\?\s*$|=\s*$/i.test(input.transcription)) return "socratic_hint";
  return "memory_note";
}

function inferSimKind(text: string): SimKind {
  if (/spring|hooke|kx|oscillat|harmonic/i.test(text)) return "spring";
  if (/orbit|gravity|planet|kepler|centripetal/i.test(text)) return "orbit";
  if (/vector|field|grad|curl|flux|∇/i.test(text)) return "vector_field";
  if (/x\^2|x²|parabola|quadratic|deriv|tangent/i.test(text)) return "parabola";
  return "sine_wave";
}

function defaultSimParams(kind: SimKind): Record<string, number> {
  switch (kind) {
    case "sine_wave":
      return { amplitude: 0.75, frequency: 2 };
    case "parabola":
      return { a: 1, b: 0 };
    case "spring":
      return { stiffness: 2.2, damping: 0.08 };
    case "orbit":
      return { eccentricity: 0.35, speed: 1.2 };
    case "vector_field":
      return { curl: 1 };
  }
}

function defaultTitle(intent: ActionIntent) {
  return intent === "socratic_hint" ? "Hint" : intent === "live_simulation" ? "Simulation" : "Memory note";
}

function asShortString(v: unknown, max: number): string {
  return typeof v === "string" ? v.trim().slice(0, max) : "";
}

function parseJsonObject(text: string): Record<string, unknown> | null {
  try {
    const cleaned = text.replace(/^```json\s*/i, "").replace(/```$/i, "").trim();
    const obj = JSON.parse(cleaned);
    return obj && typeof obj === "object" && !Array.isArray(obj) ? (obj as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}
