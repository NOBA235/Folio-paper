import { describe, expect, it } from "vitest";
import { normalizeAction, reasonPedagogy } from "./adaptionClient";

describe("adaptionClient", () => {
  it("normalizes strict PedagogicalAction JSON and honors gesture overrides", () => {
    const action = normalizeAction(
      {
        intent: "memory_note",
        title: "Wave equation",
        body: "Oscillating wave.",
        spoken: "Projecting wave.",
        concepts: ["waves", "sine"],
      },
      { transcription: "y = sin(2x) ~", subject: "physics", gesture: "~" },
      "adaption",
      42,
    )!;
    expect(action.intent).toBe("live_simulation");
    expect(action.simulation?.kind).toBe("sine_wave");
    expect(action.source).toBe("adaption");
    expect(action.latencyMs).toBe(42);
  });

  it("falls back cleanly when ADAPTION_API_URL and GEMINI_API_KEY are unset", async () => {
    const prevAdaption = process.env.ADAPTION_API_URL;
    const prevGemini = process.env.GEMINI_API_KEY;
    delete process.env.ADAPTION_API_URL;
    delete process.env.GEMINI_API_KEY;
    try {
      const hint = await reasonPedagogy({
        transcription: "d/dx [sin(x^2)] = ?",
        subject: "calculus",
        gesture: "?",
      });
      expect(hint.intent).toBe("socratic_hint");
      expect(hint.source).toBe("local_fallback");

      const sim = await reasonPedagogy({
        transcription: "F = -kx ~",
        subject: "physics",
        gesture: "~",
      });
      expect(sim.intent).toBe("live_simulation");
      expect(sim.simulation?.kind).toBe("spring");
    } finally {
      if (prevAdaption !== undefined) process.env.ADAPTION_API_URL = prevAdaption;
      if (prevGemini !== undefined) process.env.GEMINI_API_KEY = prevGemini;
    }
  });
});
