import { beforeEach, describe, expect, it } from "vitest";
import type { PedagogicalAction } from "@/lib/ai/adaptionClient";
import {
  claimOrGetPage,
  extractPageTag,
  listPages,
  logInkEvent,
  normalizePageTag,
  resetMemoryStore,
  searchSimilarInk,
} from "./supabase";

const sampleAction = (title: string, concepts: string[]): PedagogicalAction => ({
  intent: "memory_note",
  title,
  body: `Summary of ${title}`,
  spoken: title,
  concepts,
  source: "local_fallback",
  latencyMs: 12,
});

describe("supabase paper memory (local fallback)", () => {
  beforeEach(() => {
    delete process.env.SUPABASE_URL;
    delete process.env.SUPABASE_SERVICE_ROLE_KEY;
    delete process.env.NEXT_PUBLIC_SUPABASE_URL;
    delete process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
    delete process.env.GEMINI_API_KEY;
    resetMemoryStore();
  });

  it("extracts and normalizes drawn page tags", () => {
    expect(extractPageTag("Notes on #p2 calculus")).toBe("#P2");
    expect(extractPageTag("plain equation")).toBeNull();
    expect(normalizePageTag("p14")).toBe("#P14");
    expect(normalizePageTag("invalid")).toBe("#P1");
  });

  it("persists ink across sheet switches, links concepts, and searches semantically", async () => {
    await claimOrGetPage("#P1", "Calculus Ch.2");
    await logInkEvent({
      pageTag: "#P1",
      box: { x: 20, y: 30, w: 80, h: 25, pixels: 120 },
      transcription: "d/dx sin(x^2) = 2x cos(x^2)",
      subject: "calculus",
      action: sampleAction("Chain rule", ["calculus", "chain rule"]),
    });

    await claimOrGetPage("#P2", "Physics Waves");
    const logged2 = await logInkEvent({
      pageTag: "#P2",
      box: { x: 40, y: 90, w: 110, h: 30, pixels: 180 },
      transcription: "d/dt sin(wt) = w cos(wt) chain rule",
      subject: "physics",
      action: sampleAction("Harmonic derivative", ["waves", "chain rule"]),
    });

    expect(logged2.newEdges.length).toBeGreaterThan(0);
    expect(logged2.newEdges[0].concept).toBe("chain rule");

    // Returning to #P1 restores its past ink and displays the new link to #P2
    const restored = await claimOrGetPage("#P1");
    expect(restored.events).toHaveLength(1);
    expect(restored.events[0].transcription).toContain("sin(x^2)");
    expect(restored.edges.some((e) => e.targetPageTag === "#P2" || e.sourcePageTag === "#P2")).toBe(true);

    const { pages } = await listPages();
    expect(pages).toHaveLength(2);

    const matches = await searchSimilarInk("chain rule derivative sin");
    expect(matches.length).toBeGreaterThanOrEqual(2);
    expect(matches[0].similarity).toBeGreaterThan(0.35);
  });
});
