import type { PedagogicalAction } from "@/lib/ai/adaptionClient";
import type { Box } from "@/lib/vision/inkDiff";

export interface PageRecord {
  id: string;
  tag: string;
  title: string;
  fingerprint: string | null;
  createdAt: string;
  updatedAt: string;
  eventCount: number;
}

export interface InkEventRecord {
  id: string;
  pageId: string;
  pageTag: string;
  box: Box;
  transcription: string;
  subject: string;
  intent: PedagogicalAction["intent"];
  action: PedagogicalAction;
  concepts: string[];
  createdAt: string;
}

export interface ConceptEdgeRecord {
  id: string;
  sourcePageTag: string;
  targetPageTag: string;
  concept: string;
  similarity: number;
  createdAt: string;
}

export interface SimilarInkMatch {
  id: string;
  pageTag: string;
  transcription: string;
  subject: string;
  concepts: string[];
  similarity: number;
}

export interface PageSnapshot {
  page: PageRecord;
  events: InkEventRecord[];
  edges: ConceptEdgeRecord[];
  backend: "supabase" | "memory";
}

const EMBED_DIM = 768;
const TAG_RE = /#([A-Za-z]\d{1,3})\b/;

export function normalizePageTag(raw: string): string {
  const cleaned = raw.trim().toUpperCase().replace(/^#+/, "");
  if (!/^[A-Z]\d{1,3}$/.test(cleaned)) return "#P1";
  return `#${cleaned}`;
}

export function extractPageTag(text: string): string | null {
  const m = text.match(TAG_RE);
  return m ? `#${m[1].toUpperCase()}` : null;
}

function supabaseConfig() {
  const url = (process.env.SUPABASE_URL ?? process.env.NEXT_PUBLIC_SUPABASE_URL ?? "").replace(/\/$/, "");
  const key = process.env.SUPABASE_SERVICE_ROLE_KEY ?? process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY ?? "";
  return url && key ? { url, key } : null;
}

export function isSupabaseConfigured(): boolean {
  return supabaseConfig() !== null;
}

async function sbFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const cfg = supabaseConfig();
  if (!cfg) throw new Error("Supabase not configured");
  const res = await fetch(`${cfg.url}/rest/v1/${path}`, {
    ...init,
    headers: {
      apikey: cfg.key,
      Authorization: `Bearer ${cfg.key}`,
      "Content-Type": "application/json",
      ...(init.headers ?? {}),
    },
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`Supabase ${res.status}: ${body.slice(0, 180)}`);
  }
  const text = await res.text();
  return text ? (JSON.parse(text) as T) : (undefined as unknown as T);
}

/**
 * Generates a 768-dim embedding via Gemini gemini-embedding-001 when GEMINI_API_KEY
 * is set, falling back to a deterministic hashed token/trigram unit vector so
 * pgvector & local cosine search work identically without network keys.
 */
export async function embedText(text: string): Promise<number[]> {
  const apiKey = process.env.GEMINI_API_KEY;
  if (apiKey && text.trim()) {
    try {
      const res = await fetch(
        `https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key=${encodeURIComponent(apiKey)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: AbortSignal.timeout(8000),
          body: JSON.stringify({
            model: "models/gemini-embedding-001",
            content: { parts: [{ text }] },
            outputDimensionality: EMBED_DIM,
          }),
        },
      );
      if (res.ok) {
        const json = (await res.json()) as { embedding?: { values?: number[] } };
        if (json.embedding?.values?.length === EMBED_DIM) return json.embedding.values;
      }
    } catch {
      // Fall through to deterministic local embedding
    }
  }
  return hashEmbedding(text);
}

export function hashEmbedding(text: string): number[] {
  const vec = new Float32Array(EMBED_DIM);
  const norm = text.toLowerCase().replace(/[^a-z0-9\s]/g, " ").trim();
  const tokens = norm.split(/\s+/).filter(Boolean);
  for (const tok of tokens) {
    vec[fnv1a(tok) % EMBED_DIM] += 2.0;
    for (let i = 0; i <= tok.length - 3; i++) {
      vec[fnv1a(tok.slice(i, i + 3)) % EMBED_DIM] += 0.6;
    }
  }
  let mag = 0;
  for (let i = 0; i < EMBED_DIM; i++) mag += vec[i] * vec[i];
  mag = Math.sqrt(mag) || 1;
  const out = new Array<number>(EMBED_DIM);
  for (let i = 0; i < EMBED_DIM; i++) out[i] = vec[i] / mag;
  return out;
}

function fnv1a(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function cosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-12 ? dot / denom : 0;
}

// --- In-memory fallback store (persists across HMR in dev via globalThis) ---

interface MemoryStore {
  pages: Map<string, PageRecord>;
  events: Array<InkEventRecord & { embedding: number[] }>;
  edges: ConceptEdgeRecord[];
}

const g = globalThis as unknown as { __folioMemoryStore?: MemoryStore };
function memStore(): MemoryStore {
  if (!g.__folioMemoryStore) {
    g.__folioMemoryStore = { pages: new Map(), events: [], edges: [] };
  }
  return g.__folioMemoryStore;
}

export function resetMemoryStore() {
  g.__folioMemoryStore = { pages: new Map(), events: [], edges: [] };
}

// --- Public queries ---

export async function listPages(): Promise<{ pages: PageRecord[]; backend: "supabase" | "memory" }> {
  if (isSupabaseConfigured()) {
    try {
      const rows = await sbFetch<
        Array<{
          id: string;
          tag: string;
          title: string;
          fingerprint: string | null;
          created_at: string;
          updated_at: string;
        }>
      >("pages?select=*&order=updated_at.desc");
      const evRows = await sbFetch<Array<{ page_tag: string }>>("ink_events?select=page_tag");
      const counts = new Map<string, number>();
      for (const r of evRows) counts.set(r.page_tag, (counts.get(r.page_tag) ?? 0) + 1);
      return {
        pages: rows.map((r) => ({
          id: r.id,
          tag: r.tag,
          title: r.title,
          fingerprint: r.fingerprint,
          createdAt: r.created_at,
          updatedAt: r.updated_at,
          eventCount: counts.get(r.tag) ?? 0,
        })),
        backend: "supabase",
      };
    } catch (err) {
      console.warn("[supabase] listPages fallback:", (err as Error).message);
    }
  }

  const store = memStore();
  const pages = [...store.pages.values()]
    .map((p) => ({
      ...p,
      eventCount: store.events.filter((e) => e.pageTag === p.tag).length,
    }))
    .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  return { pages, backend: "memory" };
}

export async function claimOrGetPage(
  rawTag: string,
  title?: string,
  fingerprint?: string | null,
): Promise<PageSnapshot> {
  const tag = normalizePageTag(rawTag);
  const now = new Date().toISOString();

  if (isSupabaseConfigured()) {
    try {
      const existing = await sbFetch<
        Array<{
          id: string;
          tag: string;
          title: string;
          fingerprint: string | null;
          created_at: string;
          updated_at: string;
        }>
      >(`pages?tag=eq.${encodeURIComponent(tag)}&limit=1`);

      let row = existing[0];
      if (!row) {
        const created = await sbFetch<typeof existing>("pages", {
          method: "POST",
          headers: { Prefer: "return=representation" },
          body: JSON.stringify({
            tag,
            title: title?.trim() || `Sheet ${tag}`,
            fingerprint: fingerprint ?? null,
          }),
        });
        row = created[0];
      } else if (title?.trim() || fingerprint) {
        const updated = await sbFetch<typeof existing>(`pages?id=eq.${row.id}`, {
          method: "PATCH",
          headers: { Prefer: "return=representation" },
          body: JSON.stringify({
            ...(title?.trim() ? { title: title.trim() } : {}),
            ...(fingerprint ? { fingerprint } : {}),
            updated_at: now,
          }),
        });
        if (updated[0]) row = updated[0];
      }

      const evRows = await sbFetch<
        Array<{
          id: string;
          page_id: string;
          page_tag: string;
          box: Box;
          transcription: string;
          subject: string;
          intent: PedagogicalAction["intent"];
          action: PedagogicalAction;
          concepts: string[];
          created_at: string;
        }>
      >(`ink_events?page_tag=eq.${encodeURIComponent(tag)}&order=created_at.asc`);

      const edgeRows = await sbFetch<
        Array<{
          id: string;
          source_page_tag: string;
          target_page_tag: string;
          concept: string;
          similarity: number;
          created_at: string;
        }>
      >(
        `concept_edges?or=(source_page_tag.eq.${encodeURIComponent(tag)},target_page_tag.eq.${encodeURIComponent(tag)})&order=similarity.desc`,
      );

      return {
        page: {
          id: row.id,
          tag: row.tag,
          title: row.title,
          fingerprint: row.fingerprint,
          createdAt: row.created_at,
          updatedAt: row.updated_at,
          eventCount: evRows.length,
        },
        events: evRows.map((e) => ({
          id: e.id,
          pageId: e.page_id,
          pageTag: e.page_tag,
          box: e.box,
          transcription: e.transcription,
          subject: e.subject,
          intent: e.intent,
          action: e.action,
          concepts: e.concepts ?? [],
          createdAt: e.created_at,
        })),
        edges: edgeRows.map((ed) => ({
          id: ed.id,
          sourcePageTag: ed.source_page_tag,
          targetPageTag: ed.target_page_tag,
          concept: ed.concept,
          similarity: ed.similarity,
          createdAt: ed.created_at,
        })),
        backend: "supabase",
      };
    } catch (err) {
      console.warn("[supabase] claimOrGetPage fallback:", (err as Error).message);
    }
  }

  const store = memStore();
  let page = store.pages.get(tag);
  if (!page) {
    page = {
      id: crypto.randomUUID(),
      tag,
      title: title?.trim() || `Sheet ${tag}`,
      fingerprint: fingerprint ?? null,
      createdAt: now,
      updatedAt: now,
      eventCount: 0,
    };
    store.pages.set(tag, page);
  } else {
    if (title?.trim()) page.title = title.trim();
    if (fingerprint) page.fingerprint = fingerprint;
    page.updatedAt = now;
  }

  const events = store.events
    .filter((e) => e.pageTag === tag)
    .map(({ embedding: _emb, ...rest }) => rest);
  const edges = store.edges
    .filter((ed) => ed.sourcePageTag === tag || ed.targetPageTag === tag)
    .sort((a, b) => b.similarity - a.similarity);

  return {
    page: { ...page, eventCount: events.length },
    events,
    edges,
    backend: "memory",
  };
}

export async function logInkEvent(params: {
  pageTag: string;
  box: Box;
  transcription: string;
  subject: string;
  action: PedagogicalAction;
}): Promise<{ event: InkEventRecord; newEdges: ConceptEdgeRecord[]; backend: "supabase" | "memory" }> {
  const tag = normalizePageTag(params.pageTag);
  const snap = await claimOrGetPage(tag);
  const textForEmbed = `${params.transcription} ${params.subject} ${params.action.concepts.join(" ")}`.trim();
  const embedding = await embedText(textForEmbed);
  const now = new Date().toISOString();

  if (isSupabaseConfigured() && snap.backend === "supabase") {
    try {
      const inserted = await sbFetch<
        Array<{
          id: string;
          page_id: string;
          page_tag: string;
          box: Box;
          transcription: string;
          subject: string;
          intent: PedagogicalAction["intent"];
          action: PedagogicalAction;
          concepts: string[];
          created_at: string;
        }>
      >("ink_events", {
        method: "POST",
        headers: { Prefer: "return=representation" },
        body: JSON.stringify({
          page_id: snap.page.id,
          page_tag: tag,
          box: params.box,
          transcription: params.transcription,
          subject: params.subject,
          intent: params.action.intent,
          action: params.action,
          concepts: params.action.concepts,
          embedding: `[${embedding.join(",")}]`,
        }),
      });

      const ev = inserted[0];
      const matches = await searchSimilarInk(textForEmbed, { excludePageTag: tag, threshold: 0.45, limit: 4 });
      const newEdges: ConceptEdgeRecord[] = [];
      for (const m of matches) {
        const shared = m.concepts.find((c) => params.action.concepts.includes(c)) ?? params.action.concepts[0] ?? params.subject;
        const [src, dst] = tag < m.pageTag ? [tag, m.pageTag] : [m.pageTag, tag];
        try {
          const edgeRes = await sbFetch<
            Array<{
              id: string;
              source_page_tag: string;
              target_page_tag: string;
              concept: string;
              similarity: number;
              created_at: string;
            }>
          >("concept_edges?on_conflict=source_page_tag,target_page_tag,concept", {
            method: "POST",
            headers: { Prefer: "resolution=merge-duplicates,return=representation" },
            body: JSON.stringify({
              source_page_tag: src,
              target_page_tag: dst,
              concept: shared,
              similarity: m.similarity,
            }),
          });
          if (edgeRes[0]) {
            newEdges.push({
              id: edgeRes[0].id,
              sourcePageTag: edgeRes[0].source_page_tag,
              targetPageTag: edgeRes[0].target_page_tag,
              concept: edgeRes[0].concept,
              similarity: edgeRes[0].similarity,
              createdAt: edgeRes[0].created_at,
            });
          }
        } catch {
          // Ignore edge conflict errors
        }
      }

      return {
        event: {
          id: ev.id,
          pageId: ev.page_id,
          pageTag: ev.page_tag,
          box: ev.box,
          transcription: ev.transcription,
          subject: ev.subject,
          intent: ev.intent,
          action: ev.action,
          concepts: ev.concepts ?? [],
          createdAt: ev.created_at,
        },
        newEdges,
        backend: "supabase",
      };
    } catch (err) {
      console.warn("[supabase] logInkEvent fallback:", (err as Error).message);
    }
  }

  const store = memStore();
  const event: InkEventRecord = {
    id: crypto.randomUUID(),
    pageId: snap.page.id,
    pageTag: tag,
    box: params.box,
    transcription: params.transcription,
    subject: params.subject,
    intent: params.action.intent,
    action: params.action,
    concepts: params.action.concepts,
    createdAt: now,
  };
  store.events.push({ ...event, embedding });
  const page = store.pages.get(tag);
  if (page) page.updatedAt = now;

  // Cross-sheet concept linking via cosine similarity or shared concept tags
  const newEdges: ConceptEdgeRecord[] = [];
  const otherEvents = store.events.filter((e) => e.pageTag !== tag);
  for (const other of otherEvents) {
    const sim = cosineSimilarity(embedding, other.embedding);
    const sharedConcept = other.concepts.find((c) =>
      params.action.concepts.some((pc) => pc.toLowerCase() === c.toLowerCase()),
    );
    if (sim >= 0.35 || sharedConcept) {
      const concept = sharedConcept ?? params.action.concepts[0] ?? params.subject;
      const [src, dst] = tag < other.pageTag ? [tag, other.pageTag] : [other.pageTag, tag];
      const existing = store.edges.find(
        (ed) => ed.sourcePageTag === src && ed.targetPageTag === dst && ed.concept.toLowerCase() === concept.toLowerCase(),
      );
      const score = Math.max(sim, sharedConcept ? 0.78 : sim);
      if (existing) {
        existing.similarity = Math.max(existing.similarity, score);
      } else {
        const edge: ConceptEdgeRecord = {
          id: crypto.randomUUID(),
          sourcePageTag: src,
          targetPageTag: dst,
          concept,
          similarity: Number(score.toFixed(3)),
          createdAt: now,
        };
        store.edges.push(edge);
        newEdges.push(edge);
      }
    }
  }

  return { event, newEdges, backend: "memory" };
}

export async function searchSimilarInk(
  query: string,
  options: { excludePageTag?: string; threshold?: number; limit?: number } = {},
): Promise<SimilarInkMatch[]> {
  const embedding = await embedText(query);
  const threshold = options.threshold ?? 0.35;
  const limit = options.limit ?? 6;
  const exclude = options.excludePageTag ? normalizePageTag(options.excludePageTag) : null;

  if (isSupabaseConfigured()) {
    try {
      const rows = await sbFetch<
        Array<{
          id: string;
          page_tag: string;
          transcription: string;
          subject: string;
          concepts: string[];
          similarity: number;
        }>
      >("rpc/match_ink_events", {
        method: "POST",
        body: JSON.stringify({
          query_embedding: `[${embedding.join(",")}]`,
          match_threshold: threshold,
          match_count: limit,
          exclude_page_tag: exclude,
        }),
      });
      return rows.map((r) => ({
        id: r.id,
        pageTag: r.page_tag,
        transcription: r.transcription,
        subject: r.subject,
        concepts: r.concepts ?? [],
        similarity: Number(r.similarity.toFixed(3)),
      }));
    } catch (err) {
      console.warn("[supabase] searchSimilarInk fallback:", (err as Error).message);
    }
  }

  const store = memStore();
  return store.events
    .filter((e) => !exclude || e.pageTag !== exclude)
    .map((e) => ({
      id: e.id,
      pageTag: e.pageTag,
      transcription: e.transcription,
      subject: e.subject,
      concepts: e.concepts,
      similarity: Number(cosineSimilarity(embedding, e.embedding).toFixed(3)),
    }))
    .filter((m) => m.similarity >= threshold)
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, limit);
}

export async function deletePage(rawTag: string): Promise<void> {
  const tag = normalizePageTag(rawTag);
  if (isSupabaseConfigured()) {
    try {
      await sbFetch(`pages?tag=eq.${encodeURIComponent(tag)}`, { method: "DELETE" });
      await sbFetch(
        `concept_edges?or=(source_page_tag.eq.${encodeURIComponent(tag)},target_page_tag.eq.${encodeURIComponent(tag)})`,
        { method: "DELETE" },
      );
      return;
    } catch (err) {
      console.warn("[supabase] deletePage fallback:", (err as Error).message);
    }
  }
  const store = memStore();
  store.pages.delete(tag);
  store.events = store.events.filter((e) => e.pageTag !== tag);
  store.edges = store.edges.filter((ed) => ed.sourcePageTag !== tag && ed.targetPageTag !== tag);
}
