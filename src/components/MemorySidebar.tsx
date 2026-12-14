"use client";

import { useState } from "react";
import type { ConceptEdgeRecord, PageRecord, SimilarInkMatch } from "@/lib/db/supabase";

interface MemorySidebarProps {
  open: boolean;
  onClose: () => void;
  activeTag: string;
  pages: PageRecord[];
  edges: ConceptEdgeRecord[];
  backend: "supabase" | "memory";
  switching: boolean;
  onSwitchSheet: (tag: string, title?: string) => Promise<void>;
}

export default function MemorySidebar({
  open,
  onClose,
  activeTag,
  pages,
  edges,
  backend,
  switching,
  onSwitchSheet,
}: MemorySidebarProps) {
  const [tagInput, setTagInput] = useState("");
  const [titleInput, setTitleInput] = useState("");
  const [query, setQuery] = useState("");
  const [matches, setMatches] = useState<SimilarInkMatch[]>([]);
  const [searching, setSearching] = useState(false);

  if (!open) return null;

  const handleClaim = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = tagInput.trim().toUpperCase();
    if (!cleaned) return;
    const tag = cleaned.startsWith("#") ? cleaned : `#${cleaned}`;
    await onSwitchSheet(tag, titleInput.trim() || undefined);
    setTagInput("");
    setTitleInput("");
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) {
      setMatches([]);
      return;
    }
    setSearching(true);
    try {
      const res = await fetch(`/api/pages?q=${encodeURIComponent(query.trim())}`);
      if (res.ok) {
        const data = (await res.json()) as { matches: SimilarInkMatch[] };
        setMatches(data.matches ?? []);
      }
    } finally {
      setSearching(false);
    }
  };

  return (
    <aside
      aria-label="Lifelong paper memory"
      className="fixed inset-y-0 right-0 z-40 flex w-full max-w-sm flex-col border-l border-line bg-bg shadow-2xl"
    >
      <div className="flex h-12 shrink-0 items-center justify-between border-b border-line px-4">
        <div className="flex items-baseline gap-2.5">
          <h2 className="text-sm font-semibold tracking-tight">Paper Memory</h2>
          <span className="font-mono text-[10px] text-muted">
            {backend === "supabase" ? "supabase · pgvector" : "local store"}
          </span>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="h-7 rounded-md border border-line bg-panel px-2.5 text-xs hover:bg-fg/5"
        >
          Close
        </button>
      </div>

      <div className="flex flex-1 flex-col gap-6 overflow-y-auto p-4">
        <section className="flex flex-col gap-2">
          <h3 className="font-mono text-[11px] text-muted">claim / switch sheet</h3>
          <form onSubmit={handleClaim} className="flex flex-col gap-2">
            <div className="flex gap-2">
              <input
                type="text"
                placeholder="#P2"
                aria-label="Sheet tag"
                value={tagInput}
                onChange={(e) => setTagInput(e.target.value)}
                className="h-8 w-24 rounded-md border border-line bg-panel px-2.5 font-mono text-xs uppercase placeholder:text-muted/60 focus:border-fg focus:outline-none"
              />
              <input
                type="text"
                placeholder="Optional title (e.g. Calc Ch.3)"
                aria-label="Sheet title"
                value={titleInput}
                onChange={(e) => setTitleInput(e.target.value)}
                className="h-8 min-w-0 flex-1 rounded-md border border-line bg-panel px-2.5 text-xs placeholder:text-muted/60 focus:border-fg focus:outline-none"
              />
            </div>
            <button
              type="submit"
              disabled={switching || !tagInput.trim()}
              className="h-8 rounded-md bg-fg px-3 text-xs font-medium text-bg transition-opacity hover:opacity-90 disabled:opacity-40"
            >
              {switching ? "Switching…" : "Claim / Switch Sheet"}
            </button>
          </form>
          <p className="text-[11px] text-muted">
            Or write a tag like <span className="font-mono text-fg">#P2</span> directly on paper under the camera to
            restore its past notes automatically.
          </p>
        </section>

        <section className="flex flex-col gap-2">
          <div className="flex items-center justify-between font-mono text-[11px] text-muted">
            <span>recognized sheets</span>
            <span>{pages.length}</span>
          </div>
          {pages.length === 0 ? (
            <p className="rounded-md border border-dashed border-line px-3 py-3 text-xs text-muted">
              No physical sheets indexed yet.
            </p>
          ) : (
            <ul className="flex flex-col gap-1.5">
              {pages.map((p) => {
                const active = p.tag === activeTag;
                return (
                  <li key={p.id}>
                    <button
                      type="button"
                      disabled={switching}
                      onClick={() => onSwitchSheet(p.tag)}
                      className={`flex w-full items-center justify-between rounded-md border px-3 py-2 text-left text-xs transition-colors ${
                        active
                          ? "border-fg bg-fg text-bg"
                          : "border-line bg-panel text-fg hover:bg-fg/5"
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="font-mono font-semibold">{p.tag}</span>
                          <span className="truncate">{p.title}</span>
                        </div>
                      </div>
                      <span className={`shrink-0 font-mono text-[10px] ${active ? "text-bg/75" : "text-muted"}`}>
                        {p.eventCount} {p.eventCount === 1 ? "note" : "notes"}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        <section className="flex flex-col gap-2">
          <div className="flex items-center justify-between font-mono text-[11px] text-muted">
            <span>linked concepts · {activeTag}</span>
            <span>{edges.length}</span>
          </div>
          {edges.length === 0 ? (
            <p className="rounded-md border border-dashed border-line px-3 py-3 text-xs text-muted">
              Related notes across sheets will appear here automatically via vector similarity.
            </p>
          ) : (
            <ul className="flex flex-col gap-1.5">
              {edges.map((ed) => {
                const other = ed.sourcePageTag === activeTag ? ed.targetPageTag : ed.sourcePageTag;
                return (
                  <li
                    key={ed.id}
                    className="flex items-center justify-between gap-2 rounded-md border border-line bg-panel px-3 py-2 text-xs"
                  >
                    <div className="min-w-0">
                      <p className="truncate font-medium text-fg">{ed.concept}</p>
                      <p className="font-mono text-[10px] text-muted">
                        {activeTag} ↔ {other} · {(ed.similarity * 100).toFixed(0)}%
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => onSwitchSheet(other)}
                      className="h-6 shrink-0 rounded border border-line px-2 font-mono text-[10px] hover:bg-fg/5"
                    >
                      open {other}
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        <section className="flex flex-col gap-2">
          <h3 className="font-mono text-[11px] text-muted">semantic search</h3>
          <form onSubmit={handleSearch} className="flex gap-2">
            <input
              type="search"
              placeholder="Search concepts across sheets…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="h-8 min-w-0 flex-1 rounded-md border border-line bg-panel px-2.5 text-xs placeholder:text-muted/60 focus:border-fg focus:outline-none"
            />
            <button
              type="submit"
              disabled={searching}
              className="h-8 rounded-md border border-line bg-panel px-2.5 text-xs hover:bg-fg/5"
            >
              {searching ? "…" : "Find"}
            </button>
          </form>
          {matches.length > 0 && (
            <ul className="flex flex-col gap-1.5">
              {matches.map((m) => (
                <li key={m.id} className="rounded-md border border-line bg-panel p-2.5 text-xs">
                  <div className="flex items-center justify-between font-mono text-[10px] text-muted">
                    <button
                      type="button"
                      onClick={() => onSwitchSheet(m.pageTag)}
                      className="font-semibold text-fg underline-offset-2 hover:underline"
                    >
                      {m.pageTag}
                    </button>
                    <span>{(m.similarity * 100).toFixed(0)}% match</span>
                  </div>
                  <p className="mt-1 text-fg">{m.transcription}</p>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </aside>
  );
}
