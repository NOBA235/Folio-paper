import { NextResponse } from "next/server";
import {
  claimOrGetPage,
  deletePage,
  isSupabaseConfigured,
  listPages,
  searchSimilarInk,
} from "@/lib/db/supabase";

export async function GET(req: Request) {
  const { searchParams } = new URL(req.url);
  const tag = searchParams.get("tag");
  const q = searchParams.get("q");

  if (q && q.trim()) {
    const exclude = searchParams.get("exclude") ?? undefined;
    const matches = await searchSimilarInk(q.trim(), { excludePageTag: exclude, limit: 8 });
    return NextResponse.json({
      matches,
      backend: isSupabaseConfigured() ? "supabase" : "memory",
    });
  }

  if (tag && tag.trim()) {
    const snapshot = await claimOrGetPage(tag);
    return NextResponse.json(snapshot);
  }

  const res = await listPages();
  return NextResponse.json(res);
}

export async function POST(req: Request) {
  let body: { tag?: string; title?: string; fingerprint?: string | null };
  try {
    body = (await req.json()) as { tag?: string; title?: string; fingerprint?: string | null };
  } catch {
    return NextResponse.json({ error: "Invalid JSON body" }, { status: 400 });
  }

  if (!body?.tag || typeof body.tag !== "string") {
    return NextResponse.json({ error: "tag is required (e.g. #P1)" }, { status: 400 });
  }

  const snapshot = await claimOrGetPage(body.tag, body.title, body.fingerprint);
  return NextResponse.json(snapshot);
}

export async function DELETE(req: Request) {
  const { searchParams } = new URL(req.url);
  const tag = searchParams.get("tag");
  if (!tag) return NextResponse.json({ error: "tag query param is required" }, { status: 400 });
  await deletePage(tag);
  return NextResponse.json({ ok: true });
}
