-- Folio Lifelong Paper Memory schema (Supabase PostgreSQL + pgvector)
create extension if not exists vector;

create table if not exists pages (
  id uuid primary key default gen_random_uuid(),
  tag text unique not null,
  title text not null default 'Untitled sheet',
  fingerprint text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists ink_events (
  id uuid primary key default gen_random_uuid(),
  page_id uuid not null references pages(id) on delete cascade,
  page_tag text not null,
  box jsonb not null,
  transcription text not null,
  subject text not null default 'notes',
  intent text not null,
  action jsonb not null,
  concepts text[] not null default '{}',
  embedding vector(768),
  created_at timestamptz not null default now()
);

create index if not exists ink_events_page_tag_idx on ink_events (page_tag, created_at desc);
create index if not exists ink_events_embedding_idx on ink_events using ivfflat (embedding vector_cosine_ops) with (lists = 32);

create table if not exists concept_edges (
  id uuid primary key default gen_random_uuid(),
  source_page_tag text not null,
  target_page_tag text not null,
  concept text not null,
  similarity real not null default 0.8,
  created_at timestamptz not null default now(),
  unique (source_page_tag, target_page_tag, concept)
);

create or replace function match_ink_events(
  query_embedding vector(768),
  match_threshold float default 0.55,
  match_count int default 6,
  exclude_page_tag text default null
)
returns table (
  id uuid,
  page_tag text,
  transcription text,
  subject text,
  concepts text[],
  similarity float
)
language sql stable
as $$
  select
    e.id,
    e.page_tag,
    e.transcription,
    e.subject,
    e.concepts,
    1 - (e.embedding <=> query_embedding) as similarity
  from ink_events e
  where e.embedding is not null
    and (exclude_page_tag is null or e.page_tag <> exclude_page_tag)
    and 1 - (e.embedding <=> query_embedding) >= match_threshold
  order by e.embedding <=> query_embedding
  limit match_count;
$$;
