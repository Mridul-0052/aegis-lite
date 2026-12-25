-- One row per answer that AEGIS Lite has checked.
create table public.checks (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now(),
  question text not null,
  original_answer text not null,
  final_answer text not null,
  claims jsonb not null,
  edits jsonb not null,
  rejected_edits jsonb not null,
  model text not null,
  seconds double precision not null,
  cost_usd double precision not null
);

create index checks_created_at_idx on public.checks (created_at desc);

-- Only the server may use this table. Row level security is on with no policies,
-- so the publishable key that browsers use can neither read nor write it.
alter table public.checks enable row level security;
revoke all on public.checks from anon, authenticated;
grant select, insert on public.checks to service_role;
