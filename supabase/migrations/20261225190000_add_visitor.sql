-- A random id per visit, so that the web page can show visitors only their own checks.
alter table public.checks add column visitor uuid;

drop index public.checks_created_at_idx;
create index checks_visitor_created_at_idx on public.checks (visitor, created_at desc);
