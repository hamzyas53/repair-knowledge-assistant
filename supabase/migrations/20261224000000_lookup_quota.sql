-- Shared budget for live model attempts: 30 per UTC day and 6 per UTC minute.
-- The table sits outside the API schemas. Only the function below can change it.
create schema if not exists private;
revoke all on schema private from public, anon, authenticated, service_role;

create table private.lookup_quota (
  singleton boolean primary key default true check (singleton),
  day timestamp not null default '-infinity',
  day_used integer not null default 0 check (day_used between 0 and 30),
  minute timestamp not null default '-infinity',
  minute_used integer not null default 0 check (minute_used between 0 and 6)
);
alter table private.lookup_quota enable row level security;
revoke all on table private.lookup_quota from public, anon, authenticated, service_role;
insert into private.lookup_quota default values;

-- Returns true after recording one attempt. Callers never give an attempt back.
create function public.reserve_lookup_attempt() returns boolean
language plpgsql security definer set search_path = '' as $$
declare
  quota private.lookup_quota;
  now_utc timestamp;
begin
  select * into strict quota from private.lookup_quota for update;
  -- Read the clock after the lock, so a caller that waited cannot reopen an older window.
  now_utc := clock_timestamp() at time zone 'utc';
  if date_trunc('day', now_utc) > quota.day then
    quota.day := date_trunc('day', now_utc);
    quota.day_used := 0;
  end if;
  if date_trunc('minute', now_utc) > quota.minute then
    quota.minute := date_trunc('minute', now_utc);
    quota.minute_used := 0;
  end if;
  if quota.day_used >= 30 or quota.minute_used >= 6 then
    return false;
  end if;
  update private.lookup_quota set
    day = quota.day, day_used = quota.day_used + 1,
    minute = quota.minute, minute_used = quota.minute_used + 1;
  return true;
end;
$$;
revoke all on function public.reserve_lookup_attempt() from public, anon, authenticated;
grant execute on function public.reserve_lookup_attempt() to service_role;
