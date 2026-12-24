-- Supabase loads safeupdate for API sessions, which rejects an UPDATE without a WHERE clause.
-- Replacing the function keeps its owner and grants.
create or replace function public.reserve_lookup_attempt() returns boolean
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
    minute = quota.minute, minute_used = quota.minute_used + 1
  where singleton;
  return true;
end;
$$;
