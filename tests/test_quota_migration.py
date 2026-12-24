"""Run the quota migration on a throwaway loopback PostgreSQL with stand-in Supabase roles."""

import os
import shutil
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import sleep

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".check-deps/postgres/pgsql/bin"
BIN = Path(found).parent if (found := shutil.which("postgres")) else LOCAL
MIGRATIONS = sorted((ROOT / "supabase/migrations").glob("*.sql"))
RESERVE = "select public.reserve_lookup_attempt()"
pytestmark = pytest.mark.skipif(
    not any(BIN.glob("postgres*")), reason="requires PostgreSQL on PATH or in .check-deps/postgres"
)
# Supabase grants new public objects to its API roles by default.
ROLES = """
create role anon nologin; create role authenticated nologin;
create role service_role nologin bypassrls;
grant usage on schema public to anon, authenticated, service_role;
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
alter default privileges in schema public grant all on functions to anon, authenticated, service_role;
"""


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    work = tmp_path_factory.mktemp("postgres")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    env = {**os.environ, "PGHOST": "127.0.0.1", "PGPORT": port, "PGUSER": "postgres"}

    def tool(name, *args, **options):
        return subprocess.run([str(BIN / name), *args], env=env, text=True, timeout=60, **options)

    def sql(text, *, check=True):
        result = tool(
            "psql", "-XAtq", "-v", "ON_ERROR_STOP=1", "-d", "postgres", "-c", text,
            capture_output=True,
        )  # fmt: skip
        if check:
            assert result.returncode == 0, result.stderr
            return result.stdout.strip()
        return result

    data = str(work / "data")
    quiet = {"check": True, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    tool(
        "initdb",
        "-D",
        data,
        "-U",
        "postgres",
        "-A",
        "trust",
        "-E",
        "UTF8",
        "--no-locale",
        "-N",
        **quiet,
    )
    options = f"-p {port} -c listen_addresses=127.0.0.1 -c fsync=off"
    tool("pg_ctl", "-D", data, "-l", str(work / "log"), "-o", options, "-w", "start", **quiet)
    try:
        sql(ROLES)
        for migration in MIGRATIONS:
            sql(migration.read_text(encoding="utf-8"))
        sql("create table attempts (accepted boolean)")
        sql.tool, sql.work = tool, work
        yield sql
    finally:
        tool("pg_ctl", "-D", data, "-m", "immediate", "-w", "stop", **quiet)


@pytest.fixture
def sql(database):
    # Keep each short test inside one UTC minute.
    if datetime.now(UTC).second > 45:
        sleep(61 - datetime.now(UTC).second)
    database("truncate attempts")
    set_usage(database)
    return database


def set_usage(sql, *, day="-infinity", day_used=0, minute="-infinity", minute_used=0):
    sql(
        f"update private.lookup_quota set day = {quoted(day)}, day_used = {day_used}, "
        f"minute = {quoted(minute)}, minute_used = {minute_used}"
    )


def quoted(value):
    return value if value.startswith("date_trunc") else f"'{value}'"


def used(sql):
    return sql("select day_used, minute_used from private.lookup_quota")


NOW = "clock_timestamp() at time zone 'utc'"
TODAY = f"date_trunc('day', {NOW})"
THIS_MINUTE = f"date_trunc('minute', {NOW})"


@pytest.mark.parametrize(("day_used", "accepted"), [(0, 6), (27, 3), (30, 0)])
def test_parallel_reservations_never_pass_either_limit(sql, day_used, accepted):
    set_usage(sql, day=TODAY, day_used=day_used)
    script = sql.work / "reserve.sql"
    script.write_text(f"insert into attempts {RESERVE};\n", encoding="utf-8")
    result = sql.tool(
        "pgbench", "-n", "-c", "20", "-j", "4", "-t", "5", "-f", str(script), "postgres",
        capture_output=True,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert sql("select count(*), count(*) filter (where accepted) from attempts") == (
        f"100|{accepted}"
    )
    assert used(sql) == f"{day_used + accepted}|{accepted}"


def test_windows_reset_forward_and_never_reopen(sql):
    set_usage(sql, day="2000-01-01", day_used=30, minute="2000-01-01 00:00", minute_used=6)
    assert sql(RESERVE) == "t" and used(sql) == "1|1"
    set_usage(sql, day=TODAY, day_used=12, minute="2000-01-01 00:00", minute_used=6)
    assert sql(RESERVE) == "t" and used(sql) == "13|1"
    # A clock behind the stored window must not grant a fresh allowance.
    set_usage(sql, day=TODAY, day_used=12, minute="2999-01-01 00:00", minute_used=6)
    assert sql(RESERVE) == "f" and used(sql) == "12|6"
    set_usage(sql, day="2999-01-01", day_used=30)
    assert sql(RESERVE) == "f"


def test_a_caller_that_waited_uses_the_window_left_by_the_lock_holder(sql):
    """Both callers start in an exhausted minute, which the first one has just filled."""
    set_usage(sql, day=TODAY, day_used=5, minute=THIS_MINUTE, minute_used=5)
    first = subprocess.Popen(
        [
            str(BIN / "psql"), "-XAtq", "-d", "postgres", "-c",
            f"begin; {RESERVE}; select pg_sleep(1); commit;",
        ],
        env={**os.environ, **sql_env(sql)}, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    sleep(0.4)
    assert sql(RESERVE) == "f"
    assert first.communicate(timeout=10)[0].split()[0] == "t"
    assert used(sql) == "6|6"


def sql_env(sql):
    port = sql("show port")
    return {"PGHOST": "127.0.0.1", "PGPORT": port, "PGUSER": "postgres"}


def test_only_the_service_role_can_reserve_and_no_api_role_sees_the_table(sql):
    assert sql(f"set role service_role; {RESERVE}") == "t"
    for role in ("anon", "authenticated"):
        denied = sql(f"set role {role}; {RESERVE}", check=False)
        assert denied.returncode != 0 and "permission denied for function" in denied.stderr
    for role in ("anon", "authenticated", "service_role"):
        for statement in (
            "select * from private.lookup_quota",
            "update private.lookup_quota set day_used = 0",
            "delete from private.lookup_quota",
            "create table private.other ()",
        ):
            denied = sql(f"set role {role}; {statement}", check=False)
            assert denied.returncode != 0 and "permission denied for schema" in denied.stderr
    assert used(sql) == "1|1"


def test_a_missing_counter_fails_instead_of_granting_attempts(sql):
    failed = sql(f"begin; delete from private.lookup_quota; {RESERVE}; rollback", check=False)
    assert failed.returncode != 0 and "returned no rows" in failed.stderr
    assert used(sql) == "0|0"


def test_quota_update_has_the_where_clause_that_supabase_requires(sql):
    # Hosted API sessions load safeupdate, which plain PostgreSQL does not include.
    source = sql("select prosrc from pg_proc where proname = 'reserve_lookup_attempt'")
    updates = [part.split(";")[0] for part in source.split("update private.lookup_quota set")[1:]]
    assert len(updates) == 1 and "where singleton" in updates[0]
