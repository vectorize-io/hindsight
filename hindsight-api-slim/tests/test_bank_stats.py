"""
Tests for the bank stats endpoint and the memories-timeseries endpoint.

Covers the new fields exposed by GET /v1/default/banks/{bank_id}/stats
(operations_by_status) and the new endpoint
GET /v1/default/banks/{bank_id}/stats/memories-timeseries.
"""

import time
import uuid
from datetime import datetime, timedelta, timezone
from types import MethodType

import httpx
import pytest
import pytest_asyncio

from hindsight_api import RequestContext
from hindsight_api.api import create_app
from hindsight_api.engine.memories import get_memories
from hindsight_api.engine.memories.base import MemoriesExtension, StatsSummaryAggregates
from hindsight_api.engine.memories.pg import counts
from hindsight_api.engine.memory_engine import get_current_schema
from hindsight_api.engine.schema import fq_store_table, fq_table


@pytest_asyncio.fixture
async def api_client(memory):
    app = create_app(memory, initialize_memory=False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest_asyncio.fixture
async def test_bank_id(memory):
    bank_id = f"stats_test_{datetime.now().timestamp()}"
    # Create the bank. Bank-scoped reads 404 for a bank nobody created (#4175),
    # so a stats test that only invents an id would exercise that path instead of
    # the empty-bank one it is about.
    await memory.ensure_bank_profile(bank_id, request_context=RequestContext())
    return bank_id


async def _insert_memory(memory, bank_id: str, text: str, *, failed: bool = False) -> str:
    """Insert a single experience memory, optionally marked as consolidation-failed."""
    mem_id = uuid.uuid4()
    async with memory._pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO memory_units (id, bank_id, text, fact_type, created_at, consolidation_failed_at)
            VALUES ($1, $2, $3, 'experience', now(), CASE WHEN $4 THEN now() ELSE NULL END)
            """,
            mem_id,
            bank_id,
            text,
            failed,
        )
    return str(mem_id)


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_bank_stats_exposes_memory_write_watermark(api_client, memory, test_bank_id):
    """/stats must carry the bank's newest memory write time.

    It rides along on the consolidation aggregate for free, and is what the
    mental-models card and the page tree compare each `last_refreshed_at`
    against — the alternative being a scan of the bank's memories per model.
    """
    try:
        response = await api_client.get(f"/v1/default/banks/{test_bank_id}/stats")
        assert response.status_code == 200
        # Nulls are dropped from responses, so an empty bank carries no watermark.
        assert response.json().get("last_memory_write_at") is None

        mem_id = await _insert_memory(memory, test_bank_id, "A memory lands in the bank.")
        # The 60s TTL would otherwise serve the pre-insert (empty) payload.
        await memory._bank_stats_cache.invalidate(get_current_schema(), test_bank_id)

        response = await api_client.get(f"/v1/default/banks/{test_bank_id}/stats")
        assert response.status_code == 200
        async with memory._pool.acquire() as conn:
            written_at = await conn.fetchval("SELECT updated_at FROM memory_units WHERE id = $1::uuid", mem_id)
        assert datetime.fromisoformat(response.json()["last_memory_write_at"]) == written_at
    finally:
        await memory._bank_stats_cache.invalidate(get_current_schema(), test_bank_id)
        async with memory._pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_units WHERE bank_id = $1", test_bank_id)


@pytest.mark.asyncio
async def test_bank_stats_exposes_operations_by_status(api_client, test_bank_id):
    """/stats should return operations_by_status with all finished operations."""
    try:
        # Kick off a retain so at least one completed operation exists.
        response = await api_client.post(
            f"/v1/default/banks/{test_bank_id}/memories",
            json={"items": [{"content": "Alice is a software engineer.", "context": "team"}]},
        )
        assert response.status_code == 200

        response = await api_client.get(f"/v1/default/banks/{test_bank_id}/stats")
        assert response.status_code == 200
        stats = response.json()

        assert "operations_by_status" in stats
        assert isinstance(stats["operations_by_status"], dict)
        # A synchronous retain finishes as "completed".
        assert stats["operations_by_status"].get("completed", 0) >= 1
        # pending/failed counters should still be present as scalar mirrors.
        assert stats["pending_operations"] == stats["operations_by_status"].get("pending", 0)
        assert stats["failed_operations"] == stats["operations_by_status"].get("failed", 0)
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "period,expected_count,expected_trunc",
    [
        ("1h", 60, "minute"),
        ("12h", 12, "hour"),
        ("1d", 24, "hour"),
        ("7d", 7, "day"),
        ("30d", 30, "day"),
        ("90d", 90, "day"),
    ],
)
async def test_memories_timeseries_periods(api_client, test_bank_id, period, expected_count, expected_trunc):
    """Every period must return the full expected bucket count and trunc."""
    try:
        response = await api_client.post(
            f"/v1/default/banks/{test_bank_id}/memories",
            json={"items": [{"content": "Bob works on infrastructure.", "context": "team"}]},
        )
        assert response.status_code == 200

        response = await api_client.get(
            f"/v1/default/banks/{test_bank_id}/stats/memories-timeseries",
            params={"period": period},
        )
        assert response.status_code == 200
        body = response.json()

        assert body["bank_id"] == test_bank_id
        assert body["period"] == period
        assert body["trunc"] == expected_trunc
        assert len(body["buckets"]) == expected_count

        for bucket in body["buckets"]:
            assert "time" in bucket
            # Bucket `time` must serialize as a tz-aware ISO (ending in `+00:00` or `Z`).
            # A naive ISO (`2026-04-18T00:00:00`) would be parsed as local time by
            # `new Date()` per ECMA-262, shifting the chart by the browser's timezone.
            assert bucket["time"].endswith("+00:00") or bucket["time"].endswith("Z"), (
                f"bucket time must include UTC offset, got {bucket['time']!r}"
            )
            assert bucket["world"] >= 0
            assert bucket["experience"] >= 0
            assert bucket["observation"] >= 0
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
async def test_memories_timeseries_invalid_period_falls_back(api_client, test_bank_id):
    """An unknown period must fall back to the 7d default."""
    try:
        response = await api_client.get(
            f"/v1/default/banks/{test_bank_id}/stats/memories-timeseries",
            params={"period": "nonsense"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["period"] == "7d"
        assert body["trunc"] == "day"
        assert len(body["buckets"]) == 7
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
async def test_memories_timeseries_empty_bank_returns_zero_filled_buckets(api_client, test_bank_id):
    """A bank with no memories must still return the full zero-filled bucket set."""
    try:
        response = await api_client.get(
            f"/v1/default/banks/{test_bank_id}/stats/memories-timeseries",
            params={"period": "7d"},
        )
        assert response.status_code == 200
        body = response.json()
        assert len(body["buckets"]) == 7
        for bucket in body["buckets"]:
            assert bucket["world"] == 0
            assert bucket["experience"] == 0
            assert bucket["observation"] == 0
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
async def test_memories_timeseries_reflects_retained_memories(api_client, test_bank_id):
    """Freshly-retained memories must show up in today's bucket counts."""
    try:
        response = await api_client.post(
            f"/v1/default/banks/{test_bank_id}/memories",
            json={
                "items": [
                    {"content": "Alice is a software engineer.", "context": "team"},
                    {"content": "Bob works on infrastructure.", "context": "team"},
                ]
            },
        )
        assert response.status_code == 200

        response = await api_client.get(
            f"/v1/default/banks/{test_bank_id}/stats/memories-timeseries",
            params={"period": "7d"},
        )
        assert response.status_code == 200
        body = response.json()
        totals = sum(b["world"] + b["experience"] + b["observation"] for b in body["buckets"])
        assert totals >= 2, "expected at least two memories across all buckets"

        # Those memories should land in the most-recent bucket.
        latest = body["buckets"][-1]
        assert latest["world"] + latest["experience"] + latest["observation"] >= 2
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_memories_timeseries_counts_every_row_in_the_window(api_client, memory, test_bank_id):
    """The created_at chart also filters ``updated_at >= since`` to use the
    ``(bank_id, updated_at DESC)`` index (#6950). That drops no row only while every
    write path keeps ``updated_at >= created_at``: run the ones a memory goes through
    (retain, edit, invalidate + restore, consolidation), then check the order holds and
    the chart still counts exactly the rows a plain ``created_at`` filter counts."""
    ctx = RequestContext()
    try:
        response = await api_client.post(
            f"/v1/default/banks/{test_bank_id}/memories",
            json={
                "items": [{"content": "Alice is a software engineer. Bob works on infrastructure.", "context": "team"}]
            },
        )
        assert response.status_code == 200
        listing = await memory.list_memory_units(test_bank_id, fact_type=["world", "experience"], request_context=ctx)
        fact_ids = [unit["id"] for unit in listing["items"]]
        assert len(fact_ids) >= 2
        await memory.update_memory_unit(
            test_bank_id, fact_ids[0], text="Alice is a staff engineer.", request_context=ctx
        )
        await memory.update_memory_unit(test_bank_id, fact_ids[1], state="invalidated", request_context=ctx)
        await memory.update_memory_unit(test_bank_id, fact_ids[1], state="valid", request_context=ctx)
        await memory.run_consolidation(test_bank_id, request_context=ctx)

        since = datetime.now(timezone.utc) - timedelta(days=30)
        # Raw SQL on purpose: no engine API exposes `updated_at` against `created_at`, can
        # backdate `created_at`, or counts by `created_at` without the predicate under test.
        async with memory._pool.acquire() as conn:
            # An old memory refreshed today, and one outside the window: neither may leak in.
            for age_days in (40, 400):
                await conn.execute(
                    "INSERT INTO memory_units (id, bank_id, text, fact_type, created_at, updated_at) "
                    "VALUES ($1, $2, 'old', 'world', now() - make_interval(days => $3), now())",
                    uuid.uuid4(),
                    test_bank_id,
                    age_days,
                )
            assert (
                await conn.fetchval(
                    "SELECT COUNT(*) FROM memory_units WHERE bank_id = $1 AND updated_at < created_at", test_bank_id
                )
                == 0
            )
            expected = {
                r["fact_type"]: r["count"]
                for r in await conn.fetch(
                    "SELECT fact_type, COUNT(*) AS count FROM memory_units "
                    "WHERE bank_id = $1 AND created_at >= $2 GROUP BY fact_type",
                    test_bank_id,
                    since,
                )
            }
            rows = await counts.memories_timeseries(
                conn=conn,
                fq_table=fq_store_table,
                bank_id=test_bank_id,
                time_field="created_at",
                trunc="day",
                since=since,
            )
        charted: dict[str, int] = {}
        for row in rows:
            charted[row["fact_type"]] = charted.get(row["fact_type"], 0) + row["count"]
        assert charted == expected
        assert sum(expected.values()) >= 2
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
async def test_stats_summary_sums_up_the_window(api_client, test_bank_id):
    """The summary counts the window's memories per hour and its documents per coding agent,
    quotes its first memory, and leaves out what falls outside the window."""
    try:
        response = await api_client.post(
            f"/v1/default/banks/{test_bank_id}/memories",
            json={
                "items": [
                    {
                        "content": "Alice is a software engineer.",
                        "context": "team",
                        "document_id": "chat-1",
                        "tags": ["harness:codex"],
                    },
                    {"content": "Bob works on infrastructure.", "context": "team", "document_id": "chat-2"},
                ]
            },
        )
        assert response.status_code == 200

        now = datetime.now(timezone.utc)
        url = f"/v1/default/banks/{test_bank_id}/stats/summary"
        response = await api_client.get(
            url,
            params={
                "start_date": (now - timedelta(days=1)).isoformat(),
                "end_date": (now + timedelta(days=1)).isoformat(),
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert sum(h["world"] + h["experience"] + h["observation"] for h in body["hours"]) >= 2
        assert body["documents"] == 2
        assert body["harnesses"] == [{"name": "codex", "count": 1}]
        assert body["first_memory"] is not None and body["first_memory"]["text"]

        # A window before any of it holds nothing.
        response = await api_client.get(
            url, params={"start_date": "2000-01-01T00:00:00Z", "end_date": "2000-12-31T00:00:00Z"}
        )
        assert response.status_code == 200
        empty = response.json()
        assert (empty["hours"], empty["documents"], empty["entities"], empty["first_memory"]) == ([], 0, [], None)

        response = await api_client.get(
            url, params={"start_date": "2001-01-01T00:00:00Z", "end_date": "2000-01-01T00:00:00Z"}
        )
        assert response.status_code == 400
        # More than a year of hourly buckets is refused.
        response = await api_client.get(
            url, params={"start_date": "2000-01-01T00:00:00Z", "end_date": "2002-01-01T00:00:00Z"}
        )
        assert response.status_code == 400
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
@pytest.mark.parametrize("store", ["answers nothing", "runs out of time"])
async def test_stats_summary_still_counts_the_hours_when_the_store_cannot_say(
    api_client, test_bank_id, monkeypatch, store
):
    """Every answer but the hours is optional. A store that answers none of them (the
    interface's default) or whose queries all run past their time limit still gets the
    hours, from the timeseries, and nulls for the rest: never a 500."""
    if store == "answers nothing":
        # On the instance: the store's methods are wrapped there (call timing).
        store = get_memories()
        monkeypatch.setattr(store, "stats_summary", MethodType(MemoriesExtension.stats_summary, store))
    else:
        monkeypatch.setattr(counts, "STATS_SUMMARY_QUERY_TIMEOUT_S", 0)
    try:
        response = await api_client.post(
            f"/v1/default/banks/{test_bank_id}/memories",
            json={"items": [{"content": "Alice is a software engineer.", "document_id": "chat-1"}]},
        )
        assert response.status_code == 200
        now = datetime.now(timezone.utc)
        response = await api_client.get(
            f"/v1/default/banks/{test_bank_id}/stats/summary",
            params={
                "start_date": (now - timedelta(days=1)).isoformat(),
                "end_date": (now + timedelta(days=1)).isoformat(),
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert sum(h["world"] + h["experience"] + h["observation"] for h in body["hours"]) >= 1
        unanswered = ("documents", "harnesses", "entities", "strongest_observation", "first_memory")
        assert {k: body[k] for k in unanswered} == dict.fromkeys(unanswered)
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_stats_summary_cancels_a_query_past_its_budget_and_keeps_the_connection(memory, monkeypatch):
    """A query still running when the budget runs out is cancelled and the rest are skipped;
    the pooled connection it ran on still answers the next query."""
    monkeypatch.setattr(counts, "STATS_SUMMARY_QUERY_TIMEOUT_S", 0.5)

    class FirstQuerySleeps:
        def __init__(self, conn):
            self.conn = conn
            self.calls = 0

        async def fetchrow(self, query, *args):
            self.calls += 1
            return await self.conn.fetchrow("SELECT pg_sleep(5)")

        async def fetch(self, query, *args):
            self.calls += 1
            return await self.conn.fetch(query, *args)

        async def fetchval(self, query, *args):
            self.calls += 1
            return await self.conn.fetchval(query, *args)

    async with memory._pool.acquire() as conn:
        slow = FirstQuerySleeps(conn)
        started = time.monotonic()
        answers = await counts.stats_summary(
            conn=slow,
            fq_table=fq_store_table,
            bank_id="no-such-bank",
            start=datetime(2026, 1, 1, tzinfo=timezone.utc),
            end=datetime(2027, 1, 1, tzinfo=timezone.utc),
            entity_limit=5,
        )
        assert time.monotonic() - started < 3, "the sleeping query must be cancelled, not waited out"
        assert answers == StatsSummaryAggregates()
        assert slow.calls == 1, "nothing runs once the budget is spent"
        assert await conn.fetchval("SELECT 1") == 1


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_bank_stats_reports_failed_consolidation(api_client, memory, test_bank_id):
    """/stats must surface the count of memories with consolidation_failed_at set."""
    try:
        await _insert_memory(memory, test_bank_id, "Alice failed 1.", failed=True)
        await _insert_memory(memory, test_bank_id, "Alice failed 2.", failed=True)
        await _insert_memory(memory, test_bank_id, "Alice pending.", failed=False)

        response = await api_client.get(f"/v1/default/banks/{test_bank_id}/stats")
        assert response.status_code == 200
        stats = response.json()

        assert stats["failed_consolidation"] == 2
        # Pending is the work the consolidator will still do, so the two failed
        # memories are counted only as failed — the buckets are disjoint.
        assert stats["pending_consolidation"] == 1
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_pending_consolidation_matches_pending_memory_list(api_client, memory, test_bank_id):
    """pending_consolidation must agree with ?consolidation_state=pending.

    Both are meant to answer "what is left to consolidate"; when the stats gauge
    counted permanently failed memories too, it sat above the list total by
    exactly failed_consolidation and never reached zero.
    """
    try:
        await _insert_memory(memory, test_bank_id, "Still queued 1.", failed=False)
        await _insert_memory(memory, test_bank_id, "Still queued 2.", failed=False)
        await _insert_memory(memory, test_bank_id, "Given up on.", failed=True)

        stats_response = await api_client.get(f"/v1/default/banks/{test_bank_id}/stats")
        assert stats_response.status_code == 200
        stats = stats_response.json()

        list_response = await api_client.get(
            f"/v1/default/banks/{test_bank_id}/memories/list",
            params={"consolidation_state": "pending", "limit": 1},
        )
        assert list_response.status_code == 200

        assert stats["pending_consolidation"] == list_response.json()["total"] == 2
        assert stats["failed_consolidation"] == 1
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_list_memories_filter_by_consolidation_state_failed(api_client, memory, test_bank_id):
    """?consolidation_state=failed returns only memories with consolidation_failed_at set."""
    try:
        failed_id = await _insert_memory(memory, test_bank_id, "Broken item.", failed=True)
        await _insert_memory(memory, test_bank_id, "Healthy item.", failed=False)

        response = await api_client.get(
            f"/v1/default/banks/{test_bank_id}/memories/list",
            params={"consolidation_state": "failed"},
        )
        assert response.status_code == 200
        body = response.json()

        ids = [item["id"] for item in body["items"]]
        assert failed_id in ids
        assert body["total"] == 1
        assert body["items"][0]["consolidation_failed_at"] is not None
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
async def test_list_memories_filter_by_consolidation_state_rejects_unknown(api_client, test_bank_id):
    """An invalid consolidation_state value must return a 400 (not 500)."""
    try:
        response = await api_client.get(
            f"/v1/default/banks/{test_bank_id}/memories/list",
            params={"consolidation_state": "bogus"},
        )
        assert response.status_code == 400
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
async def test_bank_stats_link_counts_have_no_join(api_client, test_bank_id):
    """link_counts must be populated; the deprecated breakdown fields must be empty.

    Confirms the simplified single-table aggregation still produces the totals
    the UI reads (`links_by_link_type`) without the historical
    memory_links⇒memory_units join that powered the 2D `links_breakdown` no
    consumer reads.
    """
    try:
        response = await api_client.post(
            f"/v1/default/banks/{test_bank_id}/memories",
            json={"items": [{"content": "Carol leads platform engineering.", "context": "team"}]},
        )
        assert response.status_code == 200

        response = await api_client.get(f"/v1/default/banks/{test_bank_id}/stats")
        assert response.status_code == 200
        stats = response.json()

        # link totals must still come back so the UI overview cards render.
        assert isinstance(stats["links_by_link_type"], dict)
        assert stats["total_links"] >= 0

        # Deprecated breakdown fields stay in the response shape but are empty.
        assert stats["links_breakdown"] == {}
        assert stats["links_by_fact_type"] == {}
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_get_bank_freshness_returns_only_consolidation_fields(memory, test_bank_id):
    """get_bank_freshness must return just the freshness keys, no link aggregation."""
    from hindsight_api.extensions import RequestContext

    try:
        await _insert_memory(memory, test_bank_id, "Headed for consolidation.", failed=False)
        await _insert_memory(memory, test_bank_id, "Also pending.", failed=True)

        freshness = await memory.get_bank_freshness(
            test_bank_id,
            request_context=RequestContext(internal=True),
        )

        assert set(freshness.keys()) == {
            "last_consolidated_at",
            "last_memory_write_at",
            "pending_consolidation",
            "failed_consolidation",
        }
        # Same disjoint buckets as /stats: the failed memory is not also pending.
        assert freshness["pending_consolidation"] == 1
        assert freshness["failed_consolidation"] == 1
    finally:
        await memory._bank_stats_cache.invalidate(get_current_schema(), test_bank_id)
        async with memory._pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_units WHERE bank_id = $1", test_bank_id)


@pytest.mark.asyncio
async def test_reflect_uses_freshness_not_bank_stats(memory, test_bank_id):
    """reflect() must call the cheap freshness query, not get_bank_stats.

    Counts calls to `_compute_bank_stats` (the heavy loader) during a reflect
    invocation; it must stay at zero — reflect should route through
    the store's `reflect_freshness` instead.
    """
    from hindsight_api.extensions import RequestContext

    try:
        # Seed a single memory so reflect has something to inspect.
        await _insert_memory(memory, test_bank_id, "Reflect seed.", failed=False)

        compute_calls = 0
        original_compute = memory._compute_bank_stats

        async def counting_compute(bank_id: str):
            nonlocal compute_calls
            compute_calls += 1
            return await original_compute(bank_id)

        memory._compute_bank_stats = counting_compute  # type: ignore[method-assign]
        try:
            await memory._bank_stats_cache.invalidate(get_current_schema(), test_bank_id)
            try:
                await memory.reflect_async(
                    test_bank_id,
                    "What do you know about this bank?",
                    request_context=RequestContext(internal=True),
                )
            except Exception:
                # reflect may fail without a configured LLM in this test env;
                # we only care that it did not invoke the heavy stats loader
                # before failing.
                pass
            assert compute_calls == 0
        finally:
            memory._compute_bank_stats = original_compute  # type: ignore[method-assign]
    finally:
        await memory._bank_stats_cache.invalidate(get_current_schema(), test_bank_id)
        async with memory._pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_units WHERE bank_id = $1", test_bank_id)


@pytest.mark.asyncio
async def test_default_reflect_freshness_is_the_exact_freshness(memory, test_bank_id):
    """A store that does not override `reflect_freshness` answers it exactly, from `consolidation_freshness`."""
    from hindsight_api.engine.memories import ReflectFreshness, get_memories

    store = get_memories()
    await _insert_memory(memory, test_bank_id, "Pending one.", failed=False)
    try:
        async with memory._pool.acquire() as conn:
            exact = await store.consolidation_freshness(conn=conn, fq_table=fq_table, bank_id=test_bank_id)
            rough = await store.reflect_freshness(conn=conn, fq_table=fq_table, bank_id=test_bank_id)
        assert rough == ReflectFreshness(pending=exact["pending"], last_memory_write_at=exact["last_memory_write_at"])
        assert rough.pending == 1
        assert rough.last_memory_write_at is not None
    finally:
        async with memory._pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_units WHERE bank_id = $1", test_bank_id)


@pytest.mark.asyncio
async def test_reflect_reads_the_stores_reflect_freshness(memory, test_bank_id, monkeypatch):
    """reflect() asks the store's `reflect_freshness`, never the exact `consolidation_freshness`.

    The split is what lets a store answer reflect from a cheaper read: the exact one is for the
    gates that act on `pending`, and reflect waits on whichever it calls before it starts.
    """
    from hindsight_api.engine.memories import get_memories

    class _Reached(Exception):
        pass

    store = get_memories()
    exact_calls = 0

    async def reflect_freshness(**kwargs):
        # Stop reflect here: everything after this needs an LLM, and this is the read under test.
        raise _Reached

    async def consolidation_freshness(**kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return {"last_consolidated_at": None, "last_memory_write_at": None, "pending": 0, "failed": 0}

    monkeypatch.setattr(store, "reflect_freshness", reflect_freshness)
    monkeypatch.setattr(store, "consolidation_freshness", consolidation_freshness)
    await _insert_memory(memory, test_bank_id, "Reflect seed.", failed=False)
    try:
        with pytest.raises(_Reached):
            await memory.reflect_async(test_bank_id, "What do you know?", request_context=RequestContext(internal=True))
        assert exact_calls == 0
    finally:
        async with memory._pool.acquire() as conn:
            await conn.execute("DELETE FROM memory_units WHERE bank_id = $1", test_bank_id)


@pytest.mark.asyncio
async def test_bank_stats_served_from_cache_on_repeat_call(api_client, memory, test_bank_id):
    """A second /stats call within the TTL must not re-run the aggregations.

    The cache layer wraps the DB-heavy `_compute_bank_stats` body; counting
    its invocations is the cleanest way to prove the wiring works without
    relying on timing.
    """
    try:
        response = await api_client.post(
            f"/v1/default/banks/{test_bank_id}/memories",
            json={"items": [{"content": "Bob is a project manager.", "context": "team"}]},
        )
        assert response.status_code == 200

        original = memory._compute_bank_stats
        call_count = 0

        async def counting_compute(bank_id: str):
            nonlocal call_count
            call_count += 1
            return await original(bank_id)

        # Make sure no stale entry exists from prior test ordering.
        await memory._bank_stats_cache.invalidate(get_current_schema(), test_bank_id)
        memory._compute_bank_stats = counting_compute  # type: ignore[method-assign]
        try:
            first = await api_client.get(f"/v1/default/banks/{test_bank_id}/stats")
            second = await api_client.get(f"/v1/default/banks/{test_bank_id}/stats")
            assert first.status_code == 200
            assert second.status_code == 200
            assert first.json() == second.json()
            assert call_count == 1
        finally:
            memory._compute_bank_stats = original  # type: ignore[method-assign]
            await memory._bank_stats_cache.invalidate(get_current_schema(), test_bank_id)
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")


@pytest.mark.asyncio
@pytest.mark.memory_backend_incompatible
async def test_bank_stats_counts_entity_links_per_unit(api_client, memory, test_bank_id):
    """Every unit sharing an entity counts its own capped neighbours (#6430).

    Entities mentioned by 2, 4 and 13 units give 2*1 + 4*3 + 13*10 = 144 directed
    links (the per-unit cap is 10). Counting each entity once gave 1 + 3 + 10 = 14.
    """
    try:
        # Seeded with SQL because retain lets the LLM pick entities, so it cannot
        # produce exact mention counts. The assertion still goes through /stats.
        async with memory._pool.acquire() as conn:
            for mentions in (2, 4, 13):
                entity_id = await conn.fetchval(
                    "INSERT INTO entities (bank_id, canonical_name) VALUES ($1, $2) RETURNING id",
                    test_bank_id,
                    f"entity-{mentions}",
                )
                for i in range(mentions):
                    unit_id = await _insert_memory(memory, test_bank_id, f"Mention {i} of entity-{mentions}.")
                    await conn.execute(
                        "INSERT INTO unit_entities (unit_id, entity_id) VALUES ($1::uuid, $2)", unit_id, entity_id
                    )

        response = await api_client.get(f"/v1/default/banks/{test_bank_id}/stats")
        assert response.status_code == 200
        assert response.json()["links_by_link_type"]["entity"] == 144
    finally:
        await api_client.delete(f"/v1/default/banks/{test_bank_id}")
