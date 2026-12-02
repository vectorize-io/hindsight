"""Schedule real SQL interleavings through the engine's delete and tag-update methods (#4251).

The LLM cannot prescribe exact co-source IDs or transaction interleavings, so seed
that internal state directly. Only authentication and post-commit background work
are stubbed; acquisition, transactions, cascades and observation cleanup are real.
"""

import asyncio
import uuid
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncpg
import pytest
import pytest_asyncio

from hindsight_api.engine.db.base import DatabaseConnection
from hindsight_api.engine.db.ops import DataAccessOps
from hindsight_api.engine.db.postgresql import PostgresConnection, PostgreSQLBackend
from hindsight_api.engine.memories.pg.graph import relink_pass
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.retain.fact_storage import handle_document_tracking
from hindsight_api.engine.schema import fq_store_table
from hindsight_api.models import RequestContext

pytestmark = [pytest.mark.asyncio, pytest.mark.memory_backend_incompatible]


@dataclass
class DeleteRace:
    setup: asyncpg.Connection
    banks: list[str]
    engines: list[MemoryEngine]
    second_pid: int


async def seed_sources(conn: asyncpg.Connection, bank: str) -> None:
    await conn.execute("INSERT INTO banks(bank_id) VALUES($1)", bank)
    sources = [uuid.uuid4(), uuid.uuid4()]
    for document_id, unit_id in zip(["a", "b"], sources):
        await conn.execute("INSERT INTO documents(id, bank_id) VALUES($1, $2)", document_id, bank)
        await conn.execute(
            "INSERT INTO memory_units(id, bank_id, document_id, text, fact_type) VALUES($1, $2, $3, 'fact', 'world')",
            unit_id,
            bank,
            document_id,
        )
    # No entities or links: their maintenance queue locks would hide the
    # observation-source cycle. Both documents are explicit sources of this row.
    await conn.execute(
        "INSERT INTO memory_units(bank_id, text, fact_type, source_memory_ids) "
        "VALUES($1, 'shared observation', 'observation', $2)",
        bank,
        sources,
    )


@pytest_asyncio.fixture
async def delete_race(pg0_db_url):
    setup = await asyncpg.connect(pg0_db_url)
    banks = [f"delete-race-{uuid.uuid4().hex}" for _ in range(2)]
    backends = []
    engines = []
    try:
        for bank in banks:
            await seed_sources(setup, bank)
        for _ in range(2):
            backend = PostgreSQLBackend()
            await backend.initialize(pg0_db_url, min_size=1, max_size=1, command_timeout=15)
            backends.append(backend)
            engine = MemoryEngine.__new__(MemoryEngine)
            engine._initialized = True
            engine._backend = backend
            engine._operation_validator = None
            engine._tenant_extension = None
            engine._authenticate_tenant = AsyncMock(return_value="public")
            engine._bank_stats_cache = SimpleNamespace(invalidate=AsyncMock())
            engine._config_resolver = SimpleNamespace(
                resolve_full_config=AsyncMock(return_value=SimpleNamespace(enable_auto_consolidation=False))
            )
            engine._submit_refreshes_for_retracted_grounding = AsyncMock()
            engine.submit_async_graph_maintenance = AsyncMock()
            engine._submit_vector_index_maintenance_quietly = AsyncMock()
            engines.append(engine)
        async with backends[1].acquire() as conn:
            pid = await conn.fetchval("SELECT pg_backend_pid()")
        yield DeleteRace(setup, banks, engines, pid)
    finally:
        for backend in backends:
            await backend.shutdown()
        for bank in banks:
            await setup.execute("DELETE FROM memory_units WHERE bank_id=$1", bank)
            await setup.execute("DELETE FROM documents WHERE bank_id=$1", bank)
            await setup.execute("DELETE FROM banks WHERE bank_id=$1", bank)
        await setup.close()


# How long a step may take to reach its expected wait. Generous: on a loaded CI box the
# steps leading to a wait (pool acquire, the sweep, cold imports) have taken over 10s, and
# a longer budget weakens nothing, because what each test proves is that the wait (or the
# finish) is reached while the other side is still held (#6388).
STEP_TIMEOUT = 30


async def wait_for_lock(race: DeleteRace, query_contains: str = "") -> None:
    # Observe a real wait rather than relying on a scheduler-dependent sleep. With
    # query_contains, wait until that statement is the one blocked: under load an earlier
    # statement can wait briefly on a lock first (#6355, #6388).
    try:
        async with asyncio.timeout(STEP_TIMEOUT):
            while not await race.setup.fetchval(
                "SELECT wait_event_type = 'Lock' AND position($2 in query) > 0 FROM pg_stat_activity WHERE pid=$1",
                race.second_pid,
                query_contains,
            ):
                await asyncio.sleep(0.01)
    except TimeoutError:
        # Name what the second connection is doing instead, and who holds it up.
        rows = await race.setup.fetch(
            "SELECT pid, state, wait_event_type, wait_event, query, pg_blocking_pids(pid) AS blockers "
            "FROM pg_stat_activity WHERE pid = $1 OR pid = ANY(pg_blocking_pids($1))",
            race.second_pid,
        )
        raise AssertionError(f"never blocked on {query_contains!r}: {[dict(r) for r in rows]}") from None


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("cancel_relink", [False, True])
async def test_document_mutation_and_relink_preserve_queue(
    delete_race: DeleteRace,
    request_context: RequestContext,
    monkeypatch: pytest.MonkeyPatch,
    replace: bool,
    cancel_relink: bool,
) -> None:
    race = delete_race
    worker, mutation = race.engines
    bank = race.banks[0]
    # The fixture's shared observation makes the sweep lock both documents'
    # facts. Add a temporal edge into a, so deleting/replacing a must re-enqueue
    # b. Exact topology and queue state are internal race preconditions.
    await race.setup.execute(
        "UPDATE memory_units SET event_date='2026-01-01T12:00:00Z' WHERE bank_id=$1 AND fact_type='world'",
        bank,
    )
    sources = await race.setup.fetch(
        "SELECT document_id, id FROM memory_units WHERE bank_id=$1 AND fact_type='world'",
        bank,
    )
    units = {row["document_id"]: row["id"] for row in sources}
    await race.setup.execute(
        "INSERT INTO memory_links(from_unit_id, to_unit_id, link_type, weight, bank_id) "
        "VALUES($1, $2, 'temporal', 1.0, $3)",
        units["b"],
        units["a"],
        bank,
    )
    await race.setup.execute(
        "INSERT INTO graph_maintenance_queue(bank_id, unit_id) VALUES($1, $2)",
        bank,
        units["b"],
    )
    relinking, release = asyncio.Event(), asyncio.Event()
    ops_type = type(worker._backend.ops)
    original_finish = ops_type.finish_graph_maintenance_batch
    original_claim = ops_type.claim_graph_maintenance_batch

    async def claim_once(
        ops: DataAccessOps,
        conn: DatabaseConnection,
        table: str,
        bank_id: str,
        limit: int,
        claimed_at: datetime,
        stale_before: datetime,
    ) -> list[str]:
        # End the pass after the paused batch. relink_pass loops until a claim
        # comes back empty, so a second claim that ran after the mutation's
        # commit would legitimately take b again and drain it, leaving the
        # queue empty or not by scheduling alone (#6916, #7128).
        if bank_id == bank and relinking.is_set():
            return []
        return await original_claim(ops, conn, table, bank_id, limit, claimed_at, stale_before)

    async def pause_finish(
        ops: DataAccessOps,
        conn: DatabaseConnection,
        table: str,
        bank_id: str,
        unit_ids: list[str],
        claimed_at: datetime,
    ) -> None:
        # Hold the worker mid-relink: its claim has committed, its relink
        # transaction is open, and it has not deleted the claimed rows yet.
        if bank_id == bank and not relinking.is_set():
            relinking.set()
            await release.wait()
        await original_finish(ops, conn, table, bank_id, unit_ids, claimed_at)

    async def mutate() -> None:
        if not replace:
            await mutation.delete_document("a", bank, request_context=request_context)
            return
        backend = mutation._backend
        async with backend.acquire() as conn:
            async with conn.transaction():
                await backend.ops.lock_document_for_write(conn, fq_store_table("documents"), "a", bank)
                await handle_document_tracking(
                    conn,
                    bank,
                    "a",
                    "replacement",
                    is_first_batch=True,
                    ops=backend.ops,
                    store_document_text=True,
                )

    monkeypatch.setattr(ops_type, "finish_graph_maintenance_batch", pause_finish)
    monkeypatch.setattr(ops_type, "claim_graph_maintenance_batch", claim_once)
    worker_task = asyncio.create_task(
        relink_pass(backend=worker._backend, fq_table=fq_store_table, bank_id=bank, config=None)
    )
    tasks = [worker_task]
    try:
        await asyncio.wait_for(relinking.wait(), STEP_TIMEOUT)
        # The mutation re-queues b while the worker relinks it. It may wait for
        # the relink to release the links it just wrote into a's units, but never
        # on the queue: the worker holds no queue row while it relinks (#6417).
        tasks.append(asyncio.create_task(mutate()))
        await wait_for_lock(race)
        assert "graph_maintenance_queue" not in await race.setup.fetchval(
            "SELECT query FROM pg_stat_activity WHERE pid=$1", race.second_pid
        )
        if cancel_relink:
            # Cancellation rolls back the relink. It must not consume the queued repair.
            worker_task.cancel()
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 20)
        assert results[1] is None, results
        if cancel_relink:
            assert isinstance(results[0], asyncio.CancelledError), results
        else:
            assert not isinstance(results[0], BaseException), results
        doc = await mutation.get_document("a", bank, request_context=request_context)
        if replace:
            assert doc is not None and doc["original_text"] == "replacement"
        else:
            assert doc is None
        assert await mutation.get_document("b", bank, request_context=request_context) is not None
        # The queue is not exposed by the document API. Verify the later
        # mutation's repair survives either a committed or a cancelled claim.
        queued = await race.setup.fetch(
            "SELECT unit_id FROM graph_maintenance_queue WHERE bank_id=$1",
            bank,
        )
        assert [row["unit_id"] for row in queued] == [units["b"]]
        monkeypatch.setattr(ops_type, "finish_graph_maintenance_batch", original_finish)
        monkeypatch.setattr(ops_type, "claim_graph_maintenance_batch", original_claim)
        await relink_pass(backend=worker._backend, fq_table=fq_store_table, bank_id=bank, config=None)
        assert not await race.setup.fetchval(
            "SELECT EXISTS(SELECT 1 FROM graph_maintenance_queue WHERE bank_id=$1)",
            bank,
        )
    finally:
        release.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("rollback", [False, True])
async def test_shared_observation_deletes_complete_after_commit_or_rollback(delete_race, request_context, rollback):
    race = delete_race
    first, second = race.engines
    paused, release = asyncio.Event(), asyncio.Event()
    original = first._delete_stale_observations_for_memories

    async def pause_after_delete(conn, bank_id, fact_ids):
        paused.set()
        await release.wait()
        if rollback:
            raise RuntimeError("injected transaction rollback")
        return await original(conn, bank_id, fact_ids)

    first._delete_stale_observations_for_memories = pause_after_delete
    tasks = [asyncio.create_task(first.delete_document("a", race.banks[0], request_context=request_context))]
    try:
        await asyncio.wait_for(paused.wait(), STEP_TIMEOUT)
        tasks.append(asyncio.create_task(second.delete_document("b", race.banks[0], request_context=request_context)))
        await wait_for_lock(race)
    finally:
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 20)
    assert results[1] == {"document_deleted": 1, "memory_units_deleted": 1}
    if rollback:
        assert isinstance(results[0], RuntimeError) and str(results[0]) == "injected transaction rollback"
        assert await first.get_document("a", race.banks[0], request_context=request_context) is not None
    else:
        assert results[0] == {"document_deleted": 1, "memory_units_deleted": 1}
        assert await first.get_document("a", race.banks[0], request_context=request_context) is None
    assert await second.get_document("b", race.banks[0], request_context=request_context) is None
    assert await second.delete_document("b", race.banks[0], request_context=request_context) == {
        "document_deleted": 0,
        "memory_units_deleted": 0,
    }


async def test_reingest_and_delete_of_observation_sources_both_complete(delete_race, request_context):
    # Re-ingest does not take the bank lock (it would serialise retains), so the
    # sweep itself must not deadlock against a document delete's cascade.
    race = delete_race
    first, second = race.engines
    paused, release = asyncio.Event(), asyncio.Event()
    original = first._delete_stale_observations_for_memories
    sweeps = 0

    async def pause_after_cascade(conn, bank_id, fact_ids):
        # delete_document sweeps before and after its cascade; pause at the second,
        # while it holds document a's rows, the shared observation and b's source.
        nonlocal sweeps
        sweeps += 1
        if sweeps == 2:
            paused.set()
            await release.wait()
        return await original(conn, bank_id, fact_ids)

    async def reingest_b() -> None:
        backend = second._backend
        async with backend.acquire() as conn:
            async with conn.transaction():
                await handle_document_tracking(
                    conn,
                    race.banks[0],
                    "b",
                    "replacement",
                    is_first_batch=True,
                    ops=backend.ops,
                    store_document_text=True,
                )

    first._delete_stale_observations_for_memories = pause_after_cascade
    tasks = [asyncio.create_task(first.delete_document("a", race.banks[0], request_context=request_context))]
    try:
        await asyncio.wait_for(paused.wait(), STEP_TIMEOUT)
        tasks.append(asyncio.create_task(reingest_b()))
        await wait_for_lock(race)
    finally:
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 20)
    assert results == [{"document_deleted": 1, "memory_units_deleted": 1}, None]
    assert await first.get_document("a", race.banks[0], request_context=request_context) is None
    assert await first.get_document("b", race.banks[0], request_context=request_context) is not None


async def test_reingest_and_delete_of_linked_documents_both_complete(delete_race, request_context, monkeypatch):
    # Every a×b pair is linked both ways (temporal links are written as pairs), so the
    # delete's cascade and the re-ingest's cascade reach the same link rows from
    # opposite endpoints. The executor-chosen cascade order cannot be paused mid
    # statement, so hold each transaction at its first link-touching statement — the
    # cascade itself, or the ordered link delete that now precedes it — until the other
    # arrives, and start them together.
    race = delete_race
    first, second = race.engines
    bank = race.banks[0]
    cascades = (
        "DELETE FROM public.documents WHERE id = $1 AND bank_id = $2 RETURNING id",
        "DELETE FROM public.memory_units WHERE document_id = $1 AND bank_id = $2",
    )
    barrier = asyncio.Barrier(2)
    arrived: set[int] = set()
    execute, fetchval = PostgresConnection.execute, PostgresConnection.fetchval

    async def rendezvous(conn, query: str) -> None:
        if (query.strip() in cascades or "WITH matched_links" in query) and id(conn) not in arrived:
            arrived.add(id(conn))
            await asyncio.wait_for(barrier.wait(), STEP_TIMEOUT)

    async def rendezvous_execute(conn, query, *args, **kwargs):
        await rendezvous(conn, query)
        return await execute(conn, query, *args, **kwargs)

    async def rendezvous_fetchval(conn, query, *args, **kwargs):
        await rendezvous(conn, query)
        return await fetchval(conn, query, *args, **kwargs)

    monkeypatch.setattr(PostgresConnection, "execute", rendezvous_execute)
    monkeypatch.setattr(PostgresConnection, "fetchval", rendezvous_fetchval)

    async def reingest_b() -> None:
        backend = second._backend
        async with backend.acquire() as conn:
            async with conn.transaction():
                await handle_document_tracking(
                    conn, bank, "b", "replacement", is_first_batch=True, ops=backend.ops, store_document_text=True
                )

    async def run_round() -> list:
        # Each round acquires fresh connection wrappers, and CPython may hand a new one the
        # id() of a freed wrapper from the last round. A stale entry would let that side skip
        # the barrier and leave the other waiting alone until its 10s timeout.
        arrived.clear()
        await race.setup.execute("DELETE FROM memory_units WHERE bank_id=$1", bank)
        await race.setup.execute("DELETE FROM documents WHERE bank_id=$1", bank)
        units = {}
        for document_id in ("a", "b"):
            await race.setup.execute("INSERT INTO documents(id, bank_id) VALUES($1, $2)", document_id, bank)
            units[document_id] = [uuid.uuid4() for _ in range(100)]
            await race.setup.execute(
                "INSERT INTO memory_units(id, bank_id, document_id, text, fact_type) "
                "SELECT u, $2, $3, 'fact', 'world' FROM unnest($1::uuid[]) u",
                units[document_id],
                bank,
                document_id,
            )
        pairs = [(x, y) for x in units["a"] for y in units["b"]]
        await race.setup.execute(
            "INSERT INTO memory_links(from_unit_id, to_unit_id, link_type, weight, bank_id) "
            "SELECT f, t, 'temporal', 1.0, $3 FROM unnest($1::uuid[], $2::uuid[]) AS u(f, t)",
            [f for f, _ in pairs] + [t for _, t in pairs],
            [t for _, t in pairs] + [f for f, _ in pairs],
            bank,
        )
        return await asyncio.wait_for(
            asyncio.gather(
                first.delete_document("a", bank, request_context=request_context),
                reingest_b(),
                return_exceptions=True,
            ),
            30,
        )

    for _ in range(3):
        for _attempt in range(3):
            results = await run_round()
            if not any(_is_other_workers_index_ddl_deadlock(r) for r in results):
                break
        assert results == [{"document_deleted": 1, "memory_units_deleted": 100}, None], [
            getattr(r, "detail", None) for r in results
        ]


def _is_other_workers_index_ddl_deadlock(result: object) -> bool:
    """A deadlock with another xdist worker's CREATE/DROP INDEX CONCURRENTLY, not between the two here.

    Planning any memory_units statement takes AccessShare on every bank's vector index, and a
    CONCURRENTLY build or drop of one waits for every open transaction's virtual xid. Neither
    operation under test runs index DDL, so a cycle that names a virtual transaction always has
    a third party in it (the same deadlock #5752 retries in production) and says nothing about
    the lock order this test checks. A row-lock cycle between the two shows only tuple and
    transaction waits, and still fails the test.
    """
    return isinstance(result, asyncpg.DeadlockDetectedError) and "virtual transaction" in (result.detail or "")


async def test_other_bank_can_delete_while_first_bank_is_paused(delete_race, request_context):
    race = delete_race
    first, second = race.engines
    paused, release = asyncio.Event(), asyncio.Event()
    original = first._delete_stale_observations_for_memories

    async def pause_after_delete(conn, bank_id, fact_ids):
        paused.set()
        await release.wait()
        return await original(conn, bank_id, fact_ids)

    first._delete_stale_observations_for_memories = pause_after_delete
    task = asyncio.create_task(first.delete_document("a", race.banks[0], request_context=request_context))
    try:
        await asyncio.wait_for(paused.wait(), STEP_TIMEOUT)
        result = await asyncio.wait_for(
            second.delete_document("b", race.banks[1], request_context=request_context), STEP_TIMEOUT
        )
        assert result["document_deleted"] == 1
        assert await second.get_document("a", race.banks[1], request_context=request_context) is not None
    finally:
        release.set()
        await asyncio.wait_for(task, 20)


@pytest.mark.parametrize("clear_observations", [False, True])
async def test_bank_cleanup_and_document_delete_use_same_lock_order(
    delete_race, request_context, monkeypatch, clear_observations
):
    race = delete_race
    first, second = race.engines
    paused, release = asyncio.Event(), asyncio.Event()
    execute = PostgresConnection.execute
    pause_query = (
        "DELETE FROM public.memory_units WHERE bank_id = $1 AND fact_type = 'observation'"
        if clear_observations
        else "DELETE FROM public.documents WHERE bank_id = $1"
    )

    async def pause_after_documents(conn, query, *args, **kwargs):
        result = await execute(conn, query, *args, **kwargs)
        if query == pause_query and args == (race.banks[0],):
            paused.set()
            await release.wait()
        return result

    monkeypatch.setattr(PostgresConnection, "execute", pause_after_documents)
    # Index cleanup is after commit; the assertion concerns the SQL deletion order.
    monkeypatch.setattr("hindsight_api.engine.retain.bank_utils.drop_bank_vector_indexes", AsyncMock())
    cleanup = first.clear_observations if clear_observations else first.delete_bank
    tasks = [asyncio.create_task(cleanup(race.banks[0], request_context=request_context))]
    try:
        await asyncio.wait_for(paused.wait(), STEP_TIMEOUT)
        tasks.append(asyncio.create_task(second.delete_document("b", race.banks[0], request_context=request_context)))
        await wait_for_lock(race)
    finally:
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 20)
    if clear_observations:
        assert results[0] == {"deleted_count": 1}
        assert results[1] == {"document_deleted": 1, "memory_units_deleted": 1}
    else:
        assert results[0]["bank_deleted"] is True
        assert results[1] == {"document_deleted": 0, "memory_units_deleted": 0}


async def test_document_delete_redoes_its_transaction_after_losing_a_deadlock(delete_race, request_context):
    # Oracle cannot lock a delete's shared rows in one fixed order, so it can lose an
    # ORA-00060 to a concurrent retain (#6283); the rolled-back delete must be redone.
    race = delete_race
    engine = race.engines[0]
    original = engine._delete_stale_observations_for_memories
    calls = 0

    async def deadlock_once(conn, bank_id, fact_ids):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise asyncpg.exceptions.DeadlockDetectedError("injected deadlock")
        return await original(conn, bank_id, fact_ids)

    engine._delete_stale_observations_for_memories = deadlock_once
    result = await engine.delete_document("a", race.banks[0], request_context=request_context)
    assert result == {"document_deleted": 1, "memory_units_deleted": 1}
    assert await engine.get_document("a", race.banks[0], request_context=request_context) is None


def hold_retag_after_its_own_units(
    monkeypatch: pytest.MonkeyPatch, bank: str, document_id: str, paused: asyncio.Event, release: asyncio.Event
) -> None:
    """Pause a tag update of ``document_id`` once it has written its own units, before the observations."""
    execute = PostgresConnection.execute

    async def pause_after_own_units(conn, query, *args, **kwargs):
        result = await execute(conn, query, *args, **kwargs)
        if "SET tags = $1, updated_at = now() WHERE document_id = $2" in query and args[1:] == (document_id, bank):
            paused.set()
            await release.wait()
        return result

    monkeypatch.setattr(PostgresConnection, "execute", pause_after_own_units)


async def mark_sources_consolidated(race: DeleteRace, bank: str) -> None:
    # The fixture's facts were never stamped; a retag's requeue is only observable on ones that were.
    await race.setup.execute(
        "UPDATE memory_units SET consolidated_at = now() WHERE bank_id=$1 AND fact_type='world'", bank
    )


async def test_tag_updates_of_documents_sharing_an_observation_both_complete(
    delete_race: DeleteRace, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches the retag deadlock (#6653): each tag update wrote its own document's units and then
    # reached for the shared observation and the other document's unit, so two of them held
    # what the other wrote next and Postgres killed one with "deadlock detected".
    race = delete_race
    first, second = race.engines
    bank = race.banks[0]
    await mark_sources_consolidated(race, bank)
    paused, release = asyncio.Event(), asyncio.Event()
    hold_retag_after_its_own_units(monkeypatch, bank, "a", paused, release)
    tasks = [asyncio.create_task(first.update_document("a", bank, tags=["team-a"], request_context=request_context))]
    try:
        await asyncio.wait_for(paused.wait(), STEP_TIMEOUT)
        tasks.append(
            asyncio.create_task(second.update_document("b", bank, tags=["team-b"], request_context=request_context))
        )
        await wait_for_lock(race)
    finally:
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 20)
    assert results == [True, True], [getattr(r, "detail", r) for r in results]
    units = await first.list_memory_units(bank, request_context=request_context)
    assert {(u["document_id"], u["fact_type"], tuple(u["tags"])) for u in units["items"]} == {
        ("a", "world", ("team-a",)),
        ("b", "world", ("team-b",)),
    }
    pending = await first.list_memory_units(bank, consolidation_state="pending", request_context=request_context)
    assert {u["document_id"] for u in pending["items"]} == {"a", "b"}


async def test_tag_update_and_delete_of_documents_sharing_an_observation_both_complete(
    delete_race: DeleteRace, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches the same cycle against a document delete: the delete's sweep locks the shared
    # rows in id order, and a tag update holding its own unit while reaching for the rest
    # deadlocked with it.
    race = delete_race
    first, second = race.engines
    bank = race.banks[0]
    await mark_sources_consolidated(race, bank)
    # The sweep takes its locks in id order, so it only holds something the tag update needs
    # when the retagged document's unit is not the first id. Which document that is depends on
    # the fixture's random ids, an internal precondition the public API cannot arrange.
    by_id = await race.setup.fetch(
        "SELECT document_id FROM memory_units WHERE bank_id=$1 AND fact_type='world' ORDER BY id", bank
    )
    deleted, retagged = (row["document_id"] for row in by_id)
    # Postgres aborts whichever side's deadlock check fires first. Released at once, that is the
    # delete, which redoes its transaction and returns as if nothing happened (#6283); a delete
    # that waited longer than deadlock_timeout leaves the tag update to fail instead. Record the
    # delete's lost deadlocks so the cycle fails this test whichever side pays for it.
    lost: list[asyncpg.DeadlockDetectedError] = []
    sweep = second._delete_stale_observations_for_memories

    async def record_lost_deadlock(conn, bank_id, fact_ids):
        try:
            return await sweep(conn, bank_id, fact_ids)
        except asyncpg.DeadlockDetectedError as e:
            lost.append(e)
            raise

    second._delete_stale_observations_for_memories = record_lost_deadlock
    paused, release = asyncio.Event(), asyncio.Event()
    hold_retag_after_its_own_units(monkeypatch, bank, retagged, paused, release)
    tasks = [asyncio.create_task(first.update_document(retagged, bank, tags=["team"], request_context=request_context))]
    try:
        await asyncio.wait_for(paused.wait(), STEP_TIMEOUT)
        tasks.append(asyncio.create_task(second.delete_document(deleted, bank, request_context=request_context)))
        await wait_for_lock(race)
    finally:
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 20)
    assert [e.detail for e in lost] == []
    assert results == [True, {"document_deleted": 1, "memory_units_deleted": 1}], [
        getattr(r, "detail", r) for r in results
    ]
    assert await first.get_document(deleted, bank, request_context=request_context) is None
    units = await first.list_memory_units(bank, request_context=request_context)
    assert [(u["document_id"], u["fact_type"], u["tags"]) for u in units["items"]] == [(retagged, "world", ["team"])]
    pending = await first.list_memory_units(bank, consolidation_state="pending", request_context=request_context)
    assert [u["document_id"] for u in pending["items"]] == [retagged]


async def test_tag_update_drops_the_deleted_observations_history(
    delete_race: DeleteRace, request_context: RequestContext
) -> None:
    # Catches the tag update's own copy of the observation sweep (#6653): it deleted the
    # observation but left its history rows, which no longer cascade from memory_units.
    race = delete_race
    first = race.engines[0]
    bank = race.banks[0]
    obs_id = await race.setup.fetchval("SELECT id FROM memory_units WHERE bank_id=$1 AND fact_type='observation'", bank)
    await race.setup.execute(
        "INSERT INTO observation_history (observation_id, bank_id, content, changed_at) "
        "VALUES ($1, $2, '{}'::jsonb, now())",
        obs_id,
        bank,
    )
    assert await first.update_document("a", bank, tags=["team-a"], request_context=request_context) is True
    units = await first.list_memory_units(bank, request_context=request_context)
    assert [u["fact_type"] for u in units["items"]] == ["world", "world"]
    # Raw SQL: the engine's history read needs the observation itself, which is gone by now.
    assert await race.setup.fetchval("SELECT count(*) FROM observation_history WHERE observation_id=$1", obs_id) == 0


async def test_tag_update_and_invalidate_of_its_own_memory_both_complete(
    delete_race: DeleteRace, request_context: RequestContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Catches #6670: the tag update held its document row FOR UPDATE, which blocks the FOR KEY
    # SHARE the invalidate's archive insert takes on that row for its foreign key, while the
    # invalidate held the memory the tag update writes next. Postgres killed one of them.
    race = delete_race
    first, second = race.engines
    bank = race.banks[0]
    unit_id = await race.setup.fetchval("SELECT id FROM memory_units WHERE bank_id=$1 AND document_id='a'", bank)
    # The fixture's bare engine has no resolver; the curation path only clears it on the way out.
    second.entity_resolver = SimpleNamespace(discard_pending_stats=lambda: None)
    paused, release = asyncio.Event(), asyncio.Event()
    fetchrow = PostgresConnection.fetchrow

    async def pause_after_document_lock(conn, query, *args, **kwargs):
        result = await fetchrow(conn, query, *args, **kwargs)
        if query.startswith("SELECT tags FROM") and "UPDATE" in query and args == ("a", bank):
            paused.set()
            await release.wait()
        return result

    monkeypatch.setattr(PostgresConnection, "fetchrow", pause_after_document_lock)
    tasks = [asyncio.create_task(first.update_document("a", bank, tags=["team-a"], request_context=request_context))]
    try:
        await asyncio.wait_for(paused.wait(), STEP_TIMEOUT)
        tasks.append(
            asyncio.create_task(
                second.update_memory_unit(
                    bank, str(unit_id), state="invalidated", reason="wrong", request_context=request_context
                )
            )
        )
        # The invalidate must finish while the tag update still holds its document row.
        await asyncio.wait_for(asyncio.shield(tasks[1]), STEP_TIMEOUT)
    finally:
        release.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 20)
    assert results[0] is True and not isinstance(results[1], BaseException), [repr(r) for r in results]
    document = await first.get_document("a", bank, request_context=request_context)
    assert document is not None and document["tags"] == ["team-a"]
    archived = await first.list_memory_units(bank, state="invalidated", request_context=request_context)
    assert [u["id"] for u in archived["items"]] == [str(unit_id)]
    live = await first.list_memory_units(bank, document_id="a", request_context=request_context)
    assert live["items"] == []
