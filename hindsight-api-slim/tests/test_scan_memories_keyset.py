"""The Postgres memory scan pages by keyset, not by offset (#7116).

An offset cursor counts rows from the start on every page: a full walk re-sorts
``offset + limit`` rows per page (quadratic, and deep pages spill to temp files),
and a row deleted behind the cursor shifts the next page so it skips a live row.
"""

import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

import pytest

from hindsight_api import RequestContext
from hindsight_api.engine.memories.pg import reads
from hindsight_api.engine.schema import fq_store_table

pytestmark = [pytest.mark.asyncio, pytest.mark.memory_backend_incompatible]


async def _seed(conn, bank_id: str, n: int) -> list[str]:
    """``n`` memories sharing one created_at, so only ``id`` orders them.

    Raw SQL on purpose: this tests the Postgres scan itself, so the rows are seeded as
    bare rows (no embeddings, entities or links) with a created_at tie, the case the
    cursor's ``id`` tiebreak must get right."""
    same_instant = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ids = sorted(uuid.uuid4() for _ in range(n))
    for i, unit_id in enumerate(ids):
        await conn.execute(
            "INSERT INTO memory_units (id, bank_id, text, fact_type, created_at) VALUES ($1, $2, $3, 'world', $4)",
            unit_id,
            bank_id,
            f"fact {i}",
            same_instant,
        )
    return [str(i) for i in ids]


async def _walk(
    conn, bank_id: str, *, limit: int, between_pages: Callable[[list[str]], Awaitable[None]] | None = None
) -> list[str]:
    seen: list[str] = []
    token = ""
    while True:
        page = await reads.scan_memories(
            conn=conn, fq_table=fq_store_table, bank_id=bank_id, limit=limit, page_token=token
        )
        seen.extend(m.unit_id for m in page.memories)
        token = page.next_page_token
        if not token:
            return seen
        if between_pages is not None:
            await between_pages(seen)


async def test_full_walk_returns_every_row_once_in_order(memory):
    bank_id = f"scan_keyset_{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id, request_context=RequestContext())
    async with memory._pool.acquire() as conn:
        ids = await _seed(conn, bank_id, 7)
        assert await _walk(conn, bank_id, limit=3) == ids


async def test_row_deleted_behind_the_cursor_does_not_skip_a_live_row(memory):
    bank_id = f"scan_keyset_{uuid.uuid4().hex[:8]}"
    await memory.ensure_bank_profile(bank_id, request_context=RequestContext())
    async with memory._pool.acquire() as conn:
        ids = await _seed(conn, bank_id, 6)
        deleted: set[str] = set()

        async def delete_first_seen(seen: list[str]) -> None:
            if not deleted:
                deleted.add(seen[0])
                # Raw SQL: the race under test is one row vanishing between two pages of a walk,
                # and only the row itself must go — not the cleanup a full memory delete runs.
                await conn.execute("DELETE FROM memory_units WHERE id = $1", uuid.UUID(seen[0]))

        seen = await _walk(conn, bank_id, limit=2, between_pages=delete_first_seen)
        # Every row that was alive when the walk passed it is there, exactly once.
        assert seen == ids
