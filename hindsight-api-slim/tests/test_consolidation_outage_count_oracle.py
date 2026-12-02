"""Oracle: the per-fact consolidation outage count (CASE over a TIMESTAMP WITH TIME ZONE column,
read back through UPDATE ... RETURNING) behaves as on PostgreSQL."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from hindsight_api.engine.db import create_database_backend
from hindsight_api.engine.memories.pg.reads import mark_consolidated, record_consolidation_outage

pytestmark = pytest.mark.oracle


def _table(name: str) -> str:
    return name


@pytest.mark.asyncio
async def test_counts_at_most_once_per_interval_and_resets_when_the_fact_consolidates(oracle_db_url: str) -> None:
    backend = create_database_backend("oracle")
    await backend.initialize(oracle_db_url, min_size=1, max_size=2)
    bank_id = f"test-outage-{uuid.uuid4().hex[:8]}"
    unit_id = uuid.uuid4()
    interval = timedelta(minutes=30)
    t0 = datetime.now(UTC)
    try:
        async with backend.acquire() as conn:
            await conn.execute("INSERT INTO banks (bank_id, name) VALUES ($1, $2)", bank_id, bank_id)
            await conn.execute(
                "INSERT INTO memory_units (id, bank_id, text, event_date, fact_type) "
                "VALUES ($1, $2, 'Kai keeps bees', $3, 'world')",
                unit_id,
                bank_id,
                t0,
            )

            async def record(at: datetime) -> int:
                return await record_consolidation_outage(
                    conn=conn, fq_table=_table, bank_id=bank_id, unit_id=str(unit_id), now=at, min_interval=interval
                )

            assert await record(t0) == 1
            assert await record(t0 + timedelta(seconds=5)) == 1
            assert await record(t0 + timedelta(minutes=31)) == 2

            await mark_consolidated(conn=conn, fq_table=_table, bank_id=bank_id, unit_ids=[str(unit_id)], when=t0)
            await mark_consolidated(conn=conn, fq_table=_table, bank_id=bank_id, unit_ids=[str(unit_id)], when=None)
            assert await record(t0 + timedelta(minutes=32)) == 1
    finally:
        async with backend.acquire() as conn:
            await conn.execute("DELETE FROM memory_units WHERE bank_id = $1", bank_id)
            await conn.execute("DELETE FROM banks WHERE bank_id = $1", bank_id)
        await backend.shutdown()
