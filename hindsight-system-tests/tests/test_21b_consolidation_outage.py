"""A provider outage during consolidation waits; it does not give up on the facts.

A model that answers nonsense fails the facts it was asked about (test_21): retrying the
same input would get the same nonsense. A provider that is *down* is different — the
facts are fine, the moment is not. Before #7025 an outage was treated like nonsense, so
one bad hour marked a whole backlog failed and only a manual recover brought it back.

Now the consolidation is retried later and its facts stay pending, and once the provider
is back the same operation consolidates them with nobody asking. (How long a single fact
may hold the bank back this way is bounded per fact; that count is covered in the API's
own tests, because it only moves once every 30 minutes.)
"""

from __future__ import annotations

import asyncio

import pytest

from hindsight_system_tests.payloads import extracted, fact, observes

pytestmark = pytest.mark.asyncio

BEES = "Bo keeps bees | Involving: Bo"


async def _deferred_consolidation(client, bank: str):
    for _ in range(90):
        listing = await client.operations.list_operations(bank, status="pending", limit=100)
        deferred = [op for op in listing.operations if op.next_retry_at is not None]
        if deferred:
            return deferred[0]
        await asyncio.sleep(1)
    raise AssertionError("the consolidation was never deferred")


async def test_an_outage_keeps_the_facts_pending_and_consolidates_them_once_it_ends(client, llm, bank_id):
    llm.on_step("extract_facts").returns(extracted(fact("Bo keeps bees", who="Bo", entities=["Bo"])))
    llm.on_step("consolidate").fails_with_status(503)

    await client.aretain(bank_id=bank_id, content="Bo keeps bees.")
    await _deferred_consolidation(client, bank_id)

    # Waiting, not failed: nothing for a recover to do, and the fact still counts as queued.
    stats = await client.banks.get_agent_stats(bank_id)
    assert stats.failed_consolidation == 0
    assert stats.pending_consolidation == 1
    memories = await client.memory.list_memories(bank_id, limit=100)
    assert [(m.text, m.consolidation_failed_at) for m in memories.items] == [(BEES, None)]

    # The provider comes back: the retried operation finishes the job on its own.
    llm.reset()
    llm.on_step("consolidate").answers_with(observes("Bo is a beekeeper"))

    observations: list[str] = []
    for _ in range(120):
        memories = await client.memory.list_memories(bank_id, limit=100)
        observations = [m.text for m in memories.items if m.fact_type == "observation"]
        if observations:
            break
        await asyncio.sleep(1)
    assert observations == ["Bo is a beekeeper"]

    stats = await client.banks.get_agent_stats(bank_id)
    assert stats.failed_consolidation == 0
    assert stats.pending_consolidation == 0
